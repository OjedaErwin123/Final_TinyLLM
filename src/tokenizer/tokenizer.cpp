#include "tokenizer/tokenizer.h"

#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <utility>

#include "common/trace.h"
#include "tokenizer/bpe_count.h"
#include "tokenizer/pretokenize.h"

namespace tinyllm::tokenizer {

Tokenizer::Tokenizer(std::vector<Merge> merges)
    : merges_(std::move(merges)), vocab_(buildVocab(merges_)), rank_(kPairSpace, -1) {
  for (std::size_t r = 0; r < merges_.size(); ++r) {
    rank_[pairKey(merges_[r].left, merges_[r].right)] = static_cast<std::int16_t>(r);
  }
}

Tokenizer Tokenizer::load(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("no se pudo abrir " + path);
  return Tokenizer(readMerges(in));
}

std::vector<std::uint16_t> Tokenizer::encode(std::string_view text) const {
  trace::Range range("tokenize");  // §6.6: rango NVTX (no hace nada sin CUDA)
  std::vector<std::uint16_t> out;
  out.reserve(text.size() / 2);
  for (std::string_view chunk : splitChunks(text)) encodeChunk(chunk, out);
  return out;
}

void Tokenizer::encodeChunk(std::string_view chunk, std::vector<std::uint16_t>& out) const {
  std::vector<std::uint16_t> t;
  t.reserve(chunk.size());
  for (unsigned char c : chunk) t.push_back(c);

  while (t.size() >= 2) {
    // El par presente de menor rango.
    int best = std::numeric_limits<int>::max();
    for (std::size_t i = 0; i + 1 < t.size(); ++i) {
      const int r = rank_[pairKey(t[i], t[i + 1])];
      if (r >= 0 && r < best) best = r;
    }
    if (best == std::numeric_limits<int>::max()) break;

    // Fusionar todas sus apariciones, de izquierda a derecha y sin solapamiento.
    const Merge m = merges_[static_cast<std::size_t>(best)];
    const auto newId = static_cast<std::uint16_t>(kByteVocab + static_cast<std::uint32_t>(best));
    std::size_t w = 0;
    for (std::size_t i = 0; i < t.size();) {
      if (i + 1 < t.size() && t[i] == m.left && t[i + 1] == m.right) {
        t[w++] = newId;
        i += 2;
      } else {
        t[w++] = t[i++];
      }
    }
    t.resize(w);
  }
  out.insert(out.end(), t.begin(), t.end());
}

std::string Tokenizer::decode(const std::vector<std::uint16_t>& tokens) const {
  std::string out;
  for (std::uint16_t id : tokens) out += vocab_.at(id);
  return out;
}

void writeTokens(const std::string& path, const std::vector<std::uint16_t>& tokens) {
  std::ofstream out(path, std::ios::binary);
  if (!out) throw std::runtime_error("no se pudo escribir " + path);
  for (std::uint16_t t : tokens) {
    const char le[2] = {static_cast<char>(t & 0xFFu), static_cast<char>(t >> 8)};
    out.write(le, 2);  // little-endian explícito, sin depender de la máquina
  }
  if (!out) throw std::runtime_error("falló la escritura de " + path);
}

std::vector<std::uint16_t> readTokens(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("no se pudo abrir " + path);
  std::vector<std::uint16_t> tokens;
  unsigned char le[2];
  while (in.read(reinterpret_cast<char*>(le), 2)) {
    tokens.push_back(static_cast<std::uint16_t>(le[0] | (le[1] << 8)));
  }
  if (in.gcount() != 0) throw std::runtime_error(path + " tiene una cantidad impar de bytes");
  return tokens;
}

Split splitTrainVal(const std::vector<std::uint16_t>& tokens, double valFraction) {
  if (!(valFraction > 0.0 && valFraction < 1.0)) {
    throw std::invalid_argument("la fracción de validación debe estar en (0, 1)");
  }
  const auto valCount =
      static_cast<std::size_t>(std::floor(static_cast<double>(tokens.size()) * valFraction));
  const auto cut = tokens.begin() + static_cast<std::ptrdiff_t>(tokens.size() - valCount);
  return {std::vector<std::uint16_t>(tokens.begin(), cut),
          std::vector<std::uint16_t>(cut, tokens.end())};
}

}  // namespace tinyllm::tokenizer
