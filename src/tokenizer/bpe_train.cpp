#include "tokenizer/bpe_train.h"

#include <cstdio>
#include <istream>
#include <ostream>
#include <sstream>
#include <stdexcept>

#include "tokenizer/bpe_count.h"
#include "tokenizer/bpe_merge.h"
#include "tokenizer/pretokenize.h"

namespace tinyllm::tokenizer {

TrainResult trainBpe(std::string_view text, std::size_t numMerges) {
  if (kByteVocab + numMerges > kMaxVocab) {
    throw std::invalid_argument("demasiados merges: el vocabulario no puede pasar de 1024");
  }
  TrainResult result;
  result.tokens.reserve(text.size());
  for (unsigned char c : text) result.tokens.push_back(c);  // unsigned: los bytes >= 0x80
  std::vector<std::uint8_t> limite = computeBoundaries(text);
  std::vector<std::uint32_t> hist(kPairSpace);

  for (std::size_t rank = 0; rank < numMerges; ++rank) {
    countPairs(result.tokens.data(), limite.data(), result.tokens.size(), hist.data());
    const PairCount best = selectBest(hist.data());
    if (best.count < 2) break;  // ya no hay nada que valga la pena fusionar

    const Merge merge{static_cast<std::uint16_t>(keyLeft(best.key)),
                      static_cast<std::uint16_t>(keyRight(best.key))};
    const auto newId = static_cast<std::uint16_t>(kByteVocab + rank);
    const MergeStats st = mergePair(result.tokens, limite, merge.left, merge.right, newId);
    result.merges.push_back(merge);
    result.steps.push_back({merge, best.count, st.merged, st.newSize});
  }
  return result;
}

std::vector<std::string> buildVocab(const std::vector<Merge>& merges) {
  std::vector<std::string> vocab(kByteVocab + merges.size());
  for (std::uint32_t b = 0; b < kByteVocab; ++b) vocab[b] = std::string(1, static_cast<char>(b));
  for (std::size_t r = 0; r < merges.size(); ++r) {
    vocab[kByteVocab + r] = vocab[merges[r].left] + vocab[merges[r].right];
  }
  return vocab;
}

std::string escapeBytes(std::string_view bytes) {
  std::string out;
  for (char c : bytes) {
    const auto b = static_cast<unsigned char>(c);
    if (c == '\n') {
      out += "\\n";
    } else if (c == '"' || c == '\\') {
      out += '\\';
      out += c;
    } else if (b < 0x20 || b == 0x7F) {
      char buf[5];
      std::snprintf(buf, sizeof buf, "\\x%02X", b);
      out += buf;
    } else {
      out += c;  // ASCII imprimible o bytes UTF-8, que se ven bien en un editor
    }
  }
  return out;
}

void writeMerges(std::ostream& out, const std::vector<Merge>& merges) {
  const std::vector<std::string> vocab = buildVocab(merges);
  out << "tinyllm-bpe 1 " << merges.size() << '\n';
  for (std::size_t r = 0; r < merges.size(); ++r) {
    out << merges[r].left << ' ' << merges[r].right << "\t# \""
        << escapeBytes(vocab[kByteVocab + r]) << "\"\n";
  }
}

std::vector<Merge> readMerges(std::istream& in) {
  std::string line;
  if (!std::getline(in, line)) throw std::runtime_error("archivo de merges vacío");
  std::istringstream header(line);
  std::string magic;
  int version = 0;
  std::size_t count = 0;
  if (!(header >> magic >> version >> count) || magic != "tinyllm-bpe" || version != 1) {
    throw std::runtime_error("cabecera inválida: se esperaba 'tinyllm-bpe 1 <cantidad>'");
  }
  if (kByteVocab + count > kMaxVocab) throw std::runtime_error("demasiados merges");

  std::vector<Merge> merges;
  while (merges.size() < count && std::getline(in, line)) {
    line = line.substr(0, line.find('#'));
    std::istringstream fields(line);
    std::uint32_t left = 0;
    std::uint32_t right = 0;
    std::string extra;
    if (!(fields >> left >> right) || (fields >> extra)) {
      throw std::runtime_error("línea de merge inválida: '" + line + "'");
    }
    const std::uint32_t known = kByteVocab + static_cast<std::uint32_t>(merges.size());
    if (left >= known || right >= known) {
      throw std::runtime_error("el merge " + std::to_string(merges.size()) +
                               " usa un token que todavía no existe");
    }
    merges.push_back({static_cast<std::uint16_t>(left), static_cast<std::uint16_t>(right)});
  }
  if (merges.size() != count) {
    throw std::runtime_error("faltan merges: la cabecera dice " + std::to_string(count));
  }
  return merges;
}

}  // namespace tinyllm::tokenizer
