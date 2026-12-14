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

namespace {

// Largo de la secuencia UTF-8 válida y completa que empieza en bytes[i], o 0 si no hay una.
// Un token BPE puede ser medio carácter (por ejemplo, solo "\xC3" de una "á"): esos bytes
// sueltos se escapan, para que el archivo de merges sea siempre UTF-8 válido.
std::size_t utf8SequenceAt(std::string_view bytes, std::size_t i) {
  const auto lead = static_cast<unsigned char>(bytes[i]);
  std::size_t len = 0;
  if (lead >= 0xC2 && lead <= 0xDF) {
    len = 2;
  } else if (lead >= 0xE0 && lead <= 0xEF) {
    len = 3;
  } else if (lead >= 0xF0 && lead <= 0xF4) {
    len = 4;
  } else {
    return 0;  // continuación suelta, o byte que no puede iniciar un carácter
  }
  if (i + len > bytes.size()) return 0;
  for (std::size_t k = 1; k < len; ++k) {
    if ((static_cast<unsigned char>(bytes[i + k]) & 0xC0u) != 0x80u) return 0;
  }
  return len;
}

}  // namespace

std::string escapeBytes(std::string_view bytes) {
  std::string out;
  for (std::size_t i = 0; i < bytes.size();) {
    const char c = bytes[i];
    const auto b = static_cast<unsigned char>(c);
    if (b >= 0x80) {
      if (const std::size_t len = utf8SequenceAt(bytes, i)) {
        out.append(bytes.substr(i, len));  // carácter completo: se ve bien en un editor
        i += len;
        continue;
      }
    }
    if (c == '\n') {
      out += "\\n";
    } else if (c == '"' || c == '\\') {
      out += '\\';
      out += c;
    } else if (b < 0x20 || b >= 0x7F) {
      char buf[5];
      std::snprintf(buf, sizeof buf, "\\x%02X", b);
      out += buf;
    } else {
      out += c;
    }
    ++i;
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
