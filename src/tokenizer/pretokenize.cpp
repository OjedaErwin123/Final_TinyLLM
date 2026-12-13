#include "tokenizer/pretokenize.h"

namespace tinyllm::tokenizer {

namespace {
const std::uint8_t* asBytes(std::string_view text) {
  return reinterpret_cast<const std::uint8_t*>(text.data());
}
}  // namespace

std::vector<std::uint8_t> computeBoundaries(std::string_view text) {
  const std::uint8_t* bytes = asBytes(text);
  std::vector<std::uint8_t> limite(text.size());
  for (std::size_t i = 0; i < text.size(); ++i) {
    limite[i] = boundaryBefore(bytes, text.size(), i) ? 1 : 0;
  }
  return limite;
}

std::vector<std::string_view> splitChunks(std::string_view text) {
  std::vector<std::string_view> chunks;
  const std::uint8_t* bytes = asBytes(text);
  std::size_t start = 0;
  for (std::size_t i = 1; i <= text.size(); ++i) {
    if (i == text.size() || boundaryBefore(bytes, text.size(), i)) {
      chunks.push_back(text.substr(start, i - start));
      start = i;
    }
  }
  return chunks;
}

}  // namespace tinyllm::tokenizer
