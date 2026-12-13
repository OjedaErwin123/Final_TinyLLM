#include "tokenizer/bpe_count.h"

#include <algorithm>
#include <cassert>

namespace tinyllm::tokenizer {

void countPairs(const std::uint16_t* tokens, const std::uint8_t* limite, std::size_t n,
                std::uint32_t* hist) {
  std::fill(hist, hist + kPairSpace, 0u);
  for (std::size_t i = 0; i + 1 < n; ++i) {
    assert(tokens[i] < kMaxVocab && tokens[i + 1] < kMaxVocab);
    if (limite[i + 1] == 0) {
      ++hist[pairKey(tokens[i], tokens[i + 1])];
    }
  }
}

PairCount selectBest(const std::uint32_t* hist) {
  std::uint64_t best = ~std::uint64_t{0};
  for (std::uint32_t key = 0; key < kPairSpace; ++key) {
    if (hist[key] > 0) {
      best = std::min(best, packCandidate(hist[key], key));
    }
  }
  if (best == ~std::uint64_t{0}) return {};
  return {unpackKey(best), unpackCount(best)};
}

}  // namespace tinyllm::tokenizer
