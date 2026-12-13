#include "tokenizer/bpe_merge.h"

#include <cassert>

namespace tinyllm::tokenizer {

std::size_t exclusiveScan(const std::uint8_t* in, std::size_t n, std::uint32_t* out) {
  std::uint32_t running = 0;
  for (std::size_t i = 0; i < n; ++i) {
    out[i] = running;
    running += in[i];
  }
  return running;
}

MergeStats mergePair(std::vector<std::uint16_t>& tokens, std::vector<std::uint8_t>& limite,
                     std::uint32_t a, std::uint32_t b, std::uint16_t newId) {
  assert(tokens.size() == limite.size());
  const std::size_t n = tokens.size();
  MergeStats stats;
  if (n == 0) return stats;

  // Fase 1: qué posiciones empiezan un par fusionado.
  std::vector<std::uint8_t> selected(n);
  for (std::size_t i = 0; i < n; ++i) {
    selected[i] = selectedAt(tokens.data(), limite.data(), n, i, a, b) ? 1 : 0;
    stats.merged += selected[i];
  }

  // Fase 2: sobrevive todo token que no sea la mitad derecha de un par fusionado.
  std::vector<std::uint8_t> keep(n);
  for (std::size_t i = 0; i < n; ++i) {
    keep[i] = (i > 0 && selected[i - 1]) ? 0 : 1;
  }

  // Fase 3: posición de cada sobreviviente en la secuencia nueva.
  std::vector<std::uint32_t> pos(n);
  stats.newSize = exclusiveScan(keep.data(), n, pos.data());

  // Fase 4: scatter. El límite del token fusionado es el de su primera mitad.
  std::vector<std::uint16_t> outTokens(stats.newSize);
  std::vector<std::uint8_t> outLimite(stats.newSize);
  for (std::size_t i = 0; i < n; ++i) {
    if (keep[i]) {
      outTokens[pos[i]] = selected[i] ? newId : tokens[i];
      outLimite[pos[i]] = limite[i];
    }
  }

  assert(stats.newSize + stats.merged == n);
  tokens.swap(outTokens);
  limite.swap(outLimite);
  return stats;
}

}  // namespace tinyllm::tokenizer
