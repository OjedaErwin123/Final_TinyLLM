#pragma once

// Aplicar un merge (a, b) -> nuevo sobre toda la secuencia (ADR-0004).
//
// Semántica: de izquierda a derecha y sin solapamiento, sin cruzar límites.
//   - Si a != b, dos coincidencias nunca se solapan: se fusionan todas.
//   - Si a == b, en una racha de coincidencias consecutivas se fusionan las que están a
//     distancia par del inicio de la racha: "a a a" -> "(aa) a", "a a a a" -> "(aa)(aa)".
//
// Se calcula en cuatro fases, cada una con la forma de un kernel de GPU:
//   1. selected[i] = ¿empieza en i un par que se fusiona?     (map: selectedAt)
//   2. keep[i]     = ¿sobrevive el token i?                  (map: no es mitad derecha)
//   3. pos         = scan exclusivo de keep                   (dónde cae cada sobreviviente)
//   4. scatter: out[pos[i]] = selected[i] ? nuevo : t[i], y su límite (el de la primera mitad)

#include <cstddef>
#include <cstdint>
#include <vector>

#include "common/hd.h"

namespace tinyllm::tokenizer {

// ¿Hay en i una coincidencia del par (a, b) que no cruza un límite?
TINYLLM_HD inline bool pairMatchAt(const std::uint16_t* tokens, const std::uint8_t* limite,
                                   std::size_t n, std::size_t i, std::uint32_t a, std::uint32_t b) {
  return i + 1 < n && tokens[i] == a && tokens[i + 1] == b && limite[i + 1] == 0;
}

// ¿La coincidencia en i se fusiona? Función pura de la posición (como boundaryBefore).
// Con a == b retrocede hasta el inicio de la racha: O(largo de la racha) por posición.
TINYLLM_HD inline bool selectedAt(const std::uint16_t* tokens, const std::uint8_t* limite,
                                  std::size_t n, std::size_t i, std::uint32_t a, std::uint32_t b) {
  if (!pairMatchAt(tokens, limite, n, i, a, b)) return false;
  if (a != b) return true;
  std::size_t start = i;
  while (start > 0 && pairMatchAt(tokens, limite, n, start - 1, a, b)) --start;
  return (i - start) % 2 == 0;
}

// Scan exclusivo: out[i] = in[0] + ... + in[i-1]. Devuelve el total.
std::size_t exclusiveScan(const std::uint8_t* in, std::size_t n, std::uint32_t* out);

struct MergeStats {
  std::size_t newSize = 0;  // largo de la secuencia después del merge
  std::size_t merged = 0;   // cuántos pares se fusionaron
};

// Aplica el merge (a, b) -> newId sobre tokens/limite, en el lugar.
MergeStats mergePair(std::vector<std::uint16_t>& tokens, std::vector<std::uint8_t>& limite,
                     std::uint32_t a, std::uint32_t b, std::uint16_t newId);

}  // namespace tinyllm::tokenizer
