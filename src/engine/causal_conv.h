#pragma once

// Convolución causal por canal (depthwise) del bloque, en CPU (issue #16, WEIGHT_ORDER_DOC):
//
//   out[t][c] = b[c] + Σ_{j=0..w−1} W[c][j] · x[t − (w−1) + j][c],   W en [d, w].
//
// Las posiciones anteriores al primer token del bloque salen de `history`: las últimas w − 1
// entradas ya procesadas, de la más vieja a la más nueva, [w − 1, d]. Al empezar una secuencia la
// historia es cero (la referencia rellena con ceros antes de la posición 0).
//
// Un mismo par de funciones sirve para las dos fases:
//   prefill:  causalConv(x[0..n)) con historia en cero, y luego updateConvHistory(x[0..n)).
//   decode:   causalConv(x de 1 token) con la historia, y luego updateConvHistory(ese token).
// Cada salida suma los mismos términos en el mismo orden en las dos fases, así que dan resultados
// idénticos bit a bit.

#include <cstddef>

namespace tinyllm::engine::cpu {

// out[n, d]. history[w − 1, d], o nullptr para una historia de ceros.
void causalConv(const float* x, const float* history, const float* W, const float* b, std::size_t n,
                std::size_t d, std::size_t width, float* out);

// history ← las últimas w − 1 filas de [history; x[0..n)]. Con w = 1 no hay historia.
void updateConvHistory(float* history, const float* x, std::size_t n, std::size_t d,
                       std::size_t width);

}  // namespace tinyllm::engine::cpu
