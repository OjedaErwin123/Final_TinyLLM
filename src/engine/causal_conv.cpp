#include "engine/causal_conv.h"

#include <algorithm>

namespace tinyllm::engine::cpu {

void causalConv(const float* x, const float* history, const float* W, const float* b, std::size_t n,
                std::size_t d, std::size_t width, float* out) {
  const std::size_t h = width - 1;  // filas de historia
  for (std::size_t t = 0; t < n; ++t) {
    for (std::size_t c = 0; c < d; ++c) {
      float acc = 0.0f;
      for (std::size_t j = 0; j < width; ++j) {
        // p = posición de la entrada contada desde el inicio de la historia: las primeras h
        // posiciones son la historia, y desde h en adelante empieza x.
        const std::size_t p = t + j;
        float v = 0.0f;
        if (p >= h) {
          v = x[(p - h) * d + c];
        } else if (history != nullptr) {
          v = history[p * d + c];
        }
        acc += W[c * width + j] * v;
      }
      out[t * d + c] = b[c] + acc;
    }
  }
}

void updateConvHistory(float* history, const float* x, std::size_t n, std::size_t d,
                       std::size_t width) {
  const std::size_t h = width - 1;
  if (h == 0) return;
  if (n >= h) {
    std::copy(x + (n - h) * d, x + n * d, history);  // solo quedan las últimas h filas de x
    return;
  }
  // La historia se corre n filas hacia arriba y las n filas de x quedan al final.
  std::copy(history + n * d, history + h * d, history);
  std::copy(x, x + n * d, history + (h - n) * d);
}

}  // namespace tinyllm::engine::cpu
