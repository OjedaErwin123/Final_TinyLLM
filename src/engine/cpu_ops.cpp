#include "engine/cpu_ops.h"

#include <cmath>

namespace tinyllm::engine::cpu {

void embedding(const float* tok_emb, const float* pos_emb, const std::int32_t* tokens,
               std::size_t n, std::size_t first_pos, std::size_t d, float* out) {
  for (std::size_t i = 0; i < n; ++i) {
    const float* t = tok_emb + static_cast<std::size_t>(tokens[i]) * d;
    const float* p = pos_emb + (first_pos + i) * d;
    float* o = out + i * d;
    for (std::size_t j = 0; j < d; ++j) o[j] = t[j] + p[j];
  }
}

void layerNorm(const float* x, const float* w, const float* b, std::size_t n, std::size_t d,
               float* out) {
  const float inv_d = 1.0f / static_cast<float>(d);
  for (std::size_t i = 0; i < n; ++i) {
    const float* row = x + i * d;
    // Dos pasadas: primero la media y después la varianza de (x − media). Restar la media antes de
    // elevar al cuadrado evita la cancelación catastrófica de E[x²] − E[x]².
    float sum = 0.0f;
    for (std::size_t j = 0; j < d; ++j) sum += row[j];
    const float mean = sum * inv_d;
    float sq = 0.0f;
    for (std::size_t j = 0; j < d; ++j) {
      const float c = row[j] - mean;
      sq += c * c;
    }
    const float rstd = 1.0f / std::sqrt(sq * inv_d + kLayerNormEps);  // varianza sesgada
    float* o = out + i * d;
    for (std::size_t j = 0; j < d; ++j) o[j] = (row[j] - mean) * rstd * w[j] + b[j];
  }
}

void geluInPlace(float* x, std::size_t count) {
  const float inv_sqrt2 = 0.70710678118654752440f;
  for (std::size_t i = 0; i < count; ++i) x[i] = 0.5f * x[i] * (1.0f + std::erf(x[i] * inv_sqrt2));
}

void linear(const float* x, const float* W, const float* b, std::size_t n, std::size_t in,
            std::size_t out, float* y) {
  linearColumns(x, W, b, n, in, out, 0, out, y);
}

void linearColumns(const float* x, const float* W, const float* b, std::size_t n, std::size_t in,
                   std::size_t out, std::size_t col_begin, std::size_t col_end, float* y) {
  for (std::size_t i = 0; i < n; ++i) {
    const float* xi = x + i * in;
    float* yi = y + i * out;
    for (std::size_t j = col_begin; j < col_end; ++j) {
      const float* wj = W + j * in;  // fila j de W: contigua, igual que xi
      float acc = 0.0f;
      for (std::size_t k = 0; k < in; ++k) acc += xi[k] * wj[k];
      yi[j] = b != nullptr ? acc + b[j] : acc;
    }
  }
}

void addInPlace(float* y, const float* x, std::size_t count) {
  for (std::size_t i = 0; i < count; ++i) y[i] += x[i];
}

}  // namespace tinyllm::engine::cpu
