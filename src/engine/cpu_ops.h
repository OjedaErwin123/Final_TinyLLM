#pragma once

// Operaciones del transformer en CPU, secuenciales (backend cpu-seq). Son la especificación
// ejecutable contra la que se comparan los kernels de GPU y la versión multihilo.
//
// Todas trabajan sobre matrices row-major de floats. Convenciones (WEIGHT_ORDER_DOC de model.py):
//   - Lineal: y = x·Wᵀ + b, con W en [out, in] como nn.Linear.
//   - LayerNorm: varianza sesgada (divide por d, no por d − 1), eps = 1e-5.
//   - GELU: forma exacta 0,5·x·(1 + erf(x/√2)), no la aproximación con tanh.
// Precondición de todas: los punteros apuntan a buffers del tamaño indicado y la salida no se
// solapa con las entradas, salvo en las operaciones "InPlace".

#include <cstddef>
#include <cstdint>

namespace tinyllm::engine::cpu {

constexpr float kLayerNormEps = 1e-5f;

// out[i, :] = tok_emb[tokens[i], :] + pos_emb[first_pos + i, :], para i en [0, n).
// Precondición: tokens[i] < vocab y first_pos + n <= context (los valida quien llama).
void embedding(const float* tok_emb, const float* pos_emb, const std::int32_t* tokens,
               std::size_t n, std::size_t first_pos, std::size_t d, float* out);

// Normaliza cada una de las n filas de largo d: (x − media) / √(var + eps) · w + b.
void layerNorm(const float* x, const float* w, const float* b, std::size_t n, std::size_t d,
               float* out);

// x ← GELU(x), elemento a elemento.
void geluInPlace(float* x, std::size_t count);

// y[n, out] = x[n, in] · W[out, in]ᵀ + b[out]. b puede ser nullptr (el un-embedding no tiene
// sesgo).
void linear(const float* x, const float* W, const float* b, std::size_t n, std::size_t in,
            std::size_t out, float* y);

// Lo mismo que linear, pero solo las columnas de salida [col_begin, col_end) de cada fila. El
// backend cpu-mt reparte las columnas entre hilos: cada salida se calcula igual que en linear.
void linearColumns(const float* x, const float* W, const float* b, std::size_t n, std::size_t in,
                   std::size_t out, std::size_t col_begin, std::size_t col_end, float* y);

// y ← y + x, elemento a elemento (las conexiones residuales).
void addInPlace(float* y, const float* x, std::size_t count);

}  // namespace tinyllm::engine::cpu
