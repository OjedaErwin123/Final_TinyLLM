#pragma once

// Kernels naive del motor (backend gpu-naive, issue #25): la primera versión correcta de cada
// operación, un hilo por elemento de salida, sin memoria compartida. Son la línea base de las
// optimizaciones del M7 y el gemelo de cada función de engine/cpu_ops.h.
//
// Todas las funciones reciben punteros del DISPOSITIVO, lanzan el kernel y comprueban el
// lanzamiento (TINYLLM_CHECK_LAST). Solo se incluyen desde archivos .cu (ver gpu/runtime.h).

#include <cstddef>
#include <cstdint>

namespace tinyllm::gpu::naive {

constexpr int kBlock = 128;  // hilos por bloque (4 warps)

// out[i, :] = tok_emb[tokens[i], :] + pos_emb[positions[i], :], i en [0, n). A diferencia de
// cpu::embedding, cada fila trae su posición: en un decode en batch cada secuencia está en otra.
void embedding(const float* tok_emb, const float* pos_emb, const std::int32_t* tokens,
               const std::int32_t* positions, std::size_t n, std::size_t d, float* out);

// Un hilo por fila: dos pasadas (media, varianza sesgada), eps 1e-5, como cpu::layerNorm.
void layerNorm(const float* x, const float* w, const float* b, std::size_t n, std::size_t d,
               float* out);

// y[n, out] = x[n, in] · W[out, in]ᵀ + b. Un hilo por elemento de salida. b puede ser nullptr.
void linear(const float* x, const float* W, const float* b, std::size_t n, std::size_t in,
            std::size_t out, float* y);

// x ← 0,5·x·(1 + erf(x/√2)), elemento a elemento.
void geluInPlace(float* x, std::size_t count);

// y ← y + x, elemento a elemento.
void addInPlace(float* y, const float* x, std::size_t count);

}  // namespace tinyllm::gpu::naive
