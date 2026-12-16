#pragma once

// Kernels con reducciones por warp para el decode (issues #31 y #33, EXP-007).
//
// En el decode hay pocas filas (1 con batch 1, B con batch B) y los kernels naive reparten el
// trabajo de a un hilo por fila (layer norm, softmax) o de a un hilo por salida con una suma larga
// en serie (lineal): pocos hilos, cada uno con cientos o miles de pasos dependientes. Aquí cada
// fila (o cada salida del lineal) la hace un warp: los 32 hilos recorren el vector con paso 32 —
// lecturas contiguas, coalescentes— y juntan sus sumas parciales con __shfl_xor_sync
// (ec2/08_reduction/05_warp_reduce.cu, 06_warp_level_kernel.cu).
//
// El orden de las sumas cambia respecto del naive (32 sumas parciales y un árbol): el resultado no
// es idéntico bit a bit; queda dentro de la cota de error de cada operación (test_warp_ops). Solo
// se incluye desde archivos .cu.

#include <cstddef>
#include <cstdint>

#include "gpu/attention_naive.cuh"

namespace tinyllm::gpu::warp {

constexpr int kWarpsPerBlock = 4;  // bloques de 128 hilos
constexpr int kMaxGemvRows = 16;   // filas máximas del GEMV en batch

// GEMV en batch: y[n, out] = x[n, in] · W[out, in]ᵀ + b, con n ≤ kMaxGemvRows. Un warp por salida
// j: lee la fila j de W una sola vez (contigua, coalescente) y la multiplica por las n filas de x.
// Así el decode lee los pesos una vez por paso, sea cual sea el batch. b puede ser nullptr. Lanza
// std::invalid_argument si n > kMaxGemvRows.
void linear(const float* x, const float* W, const float* b, std::size_t n, std::size_t in,
            std::size_t out, float* y);

// LayerNorm con un warp por fila: las mismas dos pasadas que cpu::layerNorm (media; varianza
// sesgada), eps 1e-5, con cada suma repartida entre los 32 hilos.
void layerNorm(const float* x, const float* w, const float* b, std::size_t n, std::size_t d,
               float* out);

// Softmax de la atención con un warp por (fila, cabeza), sobre las claves visibles [lo, pos]:
// máximo, exponenciales y suma con reducciones por warp. Mismo contrato que el softmax de la
// atención naive (scores[n, heads, context], en el lugar).
void softmax(const naive::RowInfo* rows, std::size_t n, std::size_t heads, std::size_t context,
             std::size_t window, float* scores);

}  // namespace tinyllm::gpu::warp
