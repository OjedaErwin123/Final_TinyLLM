#pragma once

// GEMM con tiles en memoria compartida para los lineales (issue #30, EXP-006).
//
//   y[n, out] = x[n, in] · W[out, in]ᵀ + b
//
// Mismo contrato que naive::linear. Cada bloque de TILE × TILE hilos calcula un tile de y: recorre
// `in` de a TILE columnas, carga un tile de x y uno de W en memoria compartida y cada hilo acumula
// su producto. Cada valor cargado de la memoria global se usa TILE veces en vez de una
// (ec2/03_memory_tiling/03_tiled_matmul.cu).
//
// W se guarda por filas de salida ([out][in]): para el producto es la matriz "N" en column-major.
// Se carga con corner turning (ec2/04_performance/03_corner_turning.cu): hilos vecinos (tx) leen
// columnas `k` vecinas de una misma fila de W, que son contiguas, y se guarda transpuesto en la
// memoria compartida. El +1 de la fila del tile de W evita los conflictos de bancos de esa
// escritura transpuesta (05_bank_conflicts_padding.cu). Los bordes (n, in u out no múltiplos de
// TILE) se rellenan con 0 al cargar y no se escriben (04_tiled_matmul_boundary.cu).
//
// Cada hilo acumula su salida con k = 0, 1, …, in − 1 en orden, igual que naive::linear: los tiles
// cambian de dónde se leen los datos, no el orden de las sumas. El resultado es idéntico bit a bit
// al naive (lo comprueban test_gemm_tiled y los golden en la T4). Los ceros del relleno no cambian
// la suma. Solo se incluye desde archivos .cu.

#include <cstddef>

namespace tinyllm::gpu::tiled {

// tile: 8, 16 o 32. Lanza std::invalid_argument con otro valor.
void linear(const float* x, const float* W, const float* b, std::size_t n, std::size_t in,
            std::size_t out, float* y, int tile);

}  // namespace tinyllm::gpu::tiled
