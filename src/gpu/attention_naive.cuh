#pragma once

// Convolución causal y atención naive en GPU (issue #26). Gemelos de engine/causal_conv.h y
// engine/attention.h, generalizados a un batch de filas de distintas secuencias:
//
//   Cada fila r de la entrada pertenece a una secuencia (slot) y está en una posición absoluta.
//   Las filas consecutivas de una misma secuencia forman un grupo: un prefill es 1 grupo de n filas
//   y un decode en batch son B grupos de 1 fila. Estas descripciones viven en la GPU (RowInfo y
//   GroupInfo) y las arma el motor.
//
// Atención en 3 kernels (más uno que escribe K y V en el caché):
//   scores = q·Kᵀ/√head_dim con máscara causal y de ventana  →  softmax por fila  →  · V
// Los puntajes de todas las filas, cabezas y posiciones pasan por la memoria global: es la versión
// que el kernel fusionado del M7 tiene que mejorar. Solo desde archivos .cu.

#include <cstddef>
#include <cstdint>

#include "common/hd.h"
#include "engine/weights.h"
#include "gpu/kv_cache.cuh"

namespace tinyllm::gpu::naive {

struct RowInfo {
  std::int32_t slot;         // secuencia de la fila
  std::int32_t pos;          // posición absoluta
  std::int32_t group_start;  // primera fila de su grupo
};

struct GroupInfo {
  std::int32_t slot;
  std::int32_t start;  // primera fila
  std::int32_t rows;
};

// out[r][c] = b[c] + Σ_j W[c][j] · x[pos_r − (w−1) + j][c]. Las posiciones anteriores al grupo de
// la fila salen de la historia de su slot (las últimas w − 1 entradas, de la más vieja a la nueva).
void causalConv(const float* x, const RowInfo* rows, std::size_t n, const float* history,
                std::size_t d, std::size_t width, const float* W, const float* b, float* out);

// Historia de cada grupo ← últimas w − 1 filas de [historia; filas del grupo]. Va después de
// causalConv (que necesita la historia vieja).
void updateConvHistory(const float* x, const GroupInfo* groups, std::size_t num_groups,
                       float* history, std::size_t d, std::size_t width);

// Primera clave visible desde la posición pos: con ventana w, la más vieja es pos − w + 1.
TINYLLM_HD inline std::size_t firstKey(std::size_t pos, std::size_t window) {
  return (window > 0 && pos + 1 > window) ? pos + 1 - window : 0;
}

// Escribe K y V de las n filas en el caché de la capa (primer paso de las dos atenciones).
void writeKv(const float* qkv, const RowInfo* rows, std::size_t n, const engine::ModelConfig& cfg,
             float* keys, float* values);

// Escribe K y V de las n filas en el caché de la capa y calcula la atención de esas n queries.
// qkv[n, 3d], out[n, d]. `scores` es un buffer de trabajo de n · heads · context floats.
// warp_softmax: el softmax con un warp por fila de warp_ops (#33) en vez de un hilo por fila.
void attention(const float* qkv, const RowInfo* rows, std::size_t n, const engine::ModelConfig& cfg,
               float* keys, float* values, float* scores, float* out, bool warp_softmax = false);

}  // namespace tinyllm::gpu::naive
