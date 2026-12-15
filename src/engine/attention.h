#pragma once

// Atención causal multi-cabeza, con ventana deslizante opcional, sobre el KV cache (issue #17).
//
// La query en la posición p atiende las claves k con k ≤ p y, si window > 0, p − k < window:
//   y = softmax(q·Kᵀ / √head_dim) · V   (por cabeza; las cabezas se concatenan en la salida).
// La proyección de salida (proj) no está aquí: la aplica el motor con cpu::linear.
//
// Una sola función para prefill y decode: escribe K y V de las n posiciones nuevas
// [first_pos, first_pos + n) en el cache del slot y después calcula la atención de esas n queries
// leyendo el cache. Prefill = first_pos 0 y n tokens; decode = n 1 en la posición actual.
// Las dos fases hacen las mismas cuentas en el mismo orden para cada query: el forward completo y
// prefill + pasos de decode dan resultados idénticos bit a bit.

#include <cstddef>

#include "engine/kv_cache.h"
#include "engine/weights.h"

namespace tinyllm::engine::cpu {

// qkv[n, 3·d_model]: salida de la capa qkv (por fila: q, luego k, luego v; la cabeza h usa las
// columnas h·head_dim .. +head_dim de cada uno). out[n, d_model].
// Precondición: first_pos + n ≤ context y slot < cache.slots().
void attention(const float* qkv, std::size_t n, std::size_t first_pos, const ModelConfig& cfg,
               KvCache& cache, std::size_t layer, std::size_t slot, float* out);

// Lo mismo, solo para las cabezas [head_begin, head_end). Las cabezas no comparten nada (cada una
// tiene su K, su V y sus columnas de salida): el backend cpu-mt las reparte entre hilos.
void attentionHeads(const float* qkv, std::size_t n, std::size_t first_pos, const ModelConfig& cfg,
                    KvCache& cache, std::size_t layer, std::size_t slot, std::size_t head_begin,
                    std::size_t head_end, float* out);

}  // namespace tinyllm::engine::cpu
