#pragma once

// Entrenamiento y encode BPE en la GPU (issue #29, ADR-0004). Header de C++ común: se puede usar
// desde archivos .cpp. Mismo algoritmo y mismas funciones de posición que la CPU
// (tokenizer/pretokenize.h, bpe_count.h, bpe_merge.h), así que los merges son idénticos.
//
// Cada paso del entrenamiento, todo en la GPU salvo leer el par ganador (8 bytes):
//   límites (una vez)  map: boundaryBefore(i)
//   histograma         map + atomicAdd sobre 2²⁰ contadores
//   mejor par          reducción por bloque + atomicMin de 64 bits sobre ((~cuenta) << 32) | clave
//   merge              selected (map) → keep (map) → scan exclusivo → scatter

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

#include "tokenizer/bpe_train.h"

namespace tinyllm::gpu {

// Como tokenizer::trainBpe: mismos merges, mismos pasos y misma secuencia final.
tokenizer::TrainResult trainBpeGpu(std::string_view text, std::size_t numMerges);

// Aplica los merges en orden de rango sobre todo el texto (como Tokenizer::encode).
std::vector<std::uint16_t> encodeGpu(std::string_view text,
                                     const std::vector<tokenizer::Merge>& merges);

}  // namespace tinyllm::gpu
