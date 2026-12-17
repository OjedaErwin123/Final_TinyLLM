#pragma once

// Sampling del servidor en la GPU (EXP-009): implementa sampling::BatchSampler con GpuSampler.
//
// Cada grupo de filas con los mismos parámetros es una llamada a GpuSampler::sample (copia los
// logits y los u a la GPU, un bloque por fila, y trae los tokens). Los grupos de menos de min_rows
// filas se sortean en la CPU: con pocas filas, las copias y el lanzamiento cuestan más que el
// sorteo (§6.2.1: la GPU gana desde 4 filas).
//
// Mismo token que la CPU salvo en casi-empates de la CDF (ver gpu/sampling_gpu.h): con greedy,
// top-k = 1 o u = 0 es exactamente el mismo.
//
// Header de C++ común: se puede usar desde archivos .cpp.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "gpu/sampling_gpu.h"
#include "sampling/batch_sampler.h"

namespace tinyllm::gpu {

class GpuBatchSampler final : public sampling::BatchSampler {
 public:
  static constexpr std::size_t kDefaultMinRows = 4;

  explicit GpuBatchSampler(std::size_t min_rows = kDefaultMinRows);

  // Lanza std::invalid_argument si vocab supera GpuSampler::kMaxVocab.
  std::vector<std::int32_t> sample(const float* logits, std::size_t rows, std::size_t vocab,
                                   const std::vector<sampling::SamplingParams>& params,
                                   const std::vector<float>& u) override;
  std::string name() const override { return "gpu"; }

 private:
  GpuSampler gpu_;
  std::size_t min_rows_;
  std::vector<float> logits_, u_;  // filas de un grupo, juntas, cuando no son el batch entero
};

}  // namespace tinyllm::gpu
