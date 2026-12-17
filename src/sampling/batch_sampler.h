#pragma once

// Sortear un batch de filas de logits (EXP-009): la estrategia que usa el servidor en cada paso.
//
// El servidor no sabe dónde se sortea. CpuBatchSampler recorre las filas con sampling::sample;
// gpu::GpuBatchSampler (gpu/gpu_batch_sampler.h) manda a la GPU los grupos de filas con los mismos
// parámetros. Cada request puede traer su temperatura, top-k y top-p: groupByParams arma los
// grupos.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "sampling/sampler.h"

namespace tinyllm::sampling {

bool sameParams(const SamplingParams& a, const SamplingParams& b);

// Índices de las filas agrupados por parámetros iguales, en el orden de su primera aparición.
std::vector<std::vector<std::size_t>> groupByParams(const std::vector<SamplingParams>& params);

class BatchSampler {
 public:
  virtual ~BatchSampler() = default;

  // logits: rows × vocab contiguos; params[r] y u[r] son los de la fila r. Un token por fila.
  // Lanza std::invalid_argument si params o u no tienen rows elementos.
  virtual std::vector<std::int32_t> sample(const float* logits, std::size_t rows, std::size_t vocab,
                                           const std::vector<SamplingParams>& params,
                                           const std::vector<float>& u) = 0;
  virtual std::string name() const = 0;
};

class CpuBatchSampler final : public BatchSampler {
 public:
  std::vector<std::int32_t> sample(const float* logits, std::size_t rows, std::size_t vocab,
                                   const std::vector<SamplingParams>& params,
                                   const std::vector<float>& u) override;
  std::string name() const override { return "cpu"; }
};

// La validación que comparten las implementaciones.
void checkBatch(std::size_t rows, const std::vector<SamplingParams>& params,
                const std::vector<float>& u);

}  // namespace tinyllm::sampling
