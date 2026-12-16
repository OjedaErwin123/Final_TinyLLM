#pragma once

// Backend gpu-naive: el motor completo en la GPU con los kernels naive (issue #27).
//
// Header de C++ común: se puede incluir desde archivos .cpp (el servidor, las apps, los tests). La
// implementación vive en gpu_engine.cu y se esconde detrás de un puntero (pimpl), para que nada de
// CUDA ni de cuda_compat.h llegue a quien lo incluye.
//
// Mismo contrato que engine::Engine y mismo camino que CpuEngine: las filas se agrupan por
// secuencia; lineales, LayerNorm, GELU y residuales van sobre todas las filas, y la convolución y
// la atención usan la descripción de cada fila. Rangos NVTX: "prefill" y "decode".

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "engine/engine.h"
#include "engine/weights.h"
#include "gpu/gpu_options.h"

namespace tinyllm::gpu {

class GpuEngine final : public engine::Engine {
 public:
  // Copia los pesos a la GPU. Con las opciones por defecto es gpu-naive.
  GpuEngine(const engine::Weights& weights, std::size_t slots, GpuOptions options = {});
  ~GpuEngine() override;

  GpuEngine(const GpuEngine&) = delete;
  GpuEngine& operator=(const GpuEngine&) = delete;

  const engine::ModelConfig& config() const override;
  std::size_t slots() const override;
  std::vector<float> forward(const std::vector<std::int32_t>& tokens) override;
  std::vector<float> prefill(std::size_t slot, const std::vector<std::int32_t>& tokens) override;
  std::vector<float> decode(const std::vector<std::size_t>& slots,
                            const std::vector<std::int32_t>& tokens) override;
  std::size_t position(std::size_t slot) const override;
  void rewind(std::size_t slot, std::size_t pos) override;

  const char* backend() const;  // "GPU (nvcc)" o "CPU emulation (threads)"
  const GpuOptions& options() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace tinyllm::gpu
