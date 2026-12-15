#pragma once

// KV cache e historia de la convolución en la memoria de la GPU, con el mismo layout que
// engine::KvCache (ADR-0008): K y V [capa][slot][cabeza][pos][head_dim], historia
// [capa][slot][conv_width − 1][d_model]. Solo desde archivos .cu.

#include <cstddef>

#include "engine/weights.h"
#include "gpu/runtime.h"

namespace tinyllm::gpu {

class DeviceKvCache {
 public:
  DeviceKvCache(const engine::ModelConfig& cfg, std::size_t slots)
      : layers_(static_cast<std::size_t>(cfg.n_layers)),
        slots_(slots),
        heads_(static_cast<std::size_t>(cfg.n_heads)),
        context_(static_cast<std::size_t>(cfg.context)),
        head_dim_(static_cast<std::size_t>(cfg.headDim())),
        conv_rows_(static_cast<std::size_t>(cfg.conv_width) - 1),
        d_model_(static_cast<std::size_t>(cfg.d_model)),
        k_(layers_ * slots_ * heads_ * context_ * head_dim_),
        v_(k_.size()),
        conv_(layers_ * slots_ * conv_rows_ * d_model_) {
    conv_.fillZero();
  }

  // Inicio de la capa `layer`: desde ahí, el slot s y la cabeza h empiezan en
  // ((s · heads) + h) · context · head_dim, como en engine::KvCache.
  float* keys(std::size_t layer) {
    return k_.data() + layer * slots_ * heads_ * context_ * head_dim_;
  }
  float* values(std::size_t layer) {
    return v_.data() + layer * slots_ * heads_ * context_ * head_dim_;
  }
  // Inicio de la capa: el slot s empieza en s · (conv_width − 1) · d_model.
  float* convHistory(std::size_t layer) {
    return conv_.data() + layer * slots_ * conv_rows_ * d_model_;
  }

  // Historia de la convolución del slot en cero, en todas las capas (al empezar una secuencia).
  void resetSlot(std::size_t slot) {
    const std::size_t per_slot = conv_rows_ * d_model_;
    if (per_slot == 0) return;
    for (std::size_t l = 0; l < layers_; ++l) {
      TINYLLM_CUDA_CHECK(cudaMemset(convHistory(l) + slot * per_slot, 0, per_slot * sizeof(float)));
    }
  }

  std::size_t slots() const { return slots_; }
  std::size_t bytes() const { return (k_.size() + v_.size() + conv_.size()) * sizeof(float); }

 private:
  std::size_t layers_, slots_, heads_, context_, head_dim_, conv_rows_, d_model_;
  DeviceBuffer<float> k_, v_, conv_;
};

}  // namespace tinyllm::gpu
