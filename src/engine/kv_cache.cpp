#include "engine/kv_cache.h"

#include <algorithm>

namespace tinyllm::engine {

KvCache::KvCache(const ModelConfig& cfg, std::size_t slots)
    : layers_(static_cast<std::size_t>(cfg.n_layers)),
      slots_(slots),
      heads_(static_cast<std::size_t>(cfg.n_heads)),
      context_(static_cast<std::size_t>(cfg.context)),
      head_dim_(static_cast<std::size_t>(cfg.headDim())),
      conv_rows_(static_cast<std::size_t>(cfg.conv_width) - 1),
      d_model_(static_cast<std::size_t>(cfg.d_model)),
      k_(layers_ * slots_ * heads_ * context_ * head_dim_),
      v_(k_.size()),
      conv_(layers_ * slots_ * conv_rows_ * d_model_) {}

std::size_t KvCache::kvIndex(std::size_t layer, std::size_t slot, std::size_t head) const {
  return ((layer * slots_ + slot) * heads_ + head) * context_ * head_dim_;
}

float* KvCache::keys(std::size_t layer, std::size_t slot, std::size_t head) {
  return k_.data() + kvIndex(layer, slot, head);
}
float* KvCache::values(std::size_t layer, std::size_t slot, std::size_t head) {
  return v_.data() + kvIndex(layer, slot, head);
}
const float* KvCache::keys(std::size_t layer, std::size_t slot, std::size_t head) const {
  return k_.data() + kvIndex(layer, slot, head);
}
const float* KvCache::values(std::size_t layer, std::size_t slot, std::size_t head) const {
  return v_.data() + kvIndex(layer, slot, head);
}

float* KvCache::convHistory(std::size_t layer, std::size_t slot) {
  return conv_.data() + (layer * slots_ + slot) * conv_rows_ * d_model_;
}

void KvCache::resetSlot(std::size_t slot) {
  for (std::size_t l = 0; l < layers_; ++l) {
    float* h = convHistory(l, slot);
    std::fill(h, h + conv_rows_ * d_model_, 0.0f);
  }
}

}  // namespace tinyllm::engine
