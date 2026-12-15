#include "engine/attention.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace tinyllm::engine::cpu {

void attention(const float* qkv, std::size_t n, std::size_t first_pos, const ModelConfig& cfg,
               KvCache& cache, std::size_t layer, std::size_t slot, float* out) {
  attentionHeads(qkv, n, first_pos, cfg, cache, layer, slot, 0,
                 static_cast<std::size_t>(cfg.n_heads), out);
}

void attentionHeads(const float* qkv, std::size_t n, std::size_t first_pos, const ModelConfig& cfg,
                    KvCache& cache, std::size_t layer, std::size_t slot, std::size_t head_begin,
                    std::size_t head_end, float* out) {
  const std::size_t d = static_cast<std::size_t>(cfg.d_model);
  const std::size_t hd = static_cast<std::size_t>(cfg.headDim());
  const std::size_t window = static_cast<std::size_t>(cfg.window);
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

  // 1. K y V de las posiciones nuevas al cache.
  for (std::size_t h = head_begin; h < head_end; ++h) {
    float* K = cache.keys(layer, slot, h);
    float* V = cache.values(layer, slot, h);
    for (std::size_t i = 0; i < n; ++i) {
      const float* row = qkv + i * 3 * d;
      std::copy(row + d + h * hd, row + d + (h + 1) * hd, K + (first_pos + i) * hd);
      std::copy(row + 2 * d + h * hd, row + 2 * d + (h + 1) * hd, V + (first_pos + i) * hd);
    }
  }

  // 2. Cada query contra las claves permitidas. Softmax restando el máximo: exp nunca desborda.
  std::vector<float> weights(first_pos + n);
  for (std::size_t h = head_begin; h < head_end; ++h) {
    const float* K = cache.keys(layer, slot, h);
    const float* V = cache.values(layer, slot, h);
    for (std::size_t i = 0; i < n; ++i) {
      const std::size_t p = first_pos + i;
      const std::size_t lo = (window > 0 && p + 1 > window) ? p + 1 - window : 0;
      const float* q = qkv + i * 3 * d + h * hd;

      float max_score = -INFINITY;
      for (std::size_t k = lo; k <= p; ++k) {
        float s = 0.0f;
        for (std::size_t j = 0; j < hd; ++j) s += q[j] * K[k * hd + j];
        s *= scale;
        weights[k - lo] = s;
        max_score = std::max(max_score, s);
      }
      float sum = 0.0f;
      for (std::size_t k = lo; k <= p; ++k) {
        weights[k - lo] = std::exp(weights[k - lo] - max_score);
        sum += weights[k - lo];
      }

      float* o = out + i * d + h * hd;
      std::fill(o, o + hd, 0.0f);
      for (std::size_t k = lo; k <= p; ++k) {
        const float w = weights[k - lo];
        for (std::size_t j = 0; j < hd; ++j) o[j] += w * V[k * hd + j];
      }
      const float inv_sum = 1.0f / sum;
      for (std::size_t j = 0; j < hd; ++j) o[j] *= inv_sum;
    }
  }
}

}  // namespace tinyllm::engine::cpu
