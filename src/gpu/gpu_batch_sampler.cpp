#include "gpu/gpu_batch_sampler.h"

#include <algorithm>
#include <stdexcept>

namespace tinyllm::gpu {

GpuBatchSampler::GpuBatchSampler(std::size_t min_rows)
    : min_rows_(std::max<std::size_t>(1, min_rows)) {}

std::vector<std::int32_t> GpuBatchSampler::sample(
    const float* logits, std::size_t rows, std::size_t vocab,
    const std::vector<sampling::SamplingParams>& params, const std::vector<float>& u) {
  sampling::checkBatch(rows, params, u);
  if (vocab > GpuSampler::kMaxVocab) {
    throw std::invalid_argument("el vocabulario no entra en el sampling de la GPU");
  }
  std::vector<std::int32_t> tokens(rows);
  for (const std::vector<std::size_t>& group : sampling::groupByParams(params)) {
    const sampling::SamplingParams& p = params[group.front()];
    if (group.size() < min_rows_) {
      for (const std::size_t r : group) {
        tokens[r] = sampling::sample(logits + r * vocab, vocab, p, u[r]);
      }
      continue;
    }
    // Un solo grupo con todas las filas: se usan los buffers tal cual, sin juntar nada.
    const bool whole = group.size() == rows;
    if (!whole) {
      logits_.resize(group.size() * vocab);
      u_.resize(group.size());
      for (std::size_t i = 0; i < group.size(); ++i) {
        std::copy_n(logits + group[i] * vocab, vocab, logits_.begin() + i * vocab);
        u_[i] = u[group[i]];
      }
    }
    const std::vector<std::int32_t> got = gpu_.sample(whole ? logits : logits_.data(), group.size(),
                                                      vocab, p, whole ? u.data() : u_.data());
    for (std::size_t i = 0; i < group.size(); ++i) tokens[group[i]] = got[i];
  }
  return tokens;
}

}  // namespace tinyllm::gpu
