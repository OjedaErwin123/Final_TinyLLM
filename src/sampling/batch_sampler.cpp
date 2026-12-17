#include "sampling/batch_sampler.h"

#include <stdexcept>

namespace tinyllm::sampling {

bool sameParams(const SamplingParams& a, const SamplingParams& b) {
  return a.greedy == b.greedy && a.temperature == b.temperature && a.top_k == b.top_k &&
         a.top_p == b.top_p;
}

std::vector<std::vector<std::size_t>> groupByParams(const std::vector<SamplingParams>& params) {
  std::vector<std::vector<std::size_t>> groups;
  std::vector<std::size_t> leader;  // primera fila de cada grupo
  for (std::size_t r = 0; r < params.size(); ++r) {
    std::size_t g = 0;
    while (g < groups.size() && !sameParams(params[leader[g]], params[r])) ++g;
    if (g == groups.size()) {
      groups.emplace_back();
      leader.push_back(r);
    }
    groups[g].push_back(r);
  }
  return groups;
}

void checkBatch(std::size_t rows, const std::vector<SamplingParams>& params,
                const std::vector<float>& u) {
  if (params.size() != rows || u.size() != rows) {
    throw std::invalid_argument("params y u necesitan un elemento por fila");
  }
}

std::vector<std::int32_t> CpuBatchSampler::sample(const float* logits, std::size_t rows,
                                                  std::size_t vocab,
                                                  const std::vector<SamplingParams>& params,
                                                  const std::vector<float>& u) {
  checkBatch(rows, params, u);
  std::vector<std::int32_t> tokens(rows);
  for (std::size_t r = 0; r < rows; ++r) {
    tokens[r] = sampling::sample(logits + r * vocab, vocab, params[r], u[r]);
  }
  return tokens;
}

}  // namespace tinyllm::sampling
