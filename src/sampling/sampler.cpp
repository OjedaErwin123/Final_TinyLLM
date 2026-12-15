#include "sampling/sampler.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace tinyllm::sampling {

void validate(const SamplingParams& params) {
  if (params.greedy) return;
  if (!(params.temperature > 0.0f)) throw std::invalid_argument("la temperatura debe ser > 0");
  if (params.top_k < 0) throw std::invalid_argument("top_k debe ser ≥ 0");
  if (!(params.top_p > 0.0f)) throw std::invalid_argument("top_p debe ser > 0");
}

std::int32_t argmax(const float* logits, std::size_t n) {
  // max_element devuelve el primer máximo: ante empate, el menor ID.
  return static_cast<std::int32_t>(std::max_element(logits, logits + n) - logits);
}

Distribution filteredDistribution(const float* logits, std::size_t n,
                                  const SamplingParams& params) {
  validate(params);
  // Orden de la CDF: logit mayor primero; ante empate, menor ID. La temperatura (> 0) no cambia el
  // orden, así que se ordena por los logits originales.
  std::vector<std::int32_t> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [logits](std::int32_t a, std::int32_t b) {
    return logits[a] != logits[b] ? logits[a] > logits[b] : a < b;
  });

  std::size_t keep = n;
  if (params.top_k > 0) keep = std::min(keep, static_cast<std::size_t>(params.top_k));

  // Softmax de los que quedan, con temperatura y restando el máximo (que es el primero).
  const float inv_t = 1.0f / params.temperature;
  const float max_logit = logits[order[0]] * inv_t;
  std::vector<float> p(keep);
  float sum = 0.0f;
  for (std::size_t i = 0; i < keep; ++i) {
    p[i] = std::exp(logits[order[i]] * inv_t - max_logit);
    sum += p[i];
  }
  for (float& v : p) v /= sum;

  if (params.top_p < 1.0f) {
    float before = 0.0f;  // acumulada(i) − p(i): la masa de los anteriores
    std::size_t i = 0;
    while (i < keep && before < params.top_p) before += p[i++];
    keep = i;  // el primero siempre entra: before = 0 < P
  }

  Distribution d;
  d.ids.assign(order.begin(), order.begin() + static_cast<long>(keep));
  d.probs.assign(p.begin(), p.begin() + static_cast<long>(keep));
  const float kept = std::accumulate(d.probs.begin(), d.probs.end(), 0.0f);
  for (float& v : d.probs) v /= kept;
  return d;
}

std::int32_t sampleFrom(const Distribution& dist, float u) {
  float cumulative = 0.0f;
  for (std::size_t i = 0; i < dist.ids.size(); ++i) {
    cumulative += dist.probs[i];
    if (u < cumulative) return dist.ids[i];
  }
  // Por redondeo la acumulada puede quedar apenas debajo de 1 y u caer en ese hueco.
  return dist.ids.back();
}

std::int32_t sample(const float* logits, std::size_t n, const SamplingParams& params, float u) {
  if (params.greedy) return argmax(logits, n);
  return sampleFrom(filteredDistribution(logits, n, params), u);
}

}  // namespace tinyllm::sampling
