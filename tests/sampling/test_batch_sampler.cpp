// Tests de sampling::BatchSampler en la CPU (EXP-009): grupos por parámetros y el mismo token que
// sampling::sample fila por fila.

#include <gtest/gtest.h>

#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

#include "sampling/batch_sampler.h"
#include "sampling/rng.h"

namespace tinyllm::sampling {
namespace {

SamplingParams topP(float p) {
  SamplingParams s;
  s.top_p = p;
  return s;
}

TEST(GroupByParams, AgrupaIgualesEnOrdenDeAparicion) {
  SamplingParams greedy;
  greedy.greedy = true;
  SamplingParams hot = topP(0.9f);
  hot.temperature = 1.5f;
  const std::vector<SamplingParams> p = {topP(0.9f), greedy, topP(0.9f), hot, greedy, topP(0.9f)};
  const auto g = groupByParams(p);
  ASSERT_EQ(g.size(), 3u);
  EXPECT_EQ(g[0], (std::vector<std::size_t>{0, 2, 5}));
  EXPECT_EQ(g[1], (std::vector<std::size_t>{1, 4}));
  EXPECT_EQ(g[2], (std::vector<std::size_t>{3}));
  EXPECT_TRUE(groupByParams({}).empty());
}

TEST(GroupByParams, CadaCampoDistingue) {
  SamplingParams base = topP(0.9f), k = base, t = base, g = base, p = base;
  k.top_k = 5;
  t.temperature = 0.7f;
  g.greedy = true;
  p.top_p = 0.8f;
  EXPECT_EQ(groupByParams({base, k, t, g, p}).size(), 5u);
  EXPECT_TRUE(sameParams(base, topP(0.9f)));
}

TEST(CpuBatchSampler, MismoTokenQueSampleFilaPorFila) {
  constexpr std::size_t kRows = 12, kVocab = 64;
  std::mt19937 gen(3);
  std::normal_distribution<float> dist(0.0f, 2.0f);
  std::vector<float> logits(kRows * kVocab);
  for (float& v : logits) v = dist(gen);
  std::vector<SamplingParams> params(kRows, topP(0.9f));
  params[3].greedy = true;
  params[7].top_k = 4;
  std::vector<float> u(kRows);
  for (std::size_t r = 0; r < kRows; ++r) u[r] = uniform01(9, r, 0);

  CpuBatchSampler s;
  const auto got = s.sample(logits.data(), kRows, kVocab, params, u);
  ASSERT_EQ(got.size(), kRows);
  for (std::size_t r = 0; r < kRows; ++r) {
    EXPECT_EQ(got[r], sample(&logits[r * kVocab], kVocab, params[r], u[r])) << "fila " << r;
  }
  EXPECT_EQ(s.name(), "cpu");
}

TEST(CpuBatchSampler, RechazaTamanosDistintos) {
  CpuBatchSampler s;
  const std::vector<float> logits(2 * 4, 0.0f);
  EXPECT_THROW(s.sample(logits.data(), 2, 4, {topP(0.9f)}, {0.1f, 0.2f}), std::invalid_argument);
  EXPECT_THROW(s.sample(logits.data(), 2, 4, {topP(0.9f), topP(0.9f)}, {0.1f}),
               std::invalid_argument);
}

}  // namespace
}  // namespace tinyllm::sampling
