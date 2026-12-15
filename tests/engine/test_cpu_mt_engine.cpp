// cpu-mt contra cpu-seq (issue #34): con cualquier cantidad de hilos, los resultados tienen que ser
// idénticos bit a bit, porque cada salida se calcula con las mismas operaciones en el mismo orden.

#include <gtest/gtest.h>

#include <cstdint>
#include <random>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "engine/cpu_mt_engine.h"
#include "engine/cpu_seq_engine.h"

namespace tinyllm::engine {
namespace {

// 6 cabezas: con 4 hilos, el reparto de cabezas no es parejo (2, 1, 2, 1).
ModelConfig config(std::int32_t window) {
  return {64, 24, 2, 6, 32, 4, window};
}

Weights randomWeights(const ModelConfig& cfg, unsigned seed) {
  std::mt19937 gen(seed);
  std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
  std::vector<float> data(computeLayout(cfg).total);
  for (float& v : data) v = dist(gen);
  return Weights::fromBuffer(cfg, std::move(data));
}

std::vector<std::int32_t> tokens(std::size_t n, unsigned seed) {
  std::mt19937 gen(seed);
  std::uniform_int_distribution<std::int32_t> dist(0, 63);
  std::vector<std::int32_t> t(n);
  for (auto& x : t) x = dist(gen);
  return t;
}

class CpuMtVsSeq : public ::testing::TestWithParam<std::tuple<std::size_t, int>> {};

TEST_P(CpuMtVsSeq, IdenticoBitABit) {
  const auto [threads, window] = GetParam();
  const Weights w = randomWeights(config(window), 1);
  CpuSeqEngine seq(w, 2);
  CpuMtEngine mt(w, 2, threads);
  EXPECT_EQ(mt.threads(), threads);

  const auto prompt = tokens(17, 2);
  EXPECT_EQ(mt.forward(prompt), seq.forward(prompt));
  EXPECT_EQ(mt.prefill(0, prompt), seq.prefill(0, prompt));
  const auto other = tokens(5, 3);
  EXPECT_EQ(mt.prefill(1, other), seq.prefill(1, other));
  for (std::int32_t step = 0; step < 8; ++step) {  // decode en batch de 2
    EXPECT_EQ(mt.decode({0, 1}, {step, 63 - step}), seq.decode({0, 1}, {step, 63 - step}));
  }
}

INSTANTIATE_TEST_SUITE_P(HilosYVentanas, CpuMtVsSeq,
                         ::testing::Combine(::testing::Values(1u, 2u, 3u, 4u, 8u),
                                            ::testing::Values(0, 5)));

TEST(CpuMtEngine, ValidaLosHilos) {
  const Weights w = randomWeights(config(0), 4);
  EXPECT_THROW(CpuMtEngine(w, 1, 0), std::invalid_argument);
  EXPECT_EQ(CpuSeqEngine(w, 1).threads(), 1u);
}

}  // namespace
}  // namespace tinyllm::engine
