// Tests del sampling en la GPU (issue #28): el mismo token que sampling::sample.
//
// Exacto donde no hay aritmética que redondee distinto (greedy, top-k = 1, u = 0). Con sorteo,
// la GPU suma en árbol y usa expf, así que un token distinto solo se acepta si se explica por un
// borde: u a menos de kEdge de la acumulada entre el token de la CPU y su vecino, o la masa
// acumulada a menos de kEdge de top_p en el corte. Además, a lo sumo el 1 % de las filas.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "gpu/sampling_gpu.h"
#include "sampling/rng.h"
#include "sampling/sampler.h"

namespace tinyllm::gpu {
namespace {

using sampling::SamplingParams;

constexpr float kEdge = 1e-5f;

std::vector<float> randomLogits(std::size_t rows, std::size_t n, unsigned seed, float scale = 3.0f,
                                bool quantized = false) {
  std::mt19937 gen(seed);
  std::normal_distribution<float> dist(0.0f, scale);
  std::vector<float> x(rows * n);
  for (float& v : x) v = quantized ? std::round(dist(gen)) : dist(gen);  // redondeo: muchos empates
  return x;
}

std::vector<float> uniforms(std::size_t rows, std::uint64_t seed) {
  std::vector<float> u(rows);
  for (std::size_t r = 0; r < rows; ++r) u[r] = sampling::uniform01(seed, r, 0);
  return u;
}

std::vector<std::int32_t> cpuTokens(const std::vector<float>& logits, std::size_t rows,
                                    std::size_t n, const SamplingParams& p,
                                    const std::vector<float>& u) {
  std::vector<std::int32_t> t(rows);
  for (std::size_t r = 0; r < rows; ++r) t[r] = sampling::sample(&logits[r * n], n, p, u[r]);
  return t;
}

// ¿El token de la GPU difiere del de la CPU solo por un borde (ver arriba)?
bool explainedByEdge(const float* logits, std::size_t n, const SamplingParams& p, float u,
                     std::int32_t cpu, std::int32_t gpu) {
  // Corte de top-p: la masa de los anteriores al último conservado, y al primero descartado.
  if (p.top_p < 1.0f) {
    SamplingParams all = p;
    all.top_p = 1.0f;
    const auto full = sampling::filteredDistribution(logits, n, all);
    const auto kept = sampling::filteredDistribution(logits, n, p);
    float before = 0.0f;
    for (std::size_t i = 0; i < full.ids.size(); ++i) {
      if ((i + 1 == kept.ids.size() || i == kept.ids.size()) && std::fabs(before - p.top_p) < kEdge)
        return true;
      before += full.probs[i];
    }
  }
  // Borde de la CDF entre el token de la CPU y su vecino en el orden.
  const auto d = sampling::filteredDistribution(logits, n, p);
  const auto pos = [&](std::int32_t id) {
    return static_cast<long>(std::find(d.ids.begin(), d.ids.end(), id) - d.ids.begin());
  };
  const long i = pos(cpu), j = pos(gpu);
  if (j >= static_cast<long>(d.ids.size()) || std::abs(i - j) != 1) return false;
  float cdf = 0.0f;
  for (long k = 0; k <= std::min(i, j); ++k) cdf += d.probs[static_cast<std::size_t>(k)];
  return std::fabs(u - cdf) < kEdge;
}

TEST(GpuSampling, GreedyEsElArgmaxConEmpates) {
  GpuSampler sampler;
  SamplingParams greedy;
  greedy.greedy = true;
  for (const std::size_t n : {1u, 5u, 256u, 257u, 1000u, 1024u, 2048u}) {
    const std::size_t rows = 7;
    const auto logits = randomLogits(rows, n, static_cast<unsigned>(n), 2.0f, true);
    const auto u = uniforms(rows, 1);
    const auto got = sampler.sample(logits.data(), rows, n, greedy, u.data());
    for (std::size_t r = 0; r < rows; ++r) {
      ASSERT_EQ(got[r], sampling::argmax(&logits[r * n], n)) << "n=" << n << " fila " << r;
    }
  }
}

TEST(GpuSampling, TopK1YUCeroSonExactos) {
  GpuSampler sampler;
  const std::size_t rows = 16, n = 1024;
  const auto logits = randomLogits(rows, n, 3, 2.0f, true);
  SamplingParams k1;
  k1.top_k = 1;
  k1.temperature = 0.7f;
  const auto u = uniforms(rows, 2);
  EXPECT_EQ(sampler.sample(logits.data(), rows, n, k1, u.data()),
            cpuTokens(logits, rows, n, k1, u));
  SamplingParams p;
  p.top_p = 0.9f;
  const std::vector<float> zeros(rows, 0.0f);  // u = 0: siempre el primero del orden
  EXPECT_EQ(sampler.sample(logits.data(), rows, n, p, zeros.data()),
            cpuTokens(logits, rows, n, p, zeros));
}

// n, temperatura, top-k, top-p
class GpuSamplingVsCpu
    : public ::testing::TestWithParam<std::tuple<std::size_t, float, int, float>> {};

TEST_P(GpuSamplingVsCpu, MismoTokenSalvoBordes) {
  const auto [n, temperature, top_k, top_p] = GetParam();
  SamplingParams p;
  p.temperature = temperature;
  p.top_k = top_k;
  p.top_p = top_p;
  const std::size_t rows = 64;
  const auto logits = randomLogits(rows, n, static_cast<unsigned>(n + top_k));
  const auto u = uniforms(rows, static_cast<std::uint64_t>(n));
  GpuSampler sampler;
  const auto got = sampler.sample(logits.data(), rows, n, p, u.data());
  const auto want = cpuTokens(logits, rows, n, p, u);
  std::size_t differ = 0;
  for (std::size_t r = 0; r < rows; ++r) {
    if (got[r] == want[r]) continue;
    ++differ;
    EXPECT_TRUE(explainedByEdge(&logits[r * n], n, p, u[r], want[r], got[r]))
        << "fila " << r << ": cpu " << want[r] << ", gpu " << got[r];
  }
  EXPECT_LE(differ, rows / 100 + 1);
}

INSTANTIATE_TEST_SUITE_P(Configuraciones, GpuSamplingVsCpu,
                         ::testing::Values(std::make_tuple(1024u, 1.0f, 0, 0.9f),  // S5
                                           std::make_tuple(1024u, 0.7f, 50, 0.9f),
                                           std::make_tuple(1024u, 1.5f, 0, 1.0f),
                                           std::make_tuple(300u, 1.0f, 0, 0.5f),
                                           std::make_tuple(2048u, 1.0f, 0, 0.95f),
                                           std::make_tuple(100u, 0.8f, 10, 1.0f)));

// Un logit 200 por encima del resto, con temperatura 0,5: exp(400) desborda a ∞ si no se resta
// el máximo. Restándolo, toda la masa está en ese token y el resultado es exacto.
TEST(GpuSampling, LogitsGrandesNoDesbordan) {
  const std::size_t rows = 8, n = 1024;
  auto logits = randomLogits(rows, n, 11, 1.0f);
  for (std::size_t r = 0; r < rows; ++r) logits[r * n + (r * 37) % n] = 200.0f;
  const auto u = uniforms(rows, 11);
  GpuSampler sampler;
  for (const float top_p : {1.0f, 0.9f}) {
    SamplingParams p;
    p.temperature = 0.5f;
    p.top_p = top_p;
    EXPECT_EQ(sampler.sample(logits.data(), rows, n, p, u.data()), cpuTokens(logits, rows, n, p, u))
        << "top_p " << top_p;
  }
}

TEST(GpuSampling, PorPartesIgualQueDePuntaAPunta) {
  const std::size_t rows = 9, n = 512;
  const auto logits = randomLogits(rows, n, 5);
  const auto u = uniforms(rows, 5);
  SamplingParams p;
  p.top_p = 0.9f;
  GpuSampler a, b;
  const auto whole = a.sample(logits.data(), rows, n, p, u.data());
  b.upload(logits.data(), rows, n, u.data());
  EXPECT_GE(b.runMs(p), 0.0);
  EXPECT_EQ(b.tokens(), whole);
  b.run(p);
  EXPECT_EQ(b.tokens(), whole);
}

TEST(GpuSampling, ErroresYCasosBorde) {
  GpuSampler sampler;
  const std::vector<float> logits(3000, 0.0f), u(1, 0.55f);
  SamplingParams p;
  EXPECT_THROW(sampler.sample(logits.data(), 1, 3000, p, u.data()), std::invalid_argument);
  EXPECT_THROW(sampler.sample(logits.data(), 1, 0, p, u.data()), std::invalid_argument);
  p.temperature = 0.0f;
  EXPECT_THROW(sampler.sample(logits.data(), 1, 10, p, u.data()), std::invalid_argument);
  EXPECT_TRUE(sampler.sample(logits.data(), 0, 10, SamplingParams{}, u.data()).empty());
  // Todos iguales: la distribución es uniforme (0,1 cada uno) y u = 0,55 cae en el sexto por id.
  EXPECT_EQ(sampler.sample(logits.data(), 1, 10, SamplingParams{}, u.data()),
            std::vector<std::int32_t>{5});
}

}  // namespace
}  // namespace tinyllm::gpu
