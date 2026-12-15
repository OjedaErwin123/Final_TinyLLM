// Tests del sampling (issue #19, ADR-0009).

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <map>
#include <set>
#include <stdexcept>
#include <vector>

#include "../engine/json_mini.h"
#include "sampling/rng.h"
#include "sampling/sampler.h"

namespace tinyllm::sampling {
namespace {

using tinyllm::testing::Json;

// --- Generador ------------------------------------------------------------------------------

TEST(Rng, EsUnaFuncionDeSusTresClaves) {
  EXPECT_EQ(uniform01(1, 2, 3), uniform01(1, 2, 3));
  std::set<float> distinct = {uniform01(1, 2, 3), uniform01(1, 3, 2), uniform01(2, 1, 3),
                              uniform01(1, 2, 4), uniform01(0, 0, 0)};
  EXPECT_EQ(distinct.size(), 5u);  // el orden de las claves importa
}

// 2⁶⁴ − 1 lleva los 24 bits altos al máximo: el resultado más grande posible sigue siendo < 1.
TEST(Rng, NuncaLlegaAUno) {
  const float largest = static_cast<float>((~0ull) >> 40) * (1.0f / 16777216.0f);
  EXPECT_LT(largest, 1.0f);
  for (std::uint64_t t = 0; t < 100000; ++t) {
    const float u = uniform01(7, 0, t);
    ASSERT_GE(u, 0.0f);
    ASSERT_LT(u, 1.0f);
  }
}

// 200 000 números en 20 casillas: cada una espera 10 000, con desvío √(10 000·0,95) ≈ 97. Se pide
// que ninguna se aleje más de 5 desvíos. Se varía el paso y el request, como en el servidor.
TEST(Rng, UniformeEnCasillas) {
  std::vector<int> bins(20, 0);
  for (std::uint64_t r = 0; r < 200; ++r) {
    for (std::uint64_t t = 0; t < 1000; ++t) ++bins[static_cast<int>(uniform01(42, r, t) * 20)];
  }
  for (int count : bins) EXPECT_NEAR(count, 10000, 5 * 97.5);
}

// --- Filtros --------------------------------------------------------------------------------

TEST(Sampler, ArgmaxEmpatePorMenorId) {
  const std::vector<float> logits = {1, 5, 3, 5};
  EXPECT_EQ(argmax(logits.data(), 4), 1);
}

// Logits iguales: el orden de la CDF (y lo que corta top-k) lo decide el menor ID.
TEST(Sampler, EmpateEnLosFiltrosPorMenorId) {
  const std::vector<float> logits = {1, 3, 3, 0, 3};
  const Distribution d = filteredDistribution(logits.data(), 5, {false, 1.0f, 2, 1.0f});
  EXPECT_EQ(d.ids, (std::vector<std::int32_t>{1, 2}));
  EXPECT_FLOAT_EQ(d.probs[0], 0.5f);
}

TEST(Sampler, ValidaLosParametros) {
  const std::vector<float> logits = {0, 1};
  EXPECT_THROW(filteredDistribution(logits.data(), 2, {false, 0.0f, 0, 1.0f}),
               std::invalid_argument);
  EXPECT_THROW(filteredDistribution(logits.data(), 2, {false, 1.0f, -1, 1.0f}),
               std::invalid_argument);
  EXPECT_THROW(filteredDistribution(logits.data(), 2, {false, 1.0f, 0, 0.0f}),
               std::invalid_argument);
  EXPECT_EQ(sample(logits.data(), 2, {true, 0.0f, 0, 0.0f}, 0.5f), 1);  // greedy ignora el resto
}

// Criterio del issue: la distribución filtrada es la de la referencia en Python, que sigue la regla
// de bench_torch.sample_top_p (tests/data/sampling_fixtures.json).
TEST(Sampler, DistribucionIgualALaReferenciaEnPython) {
  const Json fixtures = Json::load(TINYLLM_TEST_DATA_DIR "/sampling_fixtures.json");
  const Json& cases = fixtures["cases"];
  ASSERT_EQ(cases.size(), 5u);
  for (std::size_t c = 0; c < cases.size(); ++c) {
    const Json& k = cases[c];
    const auto logits = k["logits"].numbers<float>();
    const SamplingParams params{false, static_cast<float>(k["temperature"].number()),
                                static_cast<std::int32_t>(k["top_k"].number()),
                                static_cast<float>(k["top_p"].number())};
    const Distribution d = filteredDistribution(logits.data(), logits.size(), params);
    EXPECT_EQ(d.ids, k["ids"].numbers<std::int32_t>()) << k["name"].str();
    const auto want = k["probs"].numbers<double>();
    ASSERT_EQ(d.probs.size(), want.size()) << k["name"].str();
    for (std::size_t i = 0; i < want.size(); ++i) {
      EXPECT_NEAR(d.probs[i], want[i], 1e-6) << k["name"].str() << ", posición " << i;
    }
  }
}

// --- Sorteo ---------------------------------------------------------------------------------

TEST(Sampler, CdfInversaEnLosBordes) {
  const Distribution d{{7, 3, 9}, {0.5f, 0.3f, 0.2f}};
  EXPECT_EQ(sampleFrom(d, 0.0f), 7);
  EXPECT_EQ(sampleFrom(d, 0.4999f), 7);
  EXPECT_EQ(sampleFrom(d, 0.5f), 3);
  EXPECT_EQ(sampleFrom(d, 0.7999f), 3);
  EXPECT_EQ(sampleFrom(d, 0.8001f), 9);
  // Si la acumulada redondea apenas debajo de 1, un u en ese hueco toma el último token.
  const Distribution low{{1, 2}, {0.5f, 0.49999f}};
  EXPECT_EQ(sampleFrom(low, 0.999999f), 2);
}

// Criterio del issue: frecuencias empíricas dentro de un intervalo. 200 000 sorteos con el
// generador por contador; cada frecuencia a menos de 5 desvíos, √(p(1−p)/N), de su probabilidad.
TEST(Sampler, FrecuenciasEmpiricas) {
  const std::vector<float> logits = {2.0f, 1.0f, 0.5f, 0.0f, -1.0f, -3.0f};
  const SamplingParams params{false, 0.8f, 5, 0.95f};
  const Distribution d = filteredDistribution(logits.data(), logits.size(), params);
  const int draws = 200000;
  std::map<std::int32_t, int> counts;
  for (int t = 0; t < draws; ++t) {
    ++counts[sample(logits.data(), logits.size(), params,
                    uniform01(1234, 0, static_cast<std::uint64_t>(t)))];
  }
  for (std::size_t i = 0; i < d.ids.size(); ++i) {
    const double p = d.probs[i], f = counts[d.ids[i]] / static_cast<double>(draws);
    EXPECT_NEAR(f, p, 5 * std::sqrt(p * (1 - p) / draws)) << "token " << d.ids[i];
  }
  EXPECT_EQ(counts.size(), d.ids.size());  // ningún token filtrado sale sorteado
}

}  // namespace
}  // namespace tinyllm::sampling
