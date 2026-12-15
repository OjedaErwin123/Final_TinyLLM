// Tests del bucle de generación (issue #20) con un modelo chico de pesos aleatorios.

#include <gtest/gtest.h>

#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

#include "engine/cpu_seq_engine.h"
#include "generation/generate.h"
#include "sampling/rng.h"

namespace tinyllm::generation {
namespace {

using engine::CpuSeqEngine;
using engine::ModelConfig;
using engine::Weights;

constexpr ModelConfig kCfg{40, 16, 2, 4, 20, 4, 0};  // contexto 20

Weights randomWeights(unsigned seed) {
  std::mt19937 gen(seed);
  std::uniform_real_distribution<float> dist(-0.3f, 0.3f);
  std::vector<float> data(engine::computeLayout(kCfg).total);
  for (float& v : data) v = dist(gen);
  return Weights::fromBuffer(kCfg, std::move(data));
}

std::vector<std::int32_t> prompt(std::size_t n) {
  std::vector<std::int32_t> p(n);
  for (std::size_t i = 0; i < n; ++i) p[i] = static_cast<std::int32_t>((i * 7) % 40);
  return p;
}

Request request(std::size_t prompt_len, std::size_t max_new, sampling::SamplingParams params) {
  Request r;
  r.prompt = prompt(prompt_len);
  r.max_new_tokens = max_new;
  r.params = params;
  r.seed = 99;
  r.request_id = 3;
  return r;
}

const sampling::SamplingParams kGreedy{true, 1.0f, 0, 1.0f};
const sampling::SamplingParams kTopP{false, 1.0f, 0, 0.9f};

// La generación es exactamente la cadena "sortear con u(semilla, request, paso), decode".
TEST(Generate, IgualALaCadenaManual) {
  for (const auto& params : {kGreedy, kTopP}) {
    CpuSeqEngine a(randomWeights(1), 1), b(randomWeights(1), 1);
    const Request r = request(5, 8, params);
    const Result got = generate(a, 0, r);

    std::vector<std::int32_t> want;
    std::vector<float> logits = b.prefill(0, r.prompt);
    for (std::uint64_t step = 0; step < 8; ++step) {
      want.push_back(sampling::sample(logits.data(), 40, params,
                                      sampling::uniform01(r.seed, r.request_id, step)));
      if (step + 1 < 8) logits = b.decode({0}, {want.back()});
    }
    EXPECT_EQ(got.tokens, want);
    EXPECT_EQ(got.reason, StopReason::kMaxNewTokens);
  }
}

// Con prompt L y contexto C se generan C − L + 1 tokens, como generate_greedy de model.py.
TEST(Generate, ParaCuandoSeLlenaElContexto) {
  CpuSeqEngine e(randomWeights(2), 1);
  const Result r = generate(e, 0, request(15, 50, kGreedy));
  EXPECT_EQ(r.tokens.size(), 20u - 15 + 1);
  EXPECT_EQ(r.reason, StopReason::kContextFull);
  EXPECT_EQ(e.position(0), 20u);

  const Result full = generate(e, 0, request(20, 50, kGreedy));  // el prompt ya llena el contexto
  EXPECT_EQ(full.tokens.size(), 1u);
  EXPECT_EQ(full.reason, StopReason::kContextFull);
}

TEST(Generate, ParaEnMaxNewTokensYGanaSiCoinciden) {
  CpuSeqEngine e(randomWeights(3), 1);
  EXPECT_EQ(generate(e, 0, request(3, 4, kGreedy)).tokens.size(), 4u);
  const Result tie = generate(e, 0, request(15, 6, kGreedy));  // también se llenaría el contexto
  EXPECT_EQ(tie.tokens.size(), 6u);
  EXPECT_EQ(tie.reason, StopReason::kMaxNewTokens);
  EXPECT_TRUE(generate(e, 0, request(3, 0, kGreedy)).tokens.empty());
}

TEST(Generate, DeterministaPorSemillaYRequest) {
  CpuSeqEngine e(randomWeights(4), 1);
  const sampling::SamplingParams wide{false, 1.5f, 0, 1.0f};  // distribución ancha
  Request r = request(4, 15, wide);
  const auto first = generate(e, 0, r).tokens;
  EXPECT_EQ(generate(e, 0, r).tokens, first);
  r.request_id = 4;
  EXPECT_NE(generate(e, 0, r).tokens, first);
}

TEST(Generate, ValidaLosParametros) {
  CpuSeqEngine e(randomWeights(5), 1);
  EXPECT_THROW(generate(e, 0, request(3, 5, {false, 0.0f, 0, 1.0f})), std::invalid_argument);
  EXPECT_THROW(generate(e, 0, request(0, 5, kGreedy)), std::invalid_argument);  // prompt vacío
  EXPECT_STREQ(toString(StopReason::kContextFull), "contexto lleno");
}

}  // namespace
}  // namespace tinyllm::generation
