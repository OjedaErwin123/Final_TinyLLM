// Tests de gpu::GpuBatchSampler (EXP-009): el sampling del servidor en la GPU.
//
// Exacto donde la GPU no redondea distinto (greedy, top-k = 1, u = 0): así se prueba que los
// grupos por parámetros y el reparto de los tokens a sus filas son correctos. Los casi-empates del
// sorteo los cubren los tests de gpu/sampling_gpu.h.

#include <gtest/gtest.h>

#include <cstdint>
#include <future>
#include <random>
#include <stdexcept>
#include <vector>

#include "engine/cpu_seq_engine.h"
#include "generation/generate.h"
#include "gpu/gpu_batch_sampler.h"
#include "sampling/rng.h"
#include "server/server.h"

namespace tinyllm::gpu {
namespace {

using sampling::SamplingParams;

std::vector<float> randomLogits(std::size_t rows, std::size_t n, unsigned seed) {
  std::mt19937 gen(seed);
  std::normal_distribution<float> dist(0.0f, 3.0f);
  std::vector<float> x(rows * n);
  for (float& v : x) v = dist(gen);
  return x;
}

std::vector<std::int32_t> cpuTokens(const std::vector<float>& logits, std::size_t rows,
                                    std::size_t n, const std::vector<SamplingParams>& p,
                                    const std::vector<float>& u) {
  sampling::CpuBatchSampler cpu;
  return cpu.sample(logits.data(), rows, n, p, u);
}

TEST(GpuBatchSampler, GruposMezcladosVuelvenACadaFila) {
  constexpr std::size_t kRows = 24, kVocab = 256;
  const auto logits = randomLogits(kRows, kVocab, 1);
  SamplingParams greedy, top1, topp;
  greedy.greedy = true;
  top1.top_k = 1;
  top1.temperature = 0.7f;
  topp.top_p = 0.9f;
  std::vector<SamplingParams> params(kRows);
  std::vector<float> u(kRows);
  for (std::size_t r = 0; r < kRows; ++r) {
    params[r] = r % 3 == 0 ? greedy : r % 3 == 1 ? top1 : topp;
    u[r] = r % 3 == 2 ? 0.0f : sampling::uniform01(5, r, 0);  // top-p con u = 0: el primero
  }
  GpuBatchSampler gpu(1);  // todo por la GPU
  EXPECT_EQ(gpu.sample(logits.data(), kRows, kVocab, params, u),
            cpuTokens(logits, kRows, kVocab, params, u));
}

TEST(GpuBatchSampler, UnSoloGrupoUsaElBatchEntero) {
  constexpr std::size_t kRows = 8, kVocab = 128;
  const auto logits = randomLogits(kRows, kVocab, 2);
  SamplingParams greedy;
  greedy.greedy = true;
  const std::vector<SamplingParams> params(kRows, greedy);
  const std::vector<float> u(kRows, 0.5f);
  GpuBatchSampler gpu;
  EXPECT_EQ(gpu.sample(logits.data(), kRows, kVocab, params, u),
            cpuTokens(logits, kRows, kVocab, params, u));
  EXPECT_EQ(gpu.name(), "gpu");
}

TEST(GpuBatchSampler, GruposChicosVanALaCpu) {
  // Con min_rows mayor que el batch todo se sortea en la CPU: igual bit a bit, también con top-p.
  constexpr std::size_t kRows = 6, kVocab = 128;
  const auto logits = randomLogits(kRows, kVocab, 3);
  SamplingParams topp;
  topp.top_p = 0.9f;
  const std::vector<SamplingParams> params(kRows, topp);
  std::vector<float> u(kRows);
  for (std::size_t r = 0; r < kRows; ++r) u[r] = sampling::uniform01(7, r, 0);
  GpuBatchSampler gpu(kRows + 1);
  EXPECT_EQ(gpu.sample(logits.data(), kRows, kVocab, params, u),
            cpuTokens(logits, kRows, kVocab, params, u));
}

TEST(GpuBatchSampler, RechazaVocabularioDemasiadoGrande) {
  const std::size_t n = GpuSampler::kMaxVocab + 1;
  const std::vector<float> logits(n, 0.0f);
  GpuBatchSampler gpu;
  EXPECT_THROW(gpu.sample(logits.data(), 1, n, {SamplingParams{}}, {0.1f}), std::invalid_argument);
}

TEST(GpuBatchSampler, ElServidorDaLoMismoQueGenerate) {
  // Con greedy el contrato del servidor es exacto también con el sampler de la GPU.
  const engine::ModelConfig cfg{40, 16, 2, 4, 20, 4, 0};
  std::mt19937 gen(11);
  std::uniform_real_distribution<float> dist(-0.3f, 0.3f);
  std::vector<float> data(engine::computeLayout(cfg).total);
  for (float& v : data) v = dist(gen);
  const auto w = engine::Weights::fromBuffer(cfg, std::move(data));
  engine::CpuSeqEngine served(w, 4), reference(w, 1);
  GpuBatchSampler gpu(1);

  server::Options o;
  o.max_new_tokens = 8;
  o.params.greedy = true;
  std::vector<std::future<server::Completion>> futures;
  {
    server::Server srv(served, nullptr, &gpu);
    for (int c = 0; c < 4; ++c) {
      futures.push_back(srv.submitTokens({1 + c, 2, 3 + c, 4}, o));
    }
    for (auto& f : futures) {
      const server::Completion done = f.get();
      generation::Request r;
      r.prompt = done.prompt_tokens;
      r.max_new_tokens = o.max_new_tokens;
      r.params = o.params;
      r.request_id = done.id;
      EXPECT_EQ(done.tokens, generation::generate(reference, 0, r).tokens) << "request " << done.id;
    }
  }
}

}  // namespace
}  // namespace tinyllm::gpu
