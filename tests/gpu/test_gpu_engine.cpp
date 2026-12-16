// El motor gpu-naive contra cpu-seq con un modelo chico de pesos aleatorios (issue #27). En el CI
// corre en emulación; en Colab, en la GPU. La comparación con PyTorch está en test_golden.
//
// Tolerancia de los logits: 1e-4 absoluta. Los kernels hacen las mismas cuentas que la CPU, pero
// la GPU fusiona multiplicaciones y sumas (FMA) y la atención normaliza en otro orden; esas
// diferencias de pocos ε se propagan por las capas. Los logits de este modelo son de orden 1.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "engine/cpu_seq_engine.h"
#include "gpu/gpu_engine.h"

namespace tinyllm::gpu {
namespace {

using engine::CpuSeqEngine;
using engine::ModelConfig;
using engine::Weights;

ModelConfig config(std::int32_t window) {
  return {50, 16, 2, 4, 24, 4, window};
}

Weights randomWeights(const ModelConfig& cfg, unsigned seed) {
  std::mt19937 gen(seed);
  std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
  std::vector<float> data(engine::computeLayout(cfg).total);
  for (float& v : data) v = dist(gen);
  return Weights::fromBuffer(cfg, std::move(data));
}

std::vector<std::int32_t> tokens(std::size_t n, unsigned seed) {
  std::mt19937 gen(seed);
  std::uniform_int_distribution<std::int32_t> dist(0, 49);
  std::vector<std::int32_t> t(n);
  for (auto& x : t) x = dist(gen);
  return t;
}

void expectClose(const std::vector<float>& got, const std::vector<float>& want, const char* what) {
  ASSERT_EQ(got.size(), want.size()) << what;
  for (std::size_t i = 0; i < got.size(); ++i)
    ASSERT_NEAR(got[i], want[i], 1e-4) << what << " " << i;
}

// Parámetros: ventana y opciones de GPU. Con gemm_tiles cada lineal da lo mismo que el naive
// (test_gemm_tiled), así que la tolerancia contra la CPU es la misma.
class GpuEngineVsCpu : public ::testing::TestWithParam<std::tuple<int, const char*>> {};

TEST_P(GpuEngineVsCpu, ForwardPrefillYDecodeEnBatch) {
  const auto [window, opts] = GetParam();
  const ModelConfig cfg = config(window);
  const Weights w = randomWeights(cfg, 1);
  CpuSeqEngine cpu(w, 3);
  GpuEngine gpu(w, 3, GpuOptions::parse(opts));

  const auto a = tokens(9, 2), b = tokens(2, 3);  // b es más corto que la historia de la conv
  expectClose(gpu.forward(a), cpu.forward(a), "forward");
  expectClose(gpu.prefill(2, a), cpu.prefill(2, a), "prefill a");
  expectClose(gpu.prefill(0, b), cpu.prefill(0, b), "prefill b");
  for (std::int32_t step = 0; step < 10; ++step) {
    const std::vector<std::size_t> slots = {0, 2};
    const std::vector<std::int32_t> next = {step, 49 - step};
    expectClose(gpu.decode(slots, next), cpu.decode(slots, next), "decode en batch");
  }
  // Un decode de una sola fila: con min_rows=1 también pasa por la GEMM con tiles.
  expectClose(gpu.decode({0}, {7}), cpu.decode({0}, {7}), "decode de una fila");
  EXPECT_EQ(gpu.position(2), 19u);
  EXPECT_EQ(gpu.position(0), 13u);
}

INSTANTIATE_TEST_SUITE_P(
    VentanasYOpciones, GpuEngineVsCpu,
    ::testing::Values(std::make_tuple(0, "none"), std::make_tuple(5, "none"),
                      std::make_tuple(0, "gemm_tiles,tile=8,min_rows=1"),
                      std::make_tuple(5, "gemm_tiles,tile=16"),
                      std::make_tuple(0, "gemm_tiles,tile=32,min_rows=1"),
                      std::make_tuple(5, "gemm_tiles,tile=auto,min_rows=1"),
                      std::make_tuple(0, "gemv,gemv_rows=4,warp_reductions"),
                      std::make_tuple(5,
                                      "gemm_tiles,tile=auto,min_rows=1,gemv,gemv_rows=16,"
                                      "warp_reductions"),
                      std::make_tuple(0, "fused_attention"), std::make_tuple(5, "opt"),
                      std::make_tuple(5, "fused_attention,attn_br=16,attn_bc=64"),
                      // v1: la fusionada también en el decode.
                      std::make_tuple(5, "fused_attention,attn_min_rows=1"),
                      // El prefill de 9 filas va por la fusionada y el de 2, por la naive.
                      std::make_tuple(0, "warp_reductions,fused_attention,attn_min_rows=4")));

TEST(GpuEngine, OpcionesInvalidasLanzan) {
  const Weights w = randomWeights(config(0), 1);
  GpuOptions o;
  o.gemm_tiles = true;
  o.gemm_tile = 12;
  EXPECT_THROW(GpuEngine(w, 1, o), std::invalid_argument);
  o.gemm_tile = 16;
  o.gemm_min_rows = 0;
  EXPECT_THROW(GpuEngine(w, 1, o), std::invalid_argument);
  EXPECT_EQ(GpuEngine(w, 1).options().describe(), "-");
  GpuOptions g;
  g.gemv = true;
  g.gemv_max_rows = 17;
  EXPECT_THROW(GpuEngine(w, 1, g), std::invalid_argument);
}

// Generación greedy de 15 tokens: los mismos que la CPU (los empates cercanos son improbables con
// estos pesos; si apareciera uno, el test diría en qué paso).
TEST(GpuEngine, GreedyIgualALaCpu) {
  const ModelConfig cfg = config(0);
  const Weights w = randomWeights(cfg, 4);
  CpuSeqEngine cpu(w, 1);
  GpuEngine gpu(w, 1);
  auto lc = cpu.prefill(0, tokens(4, 5));
  auto lg = gpu.prefill(0, tokens(4, 5));
  for (int t = 0; t < 15; ++t) {
    const auto tc = static_cast<std::int32_t>(std::max_element(lc.begin(), lc.end()) - lc.begin());
    const auto tg = static_cast<std::int32_t>(std::max_element(lg.begin(), lg.end()) - lg.begin());
    ASSERT_EQ(tg, tc) << "paso " << t;
    lc = cpu.decode({0}, {tc});
    lg = gpu.decode({0}, {tg});
  }
}

TEST(GpuEngine, ValidaComoLaCpu) {
  const ModelConfig cfg = config(0);
  GpuEngine gpu(randomWeights(cfg, 6), 2);
  EXPECT_THROW(gpu.prefill(0, {}), std::invalid_argument);
  EXPECT_THROW(gpu.prefill(0, {50}), std::invalid_argument);
  EXPECT_THROW(gpu.prefill(2, {1}), std::invalid_argument);
  EXPECT_THROW(gpu.decode({0}, {1}), std::logic_error);
  gpu.prefill(0, tokens(23, 7));
  gpu.decode({0}, {1});
  EXPECT_THROW(gpu.decode({0}, {1}), std::out_of_range);  // contexto lleno
  EXPECT_THROW(GpuEngine(randomWeights(cfg, 8), 0), std::invalid_argument);
}

TEST(GpuEngine, RewindRepiteElPaso) {
  ModelConfig cfg = config(0);
  cfg.conv_width = 1;  // sin historia: después del rewind los logits son los mismos
  GpuEngine gpu(randomWeights(cfg, 10), 1);
  gpu.prefill(0, tokens(10, 11));
  const auto first = gpu.decode({0}, {7});
  gpu.rewind(0, 10);
  EXPECT_EQ(gpu.position(0), 10u);
  EXPECT_EQ(gpu.decode({0}, {7}), first);
  EXPECT_THROW(gpu.rewind(0, 12), std::invalid_argument);
}

TEST(GpuEngine, BackendSegunElBuild) {
  GpuEngine gpu(randomWeights(config(0), 9), 1);
  EXPECT_NE(std::string(gpu.backend()).find(TINYLLM_EXPECTED_BACKEND), std::string::npos);
}

}  // namespace
}  // namespace tinyllm::gpu
