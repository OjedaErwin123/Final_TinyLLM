// Golden tests: el motor contra reference.json de export.py (ADR-0006): cpu-seq (issue #18),
// cpu-mt con 2 hilos (issue #34), gpu-naive (issue #27) y gpu con la GEMM con tiles (issue #30).
//
// Necesitan los exports de Drive: TINYLLM_MODELS_DIR = la carpeta export/ (sin ella, se saltan).
// La configuración 1024×12 tarda minutos en CPU secuencial; corre solo con TINYLLM_GOLDEN_SCALE=1.
//
// Para cada prompt de la referencia:
//   - last_logits: |x − r| ≤ 1e-3 + 1e-3·|r| en todos, y se imprimen el error absoluto máximo y el
//     relativo máximo, max |x − r| / max(|r|, 1e-6).
//   - greedy: los tokens deben coincidir. Si difieren, se imprime la distancia entre los dos
//   mejores
//     logits del motor en ese paso, para ver si es un casi-empate (ADR-0006).

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "engine/cpu_mt_engine.h"
#include "engine/cpu_seq_engine.h"
#include "gpu/gpu_engine.h"
#include "json_mini.h"

namespace tinyllm::engine {
namespace {

using tinyllm::testing::Json;

constexpr double kAtol = 1e-3, kRtol = 1e-3;

std::int32_t argmax(const float* logits, std::size_t n) {  // empate: el menor ID
  return static_cast<std::int32_t>(std::max_element(logits, logits + n) - logits);
}

float topTwoGap(const float* logits, std::size_t n) {
  std::vector<float> v(logits, logits + n);
  std::partial_sort(v.begin(), v.begin() + 2, v.end(), std::greater<>());
  return v[0] - v[1];
}

// kGpuTiles: gpu con la GEMM con tiles (#30) también en el decode de una fila, para que todos los
// lineales pasen por ella; tile auto, así los prompts largos usan 32 y el resto 16.
// kGpuOpt: todas las optimizaciones del M7 hasta ahora (EXP-007): tiles, GEMV hasta 16 filas y
// reducciones por warp.
// kGpuFused: lo de kGpuOpt más la atención fusionada (EXP-008).
enum class Backend { kCpu, kGpu, kGpuTiles, kGpuOpt, kGpuFused };

const char* backendName(Backend b) {
  switch (b) {
    case Backend::kCpu:
      return "cpu";
    case Backend::kGpu:
      return "gpu";
    case Backend::kGpuTiles:
      return "gpu-tiles";
    case Backend::kGpuOpt:
      return "gpu-opt";
    case Backend::kGpuFused:
      return "gpu-fused";
  }
  return "?";
}

std::unique_ptr<Engine> makeEngine(Backend backend, const Weights& w, std::size_t threads) {
  if (backend == Backend::kGpu) return std::make_unique<gpu::GpuEngine>(w, 1);
  if (backend == Backend::kGpuTiles) {
    return std::make_unique<gpu::GpuEngine>(
        w, 1, gpu::GpuOptions::parse("gemm_tiles,tile=auto,min_rows=1"));
  }
  if (backend == Backend::kGpuOpt) {
    return std::make_unique<gpu::GpuEngine>(
        w, 1,
        gpu::GpuOptions::parse(
            "gemm_tiles,tile=auto,min_rows=1,gemv,gemv_rows=16,warp_reductions"));
  }
  if (backend == Backend::kGpuFused) {
    return std::make_unique<gpu::GpuEngine>(
        w, 1,
        gpu::GpuOptions::parse("gemm_tiles,tile=auto,min_rows=1,gemv,gemv_rows=4,warp_reductions,"
                               "fused_attention"));
  }
  return std::make_unique<CpuEngine>(w, 1, threads);
}

void checkModel(const std::string& name, std::size_t threads = 1, Backend backend = Backend::kCpu) {
  const char* dir = std::getenv("TINYLLM_MODELS_DIR");
  if (dir == nullptr) GTEST_SKIP() << "TINYLLM_MODELS_DIR no está definida";
  const std::string base = std::string(dir) + "/" + name;
  const Json ref = Json::load(base + "/reference.json");
  const std::unique_ptr<Engine> owner =
      makeEngine(backend, Weights::load(base + "/weights.bin"), threads);
  Engine& engine = *owner;

  const ModelConfig& cfg = engine.config();
  const Json& rc = ref["config"];
  ASSERT_EQ(cfg, (ModelConfig{static_cast<std::int32_t>(rc["vocab_size"].number()),
                              static_cast<std::int32_t>(rc["d_model"].number()),
                              static_cast<std::int32_t>(rc["n_layers"].number()),
                              static_cast<std::int32_t>(rc["n_heads"].number()),
                              static_cast<std::int32_t>(rc["context"].number()),
                              static_cast<std::int32_t>(rc["conv_width"].number()),
                              static_cast<std::int32_t>(rc["window"].number())}));
  const std::size_t vocab = static_cast<std::size_t>(cfg.vocab_size);

  const Json& entries = ref["entries"];
  for (std::size_t e = 0; e < entries.size(); ++e) {
    const auto prompt = entries[e]["prompt"].numbers<std::int32_t>();
    const auto want = entries[e]["last_logits"].numbers<double>();
    const auto greedy = entries[e]["greedy"].numbers<std::int32_t>();
    ASSERT_EQ(want.size(), vocab);

    std::vector<float> logits = engine.prefill(0, prompt);
    double max_abs = 0, max_rel = 0;
    std::size_t outside = 0;
    for (std::size_t i = 0; i < vocab; ++i) {
      const double err = std::abs(static_cast<double>(logits[i]) - want[i]);
      max_abs = std::max(max_abs, err);
      max_rel = std::max(max_rel, err / std::max(std::abs(want[i]), 1e-6));
      if (err > kAtol + kRtol * std::abs(want[i])) ++outside;
    }

    std::size_t matched = 0;
    float gap_at_mismatch = -1;
    for (std::size_t t = 0; t < greedy.size(); ++t) {
      const std::int32_t token = argmax(logits.data(), vocab);
      if (token != greedy[t]) {
        gap_at_mismatch = topTwoGap(logits.data(), vocab);
        break;
      }
      ++matched;
      if (t + 1 < greedy.size()) logits = engine.decode({0}, {token});
    }

    std::printf(
        "[golden] %-20s %s hilos=%zu n=%5zu  max_abs=%.3e  max_rel=%.3e  fuera=%zu  "
        "greedy=%zu/%zu\n",
        name.c_str(), backendName(backend), threads, prompt.size(), max_abs, max_rel, outside,
        matched, greedy.size());
    EXPECT_EQ(outside, 0u) << name << ", prompt de " << prompt.size() << " tokens";
    EXPECT_EQ(matched, greedy.size())
        << name << ", prompt de " << prompt.size() << ": el token " << matched
        << " difiere; distancia entre los dos mejores logits del motor = " << gap_at_mismatch;
  }
}

TEST(Golden, ModeloEntrenado) {
  checkModel("trained");
}

TEST(Golden, VentanaDeslizante) {
  checkModel("test_256x2_w100");
}

TEST(Golden, ModeloEntrenadoCpuMt) {
  checkModel("trained", 2);
}

TEST(Golden, VentanaDeslizanteCpuMt) {
  checkModel("test_256x2_w100", 2);
}

TEST(Golden, ModeloEntrenadoGpu) {
  checkModel("trained", 1, Backend::kGpu);
}

TEST(Golden, VentanaDeslizanteGpu) {
  checkModel("test_256x2_w100", 1, Backend::kGpu);
}

TEST(Golden, Escala1024x12Gpu) {
  checkModel("scale_1024x12", 1, Backend::kGpu);
}

TEST(Golden, ModeloEntrenadoGpuTiles) {
  checkModel("trained", 1, Backend::kGpuTiles);
}

TEST(Golden, VentanaDeslizanteGpuTiles) {
  checkModel("test_256x2_w100", 1, Backend::kGpuTiles);
}

TEST(Golden, Escala1024x12GpuTiles) {
  checkModel("scale_1024x12", 1, Backend::kGpuTiles);
}

TEST(Golden, ModeloEntrenadoGpuOpt) {
  checkModel("trained", 1, Backend::kGpuOpt);
}

TEST(Golden, VentanaDeslizanteGpuOpt) {
  checkModel("test_256x2_w100", 1, Backend::kGpuOpt);
}

TEST(Golden, Escala1024x12GpuOpt) {
  checkModel("scale_1024x12", 1, Backend::kGpuOpt);
}

TEST(Golden, ModeloEntrenadoGpuFused) {
  checkModel("trained", 1, Backend::kGpuFused);
}

TEST(Golden, VentanaDeslizanteGpuFused) {
  checkModel("test_256x2_w100", 1, Backend::kGpuFused);
}

TEST(Golden, Escala1024x12GpuFused) {
  checkModel("scale_1024x12", 1, Backend::kGpuFused);
}

TEST(Golden, Escala1024x12) {
  if (std::getenv("TINYLLM_GOLDEN_SCALE") == nullptr) {
    GTEST_SKIP() << "tarda minutos en CPU secuencial: TINYLLM_GOLDEN_SCALE=1 para correrlo";
  }
  checkModel("scale_1024x12");
}

// --- El lector de JSON ----------------------------------------------------------------------

TEST(JsonMini, LeeLaEstructuraDeReferenceJson) {
  const Json j = Json::parse(
      R"({"config": {"window": 0}, "entries": [{"prompt": [1, 2], "last_logits": [-0.5, 1e-05,)"
      R"( 3.25E2], "greedy": [], "ok": true, "x": null, "s": "a\"bñ"}]})");
  EXPECT_EQ(j["config"]["window"].number(), 0);
  const Json& e = j["entries"][0];
  EXPECT_EQ(e["prompt"].numbers<int>(), (std::vector<int>{1, 2}));
  EXPECT_EQ(e["last_logits"].numbers<double>(), (std::vector<double>{-0.5, 1e-5, 325.0}));
  EXPECT_EQ(e["greedy"].size(), 0u);
  EXPECT_TRUE(e["ok"].boolean());
  EXPECT_EQ(e["x"].type(), Json::Type::Null);
  EXPECT_EQ(e["s"].str(), "a\"b\xC3\xB1");
}

TEST(JsonMini, RechazaJsonInvalido) {
  for (const char* bad : {"", "[1, 2", "{\"a\" 1}", "[1,]", "{} x", "[1e]", "\"sin cerrar"}) {
    EXPECT_THROW(Json::parse(bad), std::runtime_error) << bad;
  }
  EXPECT_THROW(Json::parse("{}")["falta"], std::out_of_range);
}

}  // namespace
}  // namespace tinyllm::engine
