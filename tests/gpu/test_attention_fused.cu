// Atención fusionada (issue #32) contra la atención naive. Mismos tests en emulación (CI) y con
// nvcc.
//
// Se comparan las salidas con 2·10⁻⁶ de tolerancia absoluta: son promedios ponderados de filas de V
// con valores en [−1, 1] y pesos que suman 1, así que cada salida está en [−1, 1]; el softmax
// online reescala la suma por tiles y su error es de unos pocos ε. La primera versión de este test
// usaba 1e-6 y no hizo falta cambiarla para pasar en emulación; se dejó un margen de 2× para la FMA
// de la GPU.
//
// Casos: un prefill largo (más filas que un tile y más claves que dos tiles de claves), un prefill
// que continúa una secuencia, un decode en batch con slots y posiciones distintas, con y sin
// ventana, y head_dim 16, 64 y 128 (con 128 el bc = 64 pasa a 32). La salida lleva detrás una zona
// de NaN: si el kernel escribe fuera, la zona deja de ser NaN.

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "gpu/attention_fused.cuh"
#include "gpu/attention_naive.cuh"
#include "gpu/kv_cache.cuh"
#include "gpu/runtime.h"

namespace tinyllm::gpu {
namespace {

using naive::GroupInfo;
using naive::RowInfo;

std::vector<float> randomVector(std::size_t n, unsigned seed) {
  std::mt19937 gen(seed);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> v(n);
  for (float& x : v) x = dist(gen);
  return v;
}

struct Step {
  std::vector<RowInfo> rows;
  std::vector<GroupInfo> groups;
};

// Grupos {slot, primera posición, filas} → filas y grupos como los arma GpuEngine.
Step makeStep(const std::vector<std::tuple<int, int, int>>& spec) {
  Step s;
  std::int32_t row = 0;
  for (const auto& [slot, first_pos, count] : spec) {
    s.groups.push_back({slot, row, count});
    for (int r = 0; r < count; ++r) s.rows.push_back({slot, first_pos + r, row});
    row += count;
  }
  return s;
}

// head_dim, ventana, br, bc
class FusedAttention : public ::testing::TestWithParam<std::tuple<int, int, int, int>> {};

TEST_P(FusedAttention, IgualALaNaiveEnPrefillYDecode) {
  const auto [hd, window, br, bc] = GetParam();
  const int heads = 2, d = heads * hd, context = 140;
  const engine::ModelConfig cfg{16, d, 1, heads, context, 4, window};
  // Paso 1: prefill de 100 filas en el slot 0 y de 3 filas en el slot 2.
  // Paso 2: prefill que continúa el slot 2 desde la posición 3 (37 filas).
  // Paso 3: decode en batch de los slots 0, 1 (posición 0) y 2.
  const std::vector<Step> steps = {makeStep({{0, 0, 100}, {2, 0, 3}}), makeStep({{2, 3, 37}}),
                                   makeStep({{0, 100, 1}, {1, 0, 1}, {2, 40, 1}})};
  DeviceKvCache cache_naive(cfg, 3), cache_fused(cfg, 3);
  unsigned seed = 10;
  for (const Step& step : steps) {
    const std::size_t n = step.rows.size(), guard = 64;
    const auto qkv = randomVector(n * 3 * d, seed++);
    auto d_qkv = copyToDevice(qkv);
    auto d_rows = copyToDevice(step.rows);
    auto d_tiles = copyToDevice(fused::makeTiles(step.groups, br));
    DeviceBuffer<float> scores(n * heads * context), want(n * d);
    naive::attention(d_qkv.data(), d_rows.data(), n, cfg, cache_naive.keys(0),
                     cache_naive.values(0), scores.data(), want.data());
    std::vector<float> out_host(n * d + guard, std::numeric_limits<float>::quiet_NaN());
    auto got = copyToDevice(out_host);
    fused::attention(d_qkv.data(), d_rows.data(), d_tiles.data(), d_tiles.size(), n, cfg,
                     cache_fused.keys(0), cache_fused.values(0), got.data(), br, bc);
    const auto g = got.download(), w = want.download();
    for (std::size_t i = 0; i < n * d; ++i) {
      ASSERT_NEAR(g[i], w[i], 2e-6)
          << "fila " << i / d << " componente " << i % d << " (n=" << n << ")";
    }
    for (std::size_t i = n * d; i < g.size(); ++i) {
      ASSERT_TRUE(std::isnan(g[i])) << "escribió fuera de la salida en " << i;
    }
  }
}

INSTANTIATE_TEST_SUITE_P(
    Formas, FusedAttention,
    ::testing::Values(std::make_tuple(16, 0, 8, 32), std::make_tuple(16, 7, 16, 64),
                      std::make_tuple(64, 0, 16, 64), std::make_tuple(64, 40, 8, 32),
                      std::make_tuple(64, 70, 16, 32), std::make_tuple(128, 0, 8, 64),
                      std::make_tuple(128, 33, 16, 32)));

TEST(FusedAttentionTiles, NoCruzanGrupos) {
  const std::vector<GroupInfo> groups = {{0, 0, 20}, {1, 20, 1}, {2, 21, 8}};
  const auto tiles = fused::makeTiles(groups, 8);
  const std::vector<std::pair<int, int>> want = {{0, 8}, {8, 8}, {16, 4}, {20, 1}, {21, 8}};
  ASSERT_EQ(tiles.size(), want.size());
  for (std::size_t i = 0; i < tiles.size(); ++i) {
    EXPECT_EQ(tiles[i].first_row, want[i].first) << i;
    EXPECT_EQ(tiles[i].rows, want[i].second) << i;
  }
}

TEST(FusedAttentionErrores, ParametrosNoSoportadosLanzan) {
  const engine::ModelConfig cfg{16, 32, 1, 2, 8, 4, 0};
  DeviceKvCache cache(cfg, 1);
  DeviceBuffer<float> qkv(3 * 32), out(32);
  auto rows = copyToDevice(std::vector<RowInfo>{{0, 0, 0}});
  auto tiles = copyToDevice(fused::makeTiles({{0, 0, 1}}, 8));
  for (const auto& [br, bc] : {std::pair{4, 32}, std::pair{8, 16}}) {
    EXPECT_THROW(fused::attention(qkv.data(), rows.data(), tiles.data(), 1, 1, cfg, cache.keys(0),
                                  cache.values(0), out.data(), br, bc),
                 std::invalid_argument);
  }
}

}  // namespace
}  // namespace tinyllm::gpu
