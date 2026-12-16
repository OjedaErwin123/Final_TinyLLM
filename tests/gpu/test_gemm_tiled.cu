// GEMM con tiles contra cpu::linear y contra naive::linear (issue #30). Mismos tests en emulación
// (CI) y con nvcc.
//
// - Contra la CPU: la misma cota que el lineal naive (test_ops_naive.cu), 2·in·ε·Σ|x_k·w_k|; la
//   GPU puede fusionar a·b + c en una FMA y la CPU no.
// - Contra el naive: idéntico bit a bit. Cada hilo suma k = 0, 1, …, in − 1 en el mismo orden que
//   el naive, en la misma máquina y con el mismo compilador; el relleno suma ceros.
//
// Bordes: x, W e y se copian con una zona extra llena de NaN detrás de los datos. Si el kernel lee
// x fuera de su fila (un k >= in sin guarda), el NaN contamina el resultado aunque se multiplique
// por el 0 de relleno de W; si escribe fuera de y, la zona extra deja de ser NaN. Leer filas de W
// que no existen (w_row >= out) solo afecta columnas que no se escriben: eso no se ve en los
// valores, lo detecta compute-sanitizer en la corrida con GPU (scripts/run_all_tests.sh).

#include <gtest/gtest.h>

#include <cfloat>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "engine/cpu_ops.h"
#include "gpu/gemm_tiled.cuh"
#include "gpu/ops_naive.cuh"
#include "gpu/runtime.h"

namespace tinyllm::gpu {
namespace {

// Copia v al dispositivo seguido de `guard` NaN.
DeviceBuffer<float> withGuard(std::vector<float> v, std::size_t guard) {
  v.insert(v.end(), guard, std::numeric_limits<float>::quiet_NaN());
  return copyToDevice(v);
}

std::vector<float> randomVector(std::size_t n, unsigned seed) {
  std::mt19937 gen(seed);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> v(n);
  for (float& x : v) x = dist(gen);
  return v;
}

// n, in, out, bias, tile
class GemmTiled : public ::testing::TestWithParam<std::tuple<int, int, int, bool, int>> {};

TEST_P(GemmTiled, IgualALaCpuDentroDeLaCota) {
  const auto [ni, ii, oi, bias, tile] = GetParam();
  const std::size_t n = ni, in = ii, out = oi;
  const auto x = randomVector(n * in, 1), W = randomVector(out * in, 2), b = randomVector(out, 3);
  std::vector<float> want(n * out);
  engine::cpu::linear(x.data(), W.data(), bias ? b.data() : nullptr, n, in, out, want.data());
  const std::size_t guard = static_cast<std::size_t>(tile) * (in + 1);
  auto dx = withGuard(x, guard), dW = withGuard(W, guard), db = copyToDevice(b);
  auto y = withGuard(std::vector<float>(n * out, 0.0f), guard);
  tiled::linear(dx.data(), dW.data(), bias ? db.data() : nullptr, n, in, out, y.data(), tile);
  const auto got = y.download();
  for (std::size_t i = n * out; i < got.size(); ++i) {
    ASSERT_TRUE(std::isnan(got[i])) << "escribió fuera de y en la posición " << i;
  }
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < out; ++j) {
      double mag = 0;
      for (std::size_t k = 0; k < in; ++k) mag += std::abs(x[i * in + k] * W[j * in + k]);
      const double tol = 2.0 * static_cast<double>(in) * FLT_EPSILON * mag + 1e-30;
      ASSERT_NEAR(got[i * out + j], want[i * out + j], tol)
          << "n=" << n << " in=" << in << " out=" << out << " tile=" << tile << " (" << i << ", "
          << j << ")";
    }
  }
}

// Formas: decode (n = 1); n, in y out justo debajo, justo encima y múltiplos del tile; in menor
// que el tile (un solo tile de k, casi todo relleno); out menor que el tile.
INSTANTIATE_TEST_SUITE_P(FormasYTiles, GemmTiled,
                         ::testing::Combine(::testing::Values(1, 7, 31, 33),
                                            ::testing::Values(5, 64, 70),
                                            ::testing::Values(3, 32, 47), ::testing::Values(true),
                                            ::testing::Values(8, 16, 32)));
INSTANTIATE_TEST_SUITE_P(SinBias, GemmTiled,
                         ::testing::Values(std::make_tuple(16, 48, 40, false, 8),
                                           std::make_tuple(9, 33, 17, false, 32)));

TEST(GemmTiled, IdenticoAlNaive) {
  for (const int tile : {8, 16, 32}) {
    const std::size_t n = 37, in = 75, out = 41;  // nada es múltiplo del tile
    const auto x = randomVector(n * in, 4), W = randomVector(out * in, 5), b = randomVector(out, 6);
    auto dx = copyToDevice(x), dW = copyToDevice(W), db = copyToDevice(b);
    DeviceBuffer<float> y_naive(n * out), y_tiled(n * out);
    naive::linear(dx.data(), dW.data(), db.data(), n, in, out, y_naive.data());
    tiled::linear(dx.data(), dW.data(), db.data(), n, in, out, y_tiled.data(), tile);
    EXPECT_EQ(y_tiled.download(), y_naive.download()) << "tile " << tile;
  }
}

TEST(GemmTiledErrores, TileNoSoportadoLanza) {
  DeviceBuffer<float> x(4), W(4), y(4);
  EXPECT_THROW(tiled::linear(x.data(), W.data(), nullptr, 2, 2, 2, y.data(), 12),
               std::invalid_argument);
}

TEST(GemmTiledErrores, TamanoCeroNoLanzaNada) {
  tiled::linear(nullptr, nullptr, nullptr, 0, 4, 4, nullptr, 16);
  SUCCEED();
}

}  // namespace
}  // namespace tinyllm::gpu
