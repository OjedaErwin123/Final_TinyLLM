// Kernels con reducciones por warp (issues #31 y #33) contra la CPU y contra el naive. Mismos
// tests en emulación (CI, donde cuda_compat.h emula __shfl_xor_sync) y con nvcc.
//
// Tolerancias:
//   - GEMV: la misma cota que el lineal naive, 2·in·ε·Σ|x_k·w_k|. El warp suma en otro orden (32
//     sumas parciales y un árbol), pero la cota de cada implementación no depende del orden.
//   - LayerNorm: el naive suma en el mismo orden que la CPU y le alcanza 1e-5; el warp suma en otro
//     orden. Para cualquier orden, el error de la media es ≤ (d − 1)·ε·max|x| (suma de d términos),
//     y en la salida se multiplica por rstd·|w|. Tolerancia por fila: 1e-5 + 2·(d − 1)·ε·max|x|·
//     rstd·max|w|. Pesa en la fila desplazada en 1000, donde el primer intento con 1e-5 falló
//     (2,7e-5 con d = 33): con un desplazamiento grande, el orden de las sumas importa.
//   - Softmax (a través de la atención): 1e-6 contra el softmax naive; las probabilidades son ≤ 1
//     y las sumas son de a lo sumo `context` términos.
// x, W e y del GEMV llevan detrás una zona de NaN, como en test_gemm_tiled: una lectura fuera de
// x contamina el resultado y una escritura fuera de y la borra.

#include <gtest/gtest.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "engine/cpu_ops.h"
#include "gpu/attention_naive.cuh"
#include "gpu/kv_cache.cuh"
#include "gpu/runtime.h"
#include "gpu/warp_ops.cuh"

namespace tinyllm::gpu {
namespace {

std::vector<float> randomVector(std::size_t n, unsigned seed, float scale = 1.0f) {
  std::mt19937 gen(seed);
  std::uniform_real_distribution<float> dist(-scale, scale);
  std::vector<float> v(n);
  for (float& x : v) x = dist(gen);
  return v;
}

DeviceBuffer<float> withGuard(std::vector<float> v, std::size_t guard) {
  v.insert(v.end(), guard, std::numeric_limits<float>::quiet_NaN());
  return copyToDevice(v);
}

// n, in, out, bias
class WarpGemv : public ::testing::TestWithParam<std::tuple<int, int, int, bool>> {};

TEST_P(WarpGemv, IgualALaCpuDentroDeLaCota) {
  const auto [ni, ii, oi, bias] = GetParam();
  const std::size_t n = ni, in = ii, out = oi, guard = 64;
  const auto x = randomVector(n * in, 1), W = randomVector(out * in, 2), b = randomVector(out, 3);
  std::vector<float> want(n * out);
  engine::cpu::linear(x.data(), W.data(), bias ? b.data() : nullptr, n, in, out, want.data());
  auto dx = withGuard(x, guard), dW = withGuard(W, guard), db = copyToDevice(b);
  auto y = withGuard(std::vector<float>(n * out, 0.0f), guard);
  warp::linear(dx.data(), dW.data(), bias ? db.data() : nullptr, n, in, out, y.data());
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
          << "n=" << n << " in=" << in << " out=" << out << " (" << i << ", " << j << ")";
    }
  }
}

// n: 1 (decode), 3 y 4 (plantilla de 4), 5 y 16 (plantilla de 16). in: menos que un warp, no
// múltiplo de 32, múltiplo. out: 1, menos que los 4 warps de un bloque, varios bloques.
INSTANTIATE_TEST_SUITE_P(Formas, WarpGemv,
                         ::testing::Combine(::testing::Values(1, 3, 4, 5, 16),
                                            ::testing::Values(5, 33, 64, 300),
                                            ::testing::Values(1, 3, 37), ::testing::Values(true)));
INSTANTIATE_TEST_SUITE_P(SinBias, WarpGemv,
                         ::testing::Values(std::make_tuple(1, 70, 9, false),
                                           std::make_tuple(16, 33, 5, false)));

TEST(WarpGemvErrores, MasDe16FilasLanza) {
  DeviceBuffer<float> x(17 * 4), W(4 * 4), y(17 * 4);
  EXPECT_THROW(warp::linear(x.data(), W.data(), nullptr, 17, 4, 4, y.data()),
               std::invalid_argument);
  warp::linear(nullptr, nullptr, nullptr, 0, 4, 4, nullptr);  // tamaño 0: no lanza nada
}

TEST(WarpLayerNorm, IgualALaCpu) {
  for (const std::size_t d : {1u, 33u, 256u, 1024u}) {
    const std::size_t n = 9;  // más filas que warps por bloque
    auto x = randomVector(n * d, 4, 4.0f);
    for (std::size_t j = 0; j < d; ++j) x[j] += 1000.0f;  // una fila con desplazamiento grande
    const auto w = randomVector(d, 5), b = randomVector(d, 6);
    std::vector<float> want(n * d);
    engine::cpu::layerNorm(x.data(), w.data(), b.data(), n, d, want.data());
    auto dx = copyToDevice(x), dw = copyToDevice(w), db = copyToDevice(b);
    DeviceBuffer<float> out(n * d);
    warp::layerNorm(dx.data(), dw.data(), db.data(), n, d, out.data());
    const auto got = out.download();
    double max_w = 0;
    for (const float v : w) max_w = std::max(max_w, static_cast<double>(std::abs(v)));
    for (std::size_t i = 0; i < n; ++i) {
      double mean = 0, var = 0, max_x = 0;
      for (std::size_t j = 0; j < d; ++j) {
        mean += x[i * d + j];
        max_x = std::max(max_x, static_cast<double>(std::abs(x[i * d + j])));
      }
      mean /= static_cast<double>(d);
      for (std::size_t j = 0; j < d; ++j) var += (x[i * d + j] - mean) * (x[i * d + j] - mean);
      const double rstd = 1.0 / std::sqrt(var / static_cast<double>(d) + 1e-5);
      const double tol =
          1e-5 + 2.0 * static_cast<double>(d - 1) * FLT_EPSILON * max_x * rstd * max_w;
      for (std::size_t j = 0; j < d; ++j) {
        ASSERT_NEAR(got[i * d + j], want[i * d + j], tol) << "d=" << d << " fila " << i << " " << j;
      }
    }
  }
}

// La atención con el softmax por warp contra la misma atención con el softmax naive: un prefill de
// 70 filas (claves visibles de 1 a 70, más que un warp) y con ventana 40.
class WarpSoftmax : public ::testing::TestWithParam<int> {};

TEST_P(WarpSoftmax, AtencionIgualConLosDosSoftmax) {
  const engine::ModelConfig cfg{16, 32, 1, 2, 80, 4, GetParam()};  // head_dim 16, contexto 80
  const std::size_t n = 70, d = 32;
  const auto qkv = randomVector(n * 3 * d, 7, 2.0f);
  std::vector<naive::RowInfo> rows(n);
  for (std::size_t r = 0; r < n; ++r) rows[r] = {0, static_cast<std::int32_t>(r), 0};
  auto dqkv = copyToDevice(qkv);
  auto drows = copyToDevice(rows);
  std::vector<float> out[2];
  for (const bool warp_softmax : {false, true}) {
    DeviceKvCache cache(cfg, 1);
    DeviceBuffer<float> scores(n * 2 * 80), o(n * d);
    naive::attention(dqkv.data(), drows.data(), n, cfg, cache.keys(0), cache.values(0),
                     scores.data(), o.data(), warp_softmax);
    out[warp_softmax] = o.download();
  }
  for (std::size_t i = 0; i < out[0].size(); ++i) ASSERT_NEAR(out[1][i], out[0][i], 1e-6) << i;
}

INSTANTIATE_TEST_SUITE_P(Ventanas, WarpSoftmax, ::testing::Values(0, 40));

}  // namespace
}  // namespace tinyllm::gpu
