// Kernels naive contra su gemelo en CPU (issue #25). Mismos tests en emulación (CI) y con nvcc.
//
// Tolerancias:
//   - embedding y residual: una sola suma por elemento, en el mismo orden: iguales bit a bit.
//   - lineal: la GPU puede fusionar a·b + c en una FMA (un solo redondeo) donde la CPU redondea
//     dos veces. Cada una tiene un error ≤ in·ε·Σ|x_k·w_k| respecto del valor exacto, así que la
//     diferencia entre las dos es ≤ 2·in·ε·Σ|x_k·w_k| (ε = FLT_EPSILON). Es la cota que se usa.
//   - LayerNorm: mismas sumas que la CPU; las FMA mueven el resultado unos pocos ε sobre valores
//     de orden 1 (están normalizados): 1e-5.
//   - GELU: erff de CUDA tiene un error máximo de 2 ulp; 1e-6 relativo.

#include <gtest/gtest.h>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <random>
#include <tuple>
#include <vector>

#include "engine/cpu_ops.h"
#include "gpu/ops_naive.cuh"
#include "gpu/runtime.h"

namespace tinyllm::gpu {
namespace {

std::vector<float> randomVector(std::size_t n, unsigned seed, float scale = 1.0f) {
  std::mt19937 gen(seed);
  std::uniform_real_distribution<float> dist(-scale, scale);
  std::vector<float> v(n);
  for (float& x : v) x = dist(gen);
  return v;
}

TEST(GpuNaive, EmbeddingConUnaPosicionPorFila) {
  const std::size_t vocab = 11, ctx = 9, d = 70, n = 4;  // n·d = 280: varios bloques
  const auto tok = randomVector(vocab * d, 1), pos = randomVector(ctx * d, 2);
  const std::vector<std::int32_t> tokens = {3, 10, 0, 3}, positions = {8, 0, 5, 2};
  std::vector<float> want(n * d);
  for (std::size_t i = 0; i < n; ++i) {  // cpu::embedding con n = 1 y su posición
    engine::cpu::embedding(tok.data(), pos.data(), &tokens[i], 1,
                           static_cast<std::size_t>(positions[i]), d, want.data() + i * d);
  }
  auto dtok = copyToDevice(tok), dpos = copyToDevice(pos);
  auto dt = copyToDevice(tokens), dp = copyToDevice(positions);
  DeviceBuffer<float> out(n * d);
  naive::embedding(dtok.data(), dpos.data(), dt.data(), dp.data(), n, d, out.data());
  EXPECT_EQ(out.download(), want);
}

TEST(GpuNaive, LayerNorm) {
  for (const std::size_t d : {1u, 33u, 256u}) {
    const std::size_t n = 130;  // más filas que hilos por bloque
    auto x = randomVector(n * d, 3, 4.0f);
    for (std::size_t j = 0; j < d; ++j) x[j] += 1000.0f;  // una fila con desplazamiento grande
    const auto w = randomVector(d, 4), b = randomVector(d, 5);
    std::vector<float> want(n * d);
    engine::cpu::layerNorm(x.data(), w.data(), b.data(), n, d, want.data());
    auto dx = copyToDevice(x), dw = copyToDevice(w), db = copyToDevice(b);
    DeviceBuffer<float> out(n * d);
    naive::layerNorm(dx.data(), dw.data(), db.data(), n, d, out.data());
    const auto got = out.download();
    for (std::size_t i = 0; i < got.size(); ++i)
      ASSERT_NEAR(got[i], want[i], 1e-5) << d << " " << i;
  }
}

class GpuNaiveLinear : public ::testing::TestWithParam<std::tuple<int, int, int, bool>> {};

TEST_P(GpuNaiveLinear, IgualALaCpuDentroDeLaCota) {
  const auto [ni, ii, oi, bias] = GetParam();
  const std::size_t n = ni, in = ii, out = oi;
  const auto x = randomVector(n * in, 6), W = randomVector(out * in, 7), b = randomVector(out, 8);
  std::vector<float> want(n * out);
  engine::cpu::linear(x.data(), W.data(), bias ? b.data() : nullptr, n, in, out, want.data());
  auto dx = copyToDevice(x), dW = copyToDevice(W), db = copyToDevice(b);
  DeviceBuffer<float> y(n * out);
  naive::linear(dx.data(), dW.data(), bias ? db.data() : nullptr, n, in, out, y.data());
  const auto got = y.download();
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < out; ++j) {
      double mag = 0;
      for (std::size_t k = 0; k < in; ++k) mag += std::abs(x[i * in + k] * W[j * in + k]);
      const double tol = 2.0 * static_cast<double>(in) * FLT_EPSILON * mag + 1e-30;
      ASSERT_NEAR(got[i * out + j], want[i * out + j], tol) << i << " " << j;
    }
  }
}

// n = 1 (decode), batch chico, prefill; in y out que no son múltiplos del bloque.
INSTANTIATE_TEST_SUITE_P(Formas, GpuNaiveLinear,
                         ::testing::Values(std::make_tuple(1, 64, 200, true),
                                           std::make_tuple(4, 33, 47, true),
                                           std::make_tuple(9, 300, 17, false),
                                           std::make_tuple(1, 1, 1, true)));

TEST(GpuNaive, GeluYResidual) {
  const std::size_t count = 1000;
  auto x = randomVector(count, 9, 5.0f);
  const auto r = randomVector(count, 10);
  std::vector<float> want = x;
  engine::cpu::geluInPlace(want.data(), count);
  auto dx = copyToDevice(x);
  naive::geluInPlace(dx.data(), count);
  const auto got = dx.download();
  for (std::size_t i = 0; i < count; ++i) {
    ASSERT_NEAR(got[i], want[i], 1e-6 * (1.0 + std::abs(want[i]))) << i;
  }

  std::vector<float> sum = got;
  engine::cpu::addInPlace(sum.data(), r.data(), count);
  auto dr = copyToDevice(r);
  naive::addInPlace(dx.data(), dr.data(), count);
  EXPECT_EQ(dx.download(), sum);
}

TEST(GpuNaive, TamanoCeroNoLanzaNada) {
  naive::geluInPlace(nullptr, 0);
  naive::linear(nullptr, nullptr, nullptr, 0, 4, 4, nullptr);
  naive::layerNorm(nullptr, nullptr, nullptr, 0, 4, nullptr);
  SUCCEED();
}

}  // namespace
}  // namespace tinyllm::gpu
