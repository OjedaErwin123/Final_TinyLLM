// Tests de las operaciones CPU contra fórmulas cerradas en casos chicos (issue #15).

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include "engine/cpu_ops.h"

namespace tinyllm::engine::cpu {
namespace {

void expectNear(const std::vector<float>& got, const std::vector<double>& want, double tol) {
  ASSERT_EQ(got.size(), want.size());
  for (std::size_t i = 0; i < got.size(); ++i) {
    EXPECT_NEAR(got[i], want[i], tol * (1.0 + std::abs(want[i]))) << "índice " << i;
  }
}

TEST(CpuOps, EmbeddingSumaTokenYPosicion) {
  const std::vector<float> tok = {0, 1, 10, 11, 20, 21};                    // vocab 3, d 2
  const std::vector<float> pos = {100, 200, 300, 400, 500, 600, 700, 800};  // context 4
  const std::vector<std::int32_t> tokens = {2, 0};
  std::vector<float> out(4);
  embedding(tok.data(), pos.data(), tokens.data(), 2, /*first_pos=*/1, 2, out.data());
  EXPECT_EQ(out, (std::vector<float>{320, 421, 500, 601}));
}

// x = [1, 2, 3, 4]: media 2,5 y varianza SESGADA 1,25 (la insesgada sería 5/3).
TEST(CpuOps, LayerNormVarianzaSesgadaConPesoYSesgo) {
  const std::vector<float> x = {1, 2, 3, 4, 4, 3, 2, 1};  // dos filas
  const std::vector<float> w = {1, 2, 1, 1};
  const std::vector<float> b = {0, 0, 1, -1};
  std::vector<float> out(8);
  layerNorm(x.data(), w.data(), b.data(), 2, 4, out.data());
  const double r = 1.0 / std::sqrt(1.25 + 1e-5);
  expectNear(out,
             {-1.5 * r, -0.5 * r * 2, 0.5 * r + 1, 1.5 * r - 1,  //
              1.5 * r, 0.5 * r * 2, -0.5 * r + 1, -1.5 * r - 1},
             1e-6);
}

TEST(CpuOps, LayerNormFilaConstanteDevuelveElSesgo) {
  const std::vector<float> x = {5, 5, 5, 5};
  const std::vector<float> w = {1, 1, 1, 1};
  const std::vector<float> b = {0.1f, 0.2f, 0.3f, 0.4f};
  std::vector<float> out(4);
  layerNorm(x.data(), w.data(), b.data(), 1, 4, out.data());  // varianza 0: eps evita dividir por 0
  EXPECT_EQ(out, b);
}

// Con un desplazamiento grande, E[x²] − E[x]² en float pierde la varianza (x² ≈ 10⁸, donde la
// separación entre floats es 8). Las dos pasadas dan lo mismo que sin desplazamiento.
TEST(CpuOps, LayerNormEstableConDesplazamientoGrande) {
  const std::vector<float> x = {10001, 10002, 10003, 10004};
  const std::vector<float> w = {1, 1, 1, 1};
  const std::vector<float> b = {0, 0, 0, 0};
  std::vector<float> out(4);
  layerNorm(x.data(), w.data(), b.data(), 1, 4, out.data());
  const double r = 1.0 / std::sqrt(1.25 + 1e-5);
  expectNear(out, {-1.5 * r, -0.5 * r, 0.5 * r, 1.5 * r}, 1e-5);
}

// GELU(x) = x·Φ(x). Valores de Φ con 16 cifras. La aproximación con tanh da 0,84119 en x = 1:
// difiere en 1,5·10⁻⁴, muy por encima de la tolerancia.
TEST(CpuOps, GeluExactaConErf) {
  std::vector<float> x = {0, 1, -1, 2, -3};
  geluInPlace(x.data(), x.size());
  expectNear(x,
             {0.0, 0.8413447460685429, -0.15865525393145707, 1.9544997361036416,
              -3 * 0.0013498980316301035},
             1e-6);
}

// W en [out, in] = [3, 2]: no es cuadrada, así que usarla transpuesta daría otro resultado.
TEST(CpuOps, LinealConPesoOutInYSesgo) {
  const std::vector<float> x = {1, 2, 3, 4};        // n 2, in 2
  const std::vector<float> W = {1, 0, 0, 1, 1, 1};  // out 3
  const std::vector<float> b = {0.5f, -1, 0};
  std::vector<float> y(6);
  linear(x.data(), W.data(), b.data(), 2, 2, 3, y.data());
  EXPECT_EQ(y, (std::vector<float>{1.5f, 1, 3, 3.5f, 3, 7}));
  linear(x.data(), W.data(), nullptr, 2, 2, 3, y.data());
  EXPECT_EQ(y, (std::vector<float>{1, 2, 3, 3, 4, 7}));
}

TEST(CpuOps, SumaResidual) {
  std::vector<float> y = {1, 2, 3};
  const std::vector<float> x = {10, 20, 30};
  addInPlace(y.data(), x.data(), 3);
  EXPECT_EQ(y, (std::vector<float>{11, 22, 33}));
}

}  // namespace
}  // namespace tinyllm::engine::cpu
