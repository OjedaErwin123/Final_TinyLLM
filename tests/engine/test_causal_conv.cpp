// Tests de la convolución causal (issue #16).

#include <gtest/gtest.h>

#include <cstddef>
#include <random>
#include <vector>

#include "engine/causal_conv.h"

namespace tinyllm::engine::cpu {
namespace {

std::vector<float> randomVector(std::size_t n, unsigned seed) {
  std::mt19937 gen(seed);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> v(n);
  for (float& x : v) x = dist(gen);
  return v;
}

// d = 2, w = 3. Canal 0: W = [1, 10, 100] (la entrada más nueva pesa 100). Canal 1: W = [1, 1, 1].
// out[t][0] = b + x[t−2] + 10·x[t−1] + 100·x[t], con x = 0 antes de la posición 0.
TEST(CausalConv, FormulaConCerosAntesDelInicio) {
  const std::vector<float> x = {1, 1, 2, 2, 3, 3};  // n = 3: canal 0 = 1, 2, 3; canal 1 = 1, 2, 3
  const std::vector<float> W = {1, 10, 100, 1, 1, 1};
  const std::vector<float> b = {0.5f, 0};
  std::vector<float> out(6);
  causalConv(x.data(), nullptr, W.data(), b.data(), 3, 2, 3, out.data());
  EXPECT_EQ(out, (std::vector<float>{100.5f, 1, 210.5f, 3, 321.5f, 6}));
}

TEST(CausalConv, UsaLaHistoriaAntesDelInicio) {
  const std::vector<float> history = {7, 0, 5, 0};  // w − 1 = 2 filas: x[−2] = 7, x[−1] = 5
  const std::vector<float> x = {1, 0};
  const std::vector<float> W = {1, 10, 100, 1, 1, 1};
  const std::vector<float> b = {0, 0};
  std::vector<float> out(2);
  causalConv(x.data(), history.data(), W.data(), b.data(), 1, 2, 3, out.data());
  EXPECT_EQ(out[0], 7 + 10 * 5 + 100 * 1);
}

TEST(CausalConv, ActualizarHistoriaConMenosYMasFilasQueLaVentana) {
  const std::size_t d = 1, w = 4;  // historia de 3 filas
  std::vector<float> history = {0, 0, 0};
  const std::vector<float> a = {1}, bc = {2, 3}, many = {4, 5, 6, 7, 8};
  updateConvHistory(history.data(), a.data(), 1, d, w);
  EXPECT_EQ(history, (std::vector<float>{0, 0, 1}));
  updateConvHistory(history.data(), bc.data(), 2, d, w);
  EXPECT_EQ(history, (std::vector<float>{1, 2, 3}));
  updateConvHistory(history.data(), many.data(), 5, d, w);
  EXPECT_EQ(history, (std::vector<float>{6, 7, 8}));
}

TEST(CausalConv, AnchoUnoNoTieneHistoria) {
  const std::vector<float> x = {2, 3};  // n 2, d 1
  const std::vector<float> W = {4}, b = {1};
  std::vector<float> out(2);
  causalConv(x.data(), nullptr, W.data(), b.data(), 2, 1, 1, out.data());
  EXPECT_EQ(out, (std::vector<float>{9, 13}));
  updateConvHistory(nullptr, x.data(), 2, 1, 1);  // no toca la memoria
}

// Criterio del issue: el forward de N tokens es igual a N pasos con historia. Bit a bit, porque
// cada salida suma los mismos términos en el mismo orden.
TEST(CausalConv, ForwardIgualAPasosConHistoria) {
  const std::size_t n = 9, d = 5, w = 4;
  const std::vector<float> x = randomVector(n * d, 1), W = randomVector(d * w, 2),
                           b = randomVector(d, 3);
  std::vector<float> full(n * d);
  causalConv(x.data(), nullptr, W.data(), b.data(), n, d, w, full.data());

  std::vector<float> history((w - 1) * d, 0.0f), stepwise(n * d);
  for (std::size_t t = 0; t < n; ++t) {
    causalConv(x.data() + t * d, history.data(), W.data(), b.data(), 1, d, w,
               stepwise.data() + t * d);
    updateConvHistory(history.data(), x.data() + t * d, 1, d, w);
  }
  EXPECT_EQ(stepwise, full);
}

// Prefill de un prompt y después decode: lo que hará el motor.
TEST(CausalConv, PrefillLuegoDecodeIgualAlForward) {
  const std::size_t n = 7, prompt = 2, d = 3, w = 4;  // prompt más corto que la historia
  const std::vector<float> x = randomVector(n * d, 4), W = randomVector(d * w, 5),
                           b = randomVector(d, 6);
  std::vector<float> full(n * d);
  causalConv(x.data(), nullptr, W.data(), b.data(), n, d, w, full.data());

  std::vector<float> history((w - 1) * d, 0.0f), out(n * d);
  causalConv(x.data(), nullptr, W.data(), b.data(), prompt, d, w, out.data());
  updateConvHistory(history.data(), x.data(), prompt, d, w);
  for (std::size_t t = prompt; t < n; ++t) {
    causalConv(x.data() + t * d, history.data(), W.data(), b.data(), 1, d, w, out.data() + t * d);
    updateConvHistory(history.data(), x.data() + t * d, 1, d, w);
  }
  EXPECT_EQ(out, full);
}

}  // namespace
}  // namespace tinyllm::engine::cpu
