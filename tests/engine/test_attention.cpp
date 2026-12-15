// Tests de la atención con KV cache y ventana (issue #17).

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <random>
#include <vector>

#include "engine/attention.h"
#include "engine/kv_cache.h"

namespace tinyllm::engine::cpu {
namespace {

ModelConfig config(std::int32_t d, std::int32_t heads, std::int32_t context, std::int32_t window) {
  return ModelConfig{16, d, 2, heads, context, 4, window};
}

std::vector<float> randomVector(std::size_t n, unsigned seed) {
  std::mt19937 gen(seed);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::vector<float> v(n);
  for (float& x : v) x = dist(gen);
  return v;
}

// Implementación independiente, en double, con la matriz de máscara completa de model.py:
// permitido = k ≤ q y (window == 0 o q − k < window).
std::vector<double> naiveAttention(const std::vector<float>& qkv, std::size_t n,
                                   const ModelConfig& cfg) {
  const std::size_t d = cfg.d_model, heads = cfg.n_heads, hd = cfg.headDim();
  const long window = cfg.window;
  std::vector<double> out(n * d, 0.0);
  for (std::size_t h = 0; h < heads; ++h) {
    for (std::size_t q = 0; q < n; ++q) {
      std::vector<double> score(n, -INFINITY);
      double mx = -INFINITY;
      for (std::size_t k = 0; k < n; ++k) {
        const long diff = static_cast<long>(q) - static_cast<long>(k);
        if (diff < 0 || (window > 0 && diff >= window)) continue;
        double s = 0;
        for (std::size_t j = 0; j < hd; ++j) {
          s += static_cast<double>(qkv[q * 3 * d + h * hd + j]) * qkv[k * 3 * d + d + h * hd + j];
        }
        score[k] = s / std::sqrt(static_cast<double>(hd));
        mx = std::max(mx, score[k]);
      }
      double sum = 0;
      for (double& s : score) sum += (s = std::exp(s - mx));
      for (std::size_t k = 0; k < n; ++k) {
        for (std::size_t j = 0; j < hd; ++j) {
          out[q * d + h * hd + j] += score[k] / sum * qkv[k * 3 * d + 2 * d + h * hd + j];
        }
      }
    }
  }
  return out;
}

TEST(KvCache, LayoutCapaSlotCabezaPosicion) {
  const ModelConfig cfg = config(8, 2, 5, 0);  // head_dim 4, 2 capas
  KvCache cache(cfg, 3);
  const std::ptrdiff_t perHead = 5 * 4;  // context · head_dim
  EXPECT_EQ(cache.keys(0, 0, 1) - cache.keys(0, 0, 0), perHead);
  EXPECT_EQ(cache.keys(0, 1, 0) - cache.keys(0, 0, 0), 2 * perHead);      // · cabezas
  EXPECT_EQ(cache.keys(1, 0, 0) - cache.keys(0, 0, 0), 3 * 2 * perHead);  // · slots · cabezas
  EXPECT_EQ(cache.convHistory(1, 2) - cache.convHistory(0, 0), (1 * 3 + 2) * 3 * 8);
  EXPECT_EQ(cache.bytes(), (2 * 2 * 3 * 2 * 5 * 4 + 2 * 3 * 3 * 8) * sizeof(float));
}

TEST(KvCache, ResetSlotLimpiaSoloLaHistoriaDeEseSlot) {
  KvCache cache(config(8, 2, 5, 0), 2);
  for (std::size_t l = 0; l < 2; ++l) {
    for (std::size_t s = 0; s < 2; ++s) cache.convHistory(l, s)[0] = 7.0f;
  }
  cache.resetSlot(1);
  EXPECT_EQ(cache.convHistory(0, 0)[0], 7.0f);
  EXPECT_EQ(cache.convHistory(1, 1)[0], 0.0f);
  EXPECT_EQ(cache.convHistory(0, 1)[0], 0.0f);
}

// d = 1, una cabeza: cada fila de qkv es [q, k, v] y la escala es 1/√1.
// Posición 0: solo se ve a sí misma, y = v0 = 10.
// Posición 1: puntajes [q1·k0, q1·k1] = [1, 0] → y = (e·10 + 1·20) / (e + 1).
TEST(Attention, FormulaCerradaConUnaCabeza) {
  const ModelConfig cfg = config(1, 1, 4, 0);
  KvCache cache(cfg, 1);
  const std::vector<float> qkv = {1, 1, 10, 1, 0, 20};
  std::vector<float> out(2);
  attention(qkv.data(), 2, 0, cfg, cache, 0, 0, out.data());
  const double e = std::exp(1.0);
  EXPECT_FLOAT_EQ(out[0], 10.0f);
  EXPECT_NEAR(out[1], (e * 10 + 20) / (e + 1), 1e-5);
}

// Puntajes de ~10⁴: exp(10⁴) desborda a infinito en float (el máximo es ~3,4·10³⁸ ≈ e^88).
// Restando el máximo, el softmax da un resultado finito: la clave con mayor puntaje se lleva todo.
TEST(Attention, SoftmaxEstableConPuntajesGrandes) {
  const ModelConfig cfg = config(1, 1, 4, 0);
  KvCache cache(cfg, 1);
  const std::vector<float> qkv = {100, 100, 1, 100, 99, 2};  // puntajes 10⁴ y 9900
  std::vector<float> out(2);
  attention(qkv.data(), 2, 0, cfg, cache, 0, 0, out.data());
  EXPECT_FLOAT_EQ(out[0], 1.0f);
  EXPECT_FLOAT_EQ(out[1], 1.0f);  // e^−100 ≈ 0: el peso de v = 2 es despreciable
}

class AttentionVsNaive : public ::testing::TestWithParam<int> {};

TEST_P(AttentionVsNaive, IgualALaMascaraCompleta) {
  const ModelConfig cfg = config(8, 2, 16, GetParam());
  const std::size_t n = 11;
  const std::vector<float> qkv = randomVector(n * 3 * 8, 7);
  KvCache cache(cfg, 1);
  std::vector<float> out(n * 8);
  attention(qkv.data(), n, 0, cfg, cache, 1, 0, out.data());
  const std::vector<double> want = naiveAttention(qkv, n, cfg);
  for (std::size_t i = 0; i < out.size(); ++i) EXPECT_NEAR(out[i], want[i], 1e-5) << i;
}

// Sin ventana, ventana 3 (no divide a nada), y ventana mayor que la secuencia (no recorta).
INSTANTIATE_TEST_SUITE_P(Ventanas, AttentionVsNaive, ::testing::Values(0, 3, 64));

// Criterio del issue: el forward es igual a prefill + pasos de decode, bit a bit.
class AttentionForwardVsDecode : public ::testing::TestWithParam<int> {};

TEST_P(AttentionForwardVsDecode, PrefillMasPasosIgualAlForward) {
  const ModelConfig cfg = config(8, 2, 16, GetParam());
  const std::size_t n = 12, prompt = 5, d = 8;
  const std::vector<float> qkv = randomVector(n * 3 * d, 11);

  KvCache full_cache(cfg, 1);
  std::vector<float> full(n * d);
  attention(qkv.data(), n, 0, cfg, full_cache, 0, 0, full.data());

  KvCache cache(cfg, 1);
  std::vector<float> out(n * d);
  attention(qkv.data(), prompt, 0, cfg, cache, 0, 0, out.data());
  for (std::size_t t = prompt; t < n; ++t) {
    attention(qkv.data() + t * 3 * d, 1, t, cfg, cache, 0, 0, out.data() + t * d);
  }
  EXPECT_EQ(out, full);
}

INSTANTIATE_TEST_SUITE_P(Ventanas, AttentionForwardVsDecode, ::testing::Values(0, 3));

// Con ventana 2, la posición 2 ve las claves 1 y 2: cambiar el token 0 no la afecta.
// Sin ventana sí la afecta.
TEST(Attention, LaVentanaExcluyeLasClavesViejas) {
  for (const int window : {2, 0}) {
    const ModelConfig cfg = config(4, 1, 8, window);
    std::vector<float> a = randomVector(3 * 12, 3), b = a;
    for (std::size_t j = 0; j < 12; ++j) b[j] += 5.0f;  // otro token 0 (q, k y v)
    KvCache ca(cfg, 1), cb(cfg, 1);
    std::vector<float> oa(12), ob(12);
    attention(a.data(), 3, 0, cfg, ca, 0, 0, oa.data());
    attention(b.data(), 3, 0, cfg, cb, 0, 0, ob.data());
    const std::vector<float> last_a(oa.begin() + 8, oa.end()), last_b(ob.begin() + 8, ob.end());
    if (window == 2) {
      EXPECT_EQ(last_a, last_b);
    } else {
      EXPECT_NE(last_a, last_b);
    }
  }
}

TEST(Attention, LosSlotsSonIndependientes) {
  const ModelConfig cfg = config(8, 2, 16, 0);
  const std::size_t n = 6, d = 8;
  const std::vector<float> a = randomVector(n * 3 * d, 21), b = randomVector(n * 3 * d, 22);
  KvCache solo(cfg, 2), both(cfg, 2);
  std::vector<float> want(n * d), got(n * d), other(n * d);
  attention(a.data(), n, 0, cfg, solo, 1, 0, want.data());
  attention(a.data(), n, 0, cfg, both, 1, 0, got.data());
  attention(b.data(), n, 0, cfg, both, 1, 1, other.data());  // otra secuencia en el slot 1
  attention(a.data() + (n - 1) * 3 * d, 1, n - 1, cfg, both, 1, 0, got.data() + (n - 1) * d);
  EXPECT_EQ(got, want);
}

}  // namespace
}  // namespace tinyllm::engine::cpu
