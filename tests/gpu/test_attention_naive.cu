// Convolución, atención naive y KV cache en GPU contra el gemelo en CPU (issue #26), en prefill y
// en pasos de decode en batch con secuencias en distintas posiciones.
//
// Tolerancia: 1e-5 absoluta. Las entradas están en [−1, 1]; la atención es un promedio ponderado
// de V (|salida| ≤ 1) y la GPU normaliza las probabilidades antes de multiplicar por V, mientras
// la CPU divide al final: son unos pocos ε de diferencia. La convolución suma w = 4 términos.
// El caché (K y V) es una copia: se compara bit a bit.

#include <gtest/gtest.h>

#include <cstdint>
#include <random>
#include <vector>

#include "engine/attention.h"
#include "engine/causal_conv.h"
#include "engine/kv_cache.h"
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

void expectNear(const std::vector<float>& got, const std::vector<float>& want, double tol,
                const char* what) {
  ASSERT_EQ(got.size(), want.size()) << what;
  for (std::size_t i = 0; i < got.size(); ++i)
    ASSERT_NEAR(got[i], want[i], tol) << what << " " << i;
}

// Dos secuencias: prefill de cada una (un grupo por llamada) y después pasos de decode en batch
// (un grupo de una fila por secuencia). Se compara cada salida con la CPU, que procesa cada
// secuencia por su lado.
class GpuAttentionNaive : public ::testing::TestWithParam<int> {};

TEST_P(GpuAttentionNaive, PrefillYDecodeEnBatchComoLaCpu) {
  const engine::ModelConfig cfg{16, 8, 2, 2, 12, 4, GetParam()};  // head_dim 4, contexto 12
  const std::size_t d = 8, w = 4, layer = 1;
  const std::size_t prompt[2] = {5, 2};   // la segunda, más corta que la historia de la conv
  const std::size_t slot_of[2] = {2, 0};  // slots distintos, en otro orden
  const auto convW = randomVector(d * w, 1), convB = randomVector(d, 2);

  engine::KvCache cpu_cache(cfg, 3);
  DeviceKvCache gpu_cache(cfg, 3);
  auto dW = copyToDevice(convW), dB = copyToDevice(convB);
  DeviceBuffer<float> scores(8 * 2 * 12);  // filas · cabezas · contexto (el prefill más largo)

  // --- prefill de cada secuencia ---
  for (int s = 0; s < 2; ++s) {
    const std::size_t n = prompt[s], slot = slot_of[s];
    const auto x = randomVector(n * d, 10 + s), qkv = randomVector(n * 3 * d, 20 + s);
    std::vector<float> conv_want(n * d), att_want(n * d);
    engine::cpu::causalConv(x.data(), cpu_cache.convHistory(layer, slot), convW.data(),
                            convB.data(), n, d, w, conv_want.data());
    engine::cpu::updateConvHistory(cpu_cache.convHistory(layer, slot), x.data(), n, d, w);
    engine::cpu::attention(qkv.data(), n, 0, cfg, cpu_cache, layer, slot, att_want.data());

    std::vector<RowInfo> rows(n);
    for (std::size_t r = 0; r < n; ++r) {
      rows[r] = {static_cast<std::int32_t>(slot), static_cast<std::int32_t>(r), 0};
    }
    const std::vector<GroupInfo> groups = {
        {static_cast<std::int32_t>(slot), 0, static_cast<std::int32_t>(n)}};
    auto dx = copyToDevice(x);
    auto dqkv = copyToDevice(qkv);
    auto drows = copyToDevice(rows);
    auto dgroups = copyToDevice(groups);
    DeviceBuffer<float> conv_out(n * d), att_out(n * d);
    naive::causalConv(dx.data(), drows.data(), n, gpu_cache.convHistory(layer), d, w, dW.data(),
                      dB.data(), conv_out.data());
    naive::updateConvHistory(dx.data(), dgroups.data(), 1, gpu_cache.convHistory(layer), d, w);
    naive::attention(dqkv.data(), drows.data(), n, cfg, gpu_cache.keys(layer),
                     gpu_cache.values(layer), scores.data(), att_out.data());
    expectNear(conv_out.download(), conv_want, 1e-5, "conv prefill");
    expectNear(att_out.download(), att_want, 1e-5, "atención prefill");
  }

  // --- 6 pasos de decode en batch: la fila 0 es la secuencia 0 y la fila 1 la secuencia 1 ---
  std::size_t pos[2] = {prompt[0], prompt[1]};
  for (int step = 0; step < 6; ++step) {
    const auto x = randomVector(2 * d, 100 + step), qkv = randomVector(2 * 3 * d, 200 + step);
    std::vector<float> conv_want(2 * d), att_want(2 * d);
    for (int s = 0; s < 2; ++s) {
      const std::size_t slot = slot_of[s];
      float* hist = cpu_cache.convHistory(layer, slot);
      engine::cpu::causalConv(x.data() + s * d, hist, convW.data(), convB.data(), 1, d, w,
                              conv_want.data() + s * d);
      engine::cpu::updateConvHistory(hist, x.data() + s * d, 1, d, w);
      engine::cpu::attention(qkv.data() + s * 3 * d, 1, pos[s], cfg, cpu_cache, layer, slot,
                             att_want.data() + s * d);
    }
    const std::vector<RowInfo> rows = {
        {static_cast<std::int32_t>(slot_of[0]), static_cast<std::int32_t>(pos[0]), 0},
        {static_cast<std::int32_t>(slot_of[1]), static_cast<std::int32_t>(pos[1]), 1}};
    const std::vector<GroupInfo> groups = {{static_cast<std::int32_t>(slot_of[0]), 0, 1},
                                           {static_cast<std::int32_t>(slot_of[1]), 1, 1}};
    auto dx = copyToDevice(x);
    auto dqkv = copyToDevice(qkv);
    auto drows = copyToDevice(rows);
    auto dgroups = copyToDevice(groups);
    DeviceBuffer<float> conv_out(2 * d), att_out(2 * d);
    naive::causalConv(dx.data(), drows.data(), 2, gpu_cache.convHistory(layer), d, w, dW.data(),
                      dB.data(), conv_out.data());
    naive::updateConvHistory(dx.data(), dgroups.data(), 2, gpu_cache.convHistory(layer), d, w);
    naive::attention(dqkv.data(), drows.data(), 2, cfg, gpu_cache.keys(layer),
                     gpu_cache.values(layer), scores.data(), att_out.data());
    expectNear(conv_out.download(), conv_want, 1e-5, "conv decode");
    expectNear(att_out.download(), att_want, 1e-5, "atención decode");
    ++pos[0];
    ++pos[1];
  }

  // K y V de la capa son una copia: iguales bit a bit en las posiciones escritas.
  std::vector<float> gk(2 * 3 * 2 * 12 * 4), gv(gk.size());  // capas · slots · cabezas · ctx · hd
  TINYLLM_CUDA_CHECK(
      cudaMemcpy(gk.data(), gpu_cache.keys(0), gk.size() * sizeof(float), cudaMemcpyDeviceToHost));
  TINYLLM_CUDA_CHECK(cudaMemcpy(gv.data(), gpu_cache.values(0), gv.size() * sizeof(float),
                                cudaMemcpyDeviceToHost));
  for (int s = 0; s < 2; ++s) {
    for (std::size_t h = 0; h < 2; ++h) {
      const std::size_t base = ((layer * 3 + slot_of[s]) * 2 + h) * 12 * 4;
      const float* ck = cpu_cache.keys(layer, slot_of[s], h);
      const float* cv = cpu_cache.values(layer, slot_of[s], h);
      for (std::size_t e = 0; e < pos[s] * 4; ++e) {
        ASSERT_EQ(gk[base + e], ck[e]) << "K " << s << " " << h << " " << e;
        ASSERT_EQ(gv[base + e], cv[e]) << "V " << s << " " << h << " " << e;
      }
    }
  }
}

// Sin ventana, ventana 3 (recorta desde la posición 3) y ventana mayor que el contexto.
INSTANTIATE_TEST_SUITE_P(Ventanas, GpuAttentionNaive, ::testing::Values(0, 3, 64));

TEST(GpuKvCache, ResetSlotLimpiaSoloEseSlot) {
  const engine::ModelConfig cfg{16, 8, 2, 2, 12, 4, 0};
  DeviceKvCache cache(cfg, 2);
  const std::size_t per_slot = 3 * 8;
  const std::vector<float> ones(2 * per_slot, 1.0f);
  for (std::size_t l = 0; l < 2; ++l) {
    TINYLLM_CUDA_CHECK(cudaMemcpy(cache.convHistory(l), ones.data(), ones.size() * sizeof(float),
                                  cudaMemcpyHostToDevice));
  }
  cache.resetSlot(1);
  for (std::size_t l = 0; l < 2; ++l) {
    std::vector<float> h(2 * per_slot);
    TINYLLM_CUDA_CHECK(cudaMemcpy(h.data(), cache.convHistory(l), h.size() * sizeof(float),
                                  cudaMemcpyDeviceToHost));
    EXPECT_EQ(h[0], 1.0f);
    EXPECT_EQ(h[per_slot - 1], 1.0f);
    EXPECT_EQ(h[per_slot], 0.0f);
    EXPECT_EQ(h[2 * per_slot - 1], 0.0f);
  }
}

}  // namespace
}  // namespace tinyllm::gpu
