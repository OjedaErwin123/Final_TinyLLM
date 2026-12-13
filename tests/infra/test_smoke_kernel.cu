// Test de humo de la infraestructura: el mismo .cu compila con nvcc (GPU) y con g++ (emulación).
// Ejercita lo que usarán los kernels reales: memoria compartida, __syncthreads, __shfl_down_sync
// y la comparación contra un gemelo en CPU con tolerancia declarada.
#include <gtest/gtest.h>

#include <cmath>
#include <numeric>
#include <vector>

#include "cuda_compat.h"

namespace {

constexpr int kBlock = 128;  // 4 warps

// Suma por bloque: cada warp reduce con shuffles, luego el warp 0 reduce los parciales.
__global__ void blockSum(const float* in, float* out, int n) {
  __shared__ float warpSums[kBlock / 32];
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  float v = i < n ? in[i] : 0.0f;
  for (int offset = 16; offset > 0; offset /= 2) {
    v += __shfl_down_sync(0xffffffffu, v, offset);
  }
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  if (lane == 0) {
    warpSums[warp] = v;
  }
  __syncthreads();
  if (warp == 0) {
    v = lane < kBlock / 32 ? warpSums[lane] : 0.0f;
    for (int offset = 16; offset > 0; offset /= 2) {
      v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    if (lane == 0) {
      out[blockIdx.x] = v;
    }
  }
}

std::vector<float> blockSumCpu(const std::vector<float>& in, int blocks) {
  std::vector<float> out(blocks, 0.0f);
  for (size_t i = 0; i < in.size(); ++i) {
    out[i / kBlock] += in[i];
  }
  return out;
}

}  // namespace

// Con nvcc los kernels tienen que correr en la GPU de verdad, no en la emulación. Sin esto,
// un build con USE_CUDA=ON que por error compilara los .cu con g++ pasaría todos los tests.
TEST(Infra, BackendMatchesCompiler) {
#ifdef __CUDACC__
  EXPECT_STREQ(CUDA_BACKEND, "GPU (nvcc)");
#else
  EXPECT_STREQ(CUDA_BACKEND, "CPU emulation (threads)");
#endif
}

TEST(Infra, BlockSumMatchesCpu) {
  const int n = 1000;  // no múltiplo del bloque: prueba el borde
  const int blocks = static_cast<int>(cdiv(n, kBlock));
  std::vector<float> in(n);
  for (int i = 0; i < n; ++i) {
    in[i] = 0.001f * static_cast<float>(i % 97) - 0.04f;
  }

  float* dIn = nullptr;
  float* dOut = nullptr;
  CHECK(cudaMalloc(&dIn, n * sizeof(float)));
  CHECK(cudaMalloc(&dOut, blocks * sizeof(float)));
  CHECK(cudaMemcpy(dIn, in.data(), n * sizeof(float), cudaMemcpyHostToDevice));
  launch(blockSum, dim3(blocks), dim3(kBlock), static_cast<const float*>(dIn), dOut, n);
  CHECK(cudaGetLastError());
  CHECK(cudaDeviceSynchronize());
  std::vector<float> gpu(blocks);
  CHECK(cudaMemcpy(gpu.data(), dOut, blocks * sizeof(float), cudaMemcpyDeviceToHost));
  CHECK(cudaFree(dIn));
  CHECK(cudaFree(dOut));

  // Tolerancia: la CPU suma en orden y la GPU en árbol, así que redondean distinto
  // (la suma en coma flotante no es asociativa). Cotas de primer orden, con u = 2^-24:
  //   secuencial:          |error| <= u * sum_k |S_k|          (S_k = sumas parciales)
  //   árbol de 128 = 2^7:  |error| <= 7 * u * sum_i |x_i|
  // Con estos datos, la suma de las dos cotas da <= 8e-6 por bloque (el máximo observado
  // es 3e-7), así que 1e-5 cubre el peor caso.
  const std::vector<float> cpu = blockSumCpu(in, blocks);
  for (int b = 0; b < blocks; ++b) {
    EXPECT_NEAR(gpu[b], cpu[b], 1e-5f) << "bloque " << b;
  }
}
