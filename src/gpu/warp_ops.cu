#include "gpu/warp_ops.cuh"

#include <cmath>
#include <stdexcept>
#include <string>

#include "gpu/runtime.h"

namespace tinyllm::gpu::warp {
namespace {

constexpr unsigned kFullMask = 0xffffffffu;
constexpr int kWarp = 32;
constexpr float kLayerNormEps = 1e-5f;

// Suma y máximo de los 32 valores del warp; todos los hilos reciben el resultado. Todos los hilos
// del warp tienen que llegar a la llamada (nada de return antes dentro de un warp).
__device__ inline float warpSum(float v) {
  for (int offset = kWarp / 2; offset > 0; offset /= 2) v += __shfl_xor_sync(kFullMask, v, offset);
  return v;
}

__device__ inline float warpMax(float v) {
  for (int offset = kWarp / 2; offset > 0; offset /= 2) {
    v = fmaxf(v, __shfl_xor_sync(kFullMask, v, offset));
  }
  return v;
}

unsigned blocksForWarps(std::size_t warps) {
  return static_cast<unsigned>((warps + kWarpsPerBlock - 1) / kWarpsPerBlock);
}

// ROWS: tope de filas en tiempo de compilación (1, 4 o 16), para que el acumulador viva en
// registros y el decode de una fila no pague las comprobaciones de 16.
template <int ROWS>
__global__ void gemvKernel(const float* x, const float* W, const float* b, std::size_t n,
                           std::size_t in, std::size_t out, float* y) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / kWarp;
  const std::size_t lane = threadIdx.x % kWarp;
  if (j >= out) return;  // j es el mismo para todo el warp: sale el warp entero
  float acc[ROWS];
  for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;
  const float* wj = W + j * in;
  for (std::size_t k = lane; k < in; k += kWarp) {
    const float w = wj[k];
    for (int r = 0; r < ROWS; ++r) {
      if (static_cast<std::size_t>(r) < n) acc[r] += x[static_cast<std::size_t>(r) * in + k] * w;
    }
  }
  for (int r = 0; r < ROWS; ++r) {
    if (static_cast<std::size_t>(r) >= n) break;  // n es el mismo para todo el warp
    const float s = warpSum(acc[r]);
    if (lane == 0) y[static_cast<std::size_t>(r) * out + j] = b != nullptr ? s + b[j] : s;
  }
}

__global__ void layerNormKernel(const float* x, const float* w, const float* b, std::size_t n,
                                std::size_t d, float* out) {
  const std::size_t row =
      static_cast<std::size_t>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / kWarp;
  const std::size_t lane = threadIdx.x % kWarp;
  if (row >= n) return;
  const float* xr = x + row * d;
  const float inv_d = 1.0f / static_cast<float>(d);
  float sum = 0.0f;
  for (std::size_t k = lane; k < d; k += kWarp) sum += xr[k];
  const float mean = warpSum(sum) * inv_d;
  float sq = 0.0f;
  for (std::size_t k = lane; k < d; k += kWarp) {
    const float c = xr[k] - mean;
    sq += c * c;
  }
  const float rstd = 1.0f / sqrtf(warpSum(sq) * inv_d + kLayerNormEps);
  float* o = out + row * d;
  for (std::size_t k = lane; k < d; k += kWarp) o[k] = (xr[k] - mean) * rstd * w[k] + b[k];
}

__global__ void softmaxKernel(const naive::RowInfo* rows, std::size_t n, std::size_t heads,
                              std::size_t context, std::size_t window, float* scores) {
  const std::size_t rh =
      static_cast<std::size_t>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / kWarp;
  const std::size_t lane = threadIdx.x % kWarp;
  if (rh >= n * heads) return;
  const std::size_t pos = static_cast<std::size_t>(rows[rh / heads].pos);
  const std::size_t lo = naive::firstKey(pos, window);
  float* s = scores + rh * context;
  float m = -INFINITY;
  for (std::size_t k = lo + lane; k <= pos; k += kWarp) m = fmaxf(m, s[k]);
  m = warpMax(m);
  float sum = 0.0f;
  for (std::size_t k = lo + lane; k <= pos; k += kWarp) {
    s[k] = expf(s[k] - m);
    sum += s[k];
  }
  const float inv_sum = 1.0f / warpSum(sum);
  for (std::size_t k = lo + lane; k <= pos; k += kWarp) s[k] *= inv_sum;
}

}  // namespace

void linear(const float* x, const float* W, const float* b, std::size_t n, std::size_t in,
            std::size_t out, float* y) {
  if (n * out == 0) return;
  if (n > static_cast<std::size_t>(kMaxGemvRows)) {
    throw std::invalid_argument("GEMV con " + std::to_string(n) + " filas: el máximo es " +
                                std::to_string(kMaxGemvRows));
  }
  const dim3 grid(blocksForWarps(out)), block(kWarpsPerBlock * kWarp);
  if (n == 1) {
    launch(gemvKernel<1>, grid, block, x, W, b, n, in, out, y);
  } else if (n <= 4) {
    launch(gemvKernel<4>, grid, block, x, W, b, n, in, out, y);
  } else {
    launch(gemvKernel<kMaxGemvRows>, grid, block, x, W, b, n, in, out, y);
  }
  TINYLLM_CHECK_LAST();
}

void layerNorm(const float* x, const float* w, const float* b, std::size_t n, std::size_t d,
               float* out) {
  if (n == 0) return;
  launch(layerNormKernel, dim3(blocksForWarps(n)), dim3(kWarpsPerBlock * kWarp), x, w, b, n, d,
         out);
  TINYLLM_CHECK_LAST();
}

void softmax(const naive::RowInfo* rows, std::size_t n, std::size_t heads, std::size_t context,
             std::size_t window, float* scores) {
  if (n * heads == 0) return;
  launch(softmaxKernel, dim3(blocksForWarps(n * heads)), dim3(kWarpsPerBlock * kWarp), rows, n,
         heads, context, window, scores);
  TINYLLM_CHECK_LAST();
}

}  // namespace tinyllm::gpu::warp
