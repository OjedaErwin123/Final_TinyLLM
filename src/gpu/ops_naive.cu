#include "gpu/ops_naive.cuh"

#include <cmath>

#include "gpu/runtime.h"

namespace tinyllm::gpu::naive {
namespace {

constexpr float kLayerNormEps = 1e-5f;

unsigned blocksFor(std::size_t count) {
  return static_cast<unsigned>((count + kBlock - 1) / kBlock);
}

__global__ void embeddingKernel(const float* tok_emb, const float* pos_emb,
                                const std::int32_t* tokens, const std::int32_t* positions,
                                std::size_t n, std::size_t d, float* out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n * d) return;
  const std::size_t i = idx / d, j = idx % d;
  out[idx] = tok_emb[static_cast<std::size_t>(tokens[i]) * d + j] +
             pos_emb[static_cast<std::size_t>(positions[i]) * d + j];
}

__global__ void layerNormKernel(const float* x, const float* w, const float* b, std::size_t n,
                                std::size_t d, float* out) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float* row = x + i * d;
  const float inv_d = 1.0f / static_cast<float>(d);
  float sum = 0.0f;
  for (std::size_t j = 0; j < d; ++j) sum += row[j];
  const float mean = sum * inv_d;
  float sq = 0.0f;
  for (std::size_t j = 0; j < d; ++j) {
    const float c = row[j] - mean;
    sq += c * c;
  }
  const float rstd = 1.0f / sqrtf(sq * inv_d + kLayerNormEps);
  float* o = out + i * d;
  for (std::size_t j = 0; j < d; ++j) o[j] = (row[j] - mean) * rstd * w[j] + b[j];
}

__global__ void linearKernel(const float* x, const float* W, const float* b, std::size_t n,
                             std::size_t in, std::size_t out, float* y) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n * out) return;
  const std::size_t i = idx / out, j = idx % out;
  const float* xi = x + i * in;
  const float* wj = W + j * in;
  float acc = 0.0f;
  for (std::size_t k = 0; k < in; ++k) acc += xi[k] * wj[k];
  y[idx] = b != nullptr ? acc + b[j] : acc;
}

__global__ void geluKernel(float* x, std::size_t count) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) x[i] = 0.5f * x[i] * (1.0f + erff(x[i] * 0.70710678118654752440f));
}

__global__ void addKernel(float* y, const float* x, std::size_t count) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) y[i] += x[i];
}

}  // namespace

void embedding(const float* tok_emb, const float* pos_emb, const std::int32_t* tokens,
               const std::int32_t* positions, std::size_t n, std::size_t d, float* out) {
  if (n * d == 0) return;
  launch(embeddingKernel, dim3(blocksFor(n * d)), dim3(kBlock), tok_emb, pos_emb, tokens, positions,
         n, d, out);
  TINYLLM_CHECK_LAST();
}

void layerNorm(const float* x, const float* w, const float* b, std::size_t n, std::size_t d,
               float* out) {
  if (n == 0) return;
  launch(layerNormKernel, dim3(blocksFor(n)), dim3(kBlock), x, w, b, n, d, out);
  TINYLLM_CHECK_LAST();
}

void linear(const float* x, const float* W, const float* b, std::size_t n, std::size_t in,
            std::size_t out, float* y) {
  if (n * out == 0) return;
  launch(linearKernel, dim3(blocksFor(n * out)), dim3(kBlock), x, W, b, n, in, out, y);
  TINYLLM_CHECK_LAST();
}

void geluInPlace(float* x, std::size_t count) {
  if (count == 0) return;
  launch(geluKernel, dim3(blocksFor(count)), dim3(kBlock), x, count);
  TINYLLM_CHECK_LAST();
}

void addInPlace(float* y, const float* x, std::size_t count) {
  if (count == 0) return;
  launch(addKernel, dim3(blocksFor(count)), dim3(kBlock), y, x, count);
  TINYLLM_CHECK_LAST();
}

}  // namespace tinyllm::gpu::naive
