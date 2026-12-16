#include "gpu/attention_naive.cuh"

#include <cmath>

#include "gpu/ops_naive.cuh"
#include "gpu/runtime.h"
#include "gpu/warp_ops.cuh"

namespace tinyllm::gpu::naive {
namespace {

unsigned blocksFor(std::size_t count) {
  return static_cast<unsigned>((count + kBlock - 1) / kBlock);
}

__global__ void convKernel(const float* x, const RowInfo* rows, std::size_t n, const float* history,
                           std::size_t d, std::size_t width, const float* W, const float* b,
                           float* out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n * d) return;
  const std::size_t r = idx / d, c = idx % d;
  const std::size_t h = width - 1;
  const RowInfo info = rows[r];
  const std::size_t start = static_cast<std::size_t>(info.group_start);
  const std::size_t t = r - start;  // índice de la fila dentro de su grupo
  const float* hist = history + static_cast<std::size_t>(info.slot) * h * d;
  float acc = 0.0f;
  for (std::size_t j = 0; j < width; ++j) {
    const std::size_t p = t + j;  // contado desde el inicio de la historia
    const float v = p >= h ? x[(start + p - h) * d + c] : hist[p * d + c];
    acc += W[c * width + j] * v;
  }
  out[idx] = b[c] + acc;
}

// Un hilo por (grupo, canal): corre su canal de la historia en orden creciente, así que solo lee
// posiciones que todavía no sobrescribió.
__global__ void updateHistoryKernel(const float* x, const GroupInfo* groups, std::size_t num_groups,
                                    float* history, std::size_t d, std::size_t width) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= num_groups * d) return;
  const std::size_t g = idx / d, c = idx % d;
  const std::size_t h = width - 1;
  const GroupInfo info = groups[g];
  const std::size_t rows = static_cast<std::size_t>(info.rows);
  float* hist = history + static_cast<std::size_t>(info.slot) * h * d;
  for (std::size_t k = 0; k < h; ++k) {
    const std::size_t m = rows + k;  // índice en [historia (h filas); grupo (rows filas)]
    hist[k * d + c] =
        m < h ? hist[m * d + c] : x[(static_cast<std::size_t>(info.start) + m - h) * d + c];
  }
}

__global__ void kvWriteKernel(const float* qkv, const RowInfo* rows, std::size_t n, std::size_t d,
                              std::size_t heads, std::size_t context, std::size_t hd, float* keys,
                              float* values) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n * d) return;
  const std::size_t r = idx / d, e = idx % d;
  const std::size_t head = e / hd, j = e % hd;
  const RowInfo info = rows[r];
  const std::size_t pos = static_cast<std::size_t>(info.pos);
  const std::size_t dst =
      ((static_cast<std::size_t>(info.slot) * heads + head) * context + pos) * hd + j;
  keys[dst] = qkv[r * 3 * d + d + e];
  values[dst] = qkv[r * 3 * d + 2 * d + e];
}

// Un hilo por (fila, cabeza, clave). Solo se calculan las claves visibles [firstKey, pos]: el
// softmax y la suma por V recorren solo ese rango, así que el resto del buffer no se lee.
__global__ void scoresKernel(const float* qkv, const RowInfo* rows, std::size_t n, std::size_t d,
                             std::size_t heads, std::size_t context, std::size_t hd,
                             std::size_t window, float scale, const float* keys, float* scores) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n * heads * context) return;
  const std::size_t k = idx % context, rh = idx / context;
  const std::size_t head = rh % heads, r = rh / heads;
  const RowInfo info = rows[r];
  const std::size_t pos = static_cast<std::size_t>(info.pos);
  if (k > pos || k < firstKey(pos, window)) return;
  const float* q = qkv + r * 3 * d + head * hd;
  const float* key =
      keys + ((static_cast<std::size_t>(info.slot) * heads + head) * context + k) * hd;
  float s = 0.0f;
  for (std::size_t j = 0; j < hd; ++j) s += q[j] * key[j];
  scores[idx] = s * scale;
}

// Un hilo por (fila, cabeza): softmax sobre las claves visibles, restando el máximo.
__global__ void softmaxKernel(const RowInfo* rows, std::size_t n, std::size_t heads,
                              std::size_t context, std::size_t window, float* scores) {
  const std::size_t rh = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (rh >= n * heads) return;
  const std::size_t pos = static_cast<std::size_t>(rows[rh / heads].pos);
  const std::size_t lo = firstKey(pos, window);
  float* s = scores + rh * context;
  float max_score = -INFINITY;
  for (std::size_t k = lo; k <= pos; ++k) max_score = fmaxf(max_score, s[k]);
  float sum = 0.0f;
  for (std::size_t k = lo; k <= pos; ++k) {
    s[k] = expf(s[k] - max_score);
    sum += s[k];
  }
  const float inv_sum = 1.0f / sum;
  for (std::size_t k = lo; k <= pos; ++k) s[k] *= inv_sum;
}

// Un hilo por (fila, cabeza, componente): suma de las probabilidades por V.
__global__ void weightedValuesKernel(const RowInfo* rows, std::size_t n, std::size_t d,
                                     std::size_t heads, std::size_t context, std::size_t hd,
                                     std::size_t window, const float* scores, const float* values,
                                     float* out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n * d) return;
  const std::size_t r = idx / d, e = idx % d;
  const std::size_t head = e / hd, j = e % hd;
  const RowInfo info = rows[r];
  const std::size_t pos = static_cast<std::size_t>(info.pos);
  const float* p = scores + (r * heads + head) * context;
  const float* v = values + (static_cast<std::size_t>(info.slot) * heads + head) * context * hd;
  float acc = 0.0f;
  for (std::size_t k = firstKey(pos, window); k <= pos; ++k) acc += p[k] * v[k * hd + j];
  out[idx] = acc;
}

}  // namespace

void causalConv(const float* x, const RowInfo* rows, std::size_t n, const float* history,
                std::size_t d, std::size_t width, const float* W, const float* b, float* out) {
  if (n * d == 0) return;
  launch(convKernel, dim3(blocksFor(n * d)), dim3(kBlock), x, rows, n, history, d, width, W, b,
         out);
  TINYLLM_CHECK_LAST();
}

void updateConvHistory(const float* x, const GroupInfo* groups, std::size_t num_groups,
                       float* history, std::size_t d, std::size_t width) {
  if (num_groups * d == 0 || width <= 1) return;
  launch(updateHistoryKernel, dim3(blocksFor(num_groups * d)), dim3(kBlock), x, groups, num_groups,
         history, d, width);
  TINYLLM_CHECK_LAST();
}

void writeKv(const float* qkv, const RowInfo* rows, std::size_t n, const engine::ModelConfig& cfg,
             float* keys, float* values) {
  if (n == 0) return;
  const std::size_t d = static_cast<std::size_t>(cfg.d_model);
  launch(kvWriteKernel, dim3(blocksFor(n * d)), dim3(kBlock), qkv, rows, n, d,
         static_cast<std::size_t>(cfg.n_heads), static_cast<std::size_t>(cfg.context),
         static_cast<std::size_t>(cfg.headDim()), keys, values);
  TINYLLM_CHECK_LAST();
}

void attention(const float* qkv, const RowInfo* rows, std::size_t n, const engine::ModelConfig& cfg,
               float* keys, float* values, float* scores, float* out, bool warp_softmax) {
  if (n == 0) return;
  const std::size_t d = static_cast<std::size_t>(cfg.d_model);
  const std::size_t heads = static_cast<std::size_t>(cfg.n_heads);
  const std::size_t context = static_cast<std::size_t>(cfg.context);
  const std::size_t hd = static_cast<std::size_t>(cfg.headDim());
  const std::size_t window = static_cast<std::size_t>(cfg.window);
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

  writeKv(qkv, rows, n, cfg, keys, values);
  launch(scoresKernel, dim3(blocksFor(n * heads * context)), dim3(kBlock), qkv, rows, n, d, heads,
         context, hd, window, scale, static_cast<const float*>(keys), scores);
  TINYLLM_CHECK_LAST();
  if (warp_softmax) {
    warp::softmax(rows, n, heads, context, window, scores);
  } else {
    launch(softmaxKernel, dim3(blocksFor(n * heads)), dim3(kBlock), rows, n, heads, context, window,
           scores);
    TINYLLM_CHECK_LAST();
  }
  launch(weightedValuesKernel, dim3(blocksFor(n * d)), dim3(kBlock), rows, n, d, heads, context, hd,
         window, static_cast<const float*>(scores), static_cast<const float*>(values), out);
  TINYLLM_CHECK_LAST();
}

}  // namespace tinyllm::gpu::naive
