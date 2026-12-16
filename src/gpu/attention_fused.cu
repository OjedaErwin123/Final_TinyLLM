#include "gpu/attention_fused.cuh"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "gpu/runtime.h"

namespace tinyllm::gpu::fused {
namespace {

constexpr unsigned kFullMask = 0xffffffffu;
constexpr int kWarp = 32;
constexpr int kWarps = 2;  // warps por bloque
constexpr int kThreads = kWarps * kWarp;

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

// Índice con relleno: una posición extra cada 32, para que la escritura transpuesta de Kᵀ (paso BC
// entre hilos vecinos) caiga en bancos distintos.
__host__ __device__ constexpr int padded(int x) {
  return x + (x >> 5);
}

template <int BR, int BC, int MAXD>
__global__ void flashKernel(const float* qkv, const naive::RowInfo* rows, const TileInfo* tiles,
                            std::size_t d, std::size_t heads, std::size_t context, std::size_t hd,
                            std::size_t window, float scale, const float* keys, const float* values,
                            float* out) {
  constexpr int kRowsPerWarp = BR / kWarps;
  constexpr int kDimsPerLane = MAXD / kWarp;
  constexpr int kKeysPerLane = BC / kWarp;
  __shared__ float q_s[BR][MAXD];
  __shared__ float kt_s[padded(MAXD * BC)];
  __shared__ float v_s[BC][MAXD];
  __shared__ float p_s[BR][BC];

  const TileInfo tile = tiles[blockIdx.x];
  const std::size_t head = blockIdx.y;
  const int lane = static_cast<int>(threadIdx.x) % kWarp;
  const int warp = static_cast<int>(threadIdx.x) / kWarp;
  const std::size_t first_row = static_cast<std::size_t>(tile.first_row);
  const std::size_t tile_rows = static_cast<std::size_t>(tile.rows);
  const naive::RowInfo first = rows[first_row];
  const std::size_t slot = static_cast<std::size_t>(first.slot);
  const std::size_t p0 = static_cast<std::size_t>(first.pos);
  const std::size_t p_last = p0 + tile_rows - 1;
  const std::size_t lo = naive::firstKey(p0, window);
  const float* kbase = keys + (slot * heads + head) * context * hd;
  const float* vbase = values + (slot * heads + head) * context * hd;

  for (std::size_t idx = threadIdx.x; idx < tile_rows * hd; idx += kThreads) {
    const std::size_t ii = idx / hd, dd = idx % hd;
    q_s[ii][dd] = qkv[(first_row + ii) * 3 * d + head * hd + dd];
  }

  float o[kRowsPerWarp][kDimsPerLane];
  float m[kRowsPerWarp], l[kRowsPerWarp];
  for (int r = 0; r < kRowsPerWarp; ++r) {
    m[r] = -INFINITY;
    l[r] = 0.0f;
    for (int t = 0; t < kDimsPerLane; ++t) o[r][t] = 0.0f;
  }

  for (std::size_t k0 = (lo / BC) * BC; k0 <= p_last; k0 += BC) {
    __syncthreads();  // Q cargado (primera vuelta) y el tile anterior ya consumido
    for (std::size_t idx = threadIdx.x; idx < BC * hd; idx += kThreads) {
      const std::size_t jj = idx / hd, dd = idx % hd, k = k0 + jj;
      const bool visible = k >= lo && k <= p_last;
      kt_s[padded(static_cast<int>(dd * BC + jj))] = visible ? kbase[k * hd + dd] : 0.0f;
      v_s[jj][dd] = visible ? vbase[k * hd + dd] : 0.0f;
    }
    __syncthreads();

    for (int r = 0; r < kRowsPerWarp; ++r) {
      const std::size_t ii = static_cast<std::size_t>(warp * kRowsPerWarp + r);
      // Las condiciones de esta vuelta son iguales para todo el warp (ii y tile_max), así que los
      // shuffles de adentro los ejecutan las 32 lanes. Sin break, para que nvcc pueda desenrollar
      // los bucles de largo constante y dejar o, m y l en registros.
      if (ii >= tile_rows) continue;
      const std::size_t pos = p0 + ii;
      const std::size_t row_lo = naive::firstKey(pos, window);
      float s[kKeysPerLane];
      float tile_max = -INFINITY;
      for (int c = 0; c < kKeysPerLane; ++c) {
        const std::size_t jj = static_cast<std::size_t>(lane + kWarp * c), k = k0 + jj;
        float acc = 0.0f;
        for (std::size_t dd = 0; dd < hd; ++dd) {
          acc += q_s[ii][dd] * kt_s[padded(static_cast<int>(dd * BC + jj))];
        }
        s[c] = (k >= row_lo && k <= pos) ? acc * scale : -INFINITY;
        tile_max = fmaxf(tile_max, s[c]);
      }
      tile_max = warpMax(tile_max);
      if (tile_max == -INFINITY) continue;  // ninguna clave visible para esta fila en el tile
      const float m_new = fmaxf(m[r], tile_max);
      const float correction = expf(m[r] - m_new);  // 0 la primera vez (m = −∞)
      float p_sum = 0.0f;
      for (int c = 0; c < kKeysPerLane; ++c) {
        const float p = expf(s[c] - m_new);  // 0 para las claves enmascaradas
        p_s[ii][lane + kWarp * c] = p;
        p_sum += p;
      }
      l[r] = l[r] * correction + warpSum(p_sum);
      m[r] = m_new;
      __syncwarp();  // p_s de esta fila completo antes de leerlo
      for (int t = 0; t < kDimsPerLane; ++t) {
        const std::size_t dd = static_cast<std::size_t>(lane + kWarp * t);
        if (dd < hd) {
          float acc = o[r][t] * correction;
          for (int jj = 0; jj < BC; ++jj) acc += p_s[ii][jj] * v_s[jj][dd];
          o[r][t] = acc;
        }
      }
    }
  }

  for (int r = 0; r < kRowsPerWarp; ++r) {
    const std::size_t ii = static_cast<std::size_t>(warp * kRowsPerWarp + r);
    if (ii >= tile_rows) continue;
    const float inv_l = 1.0f / l[r];
    for (int t = 0; t < kDimsPerLane; ++t) {
      const std::size_t dd = static_cast<std::size_t>(lane + kWarp * t);
      if (dd < hd) out[(first_row + ii) * d + head * hd + dd] = o[r][t] * inv_l;
    }
  }
}

template <int BR, int BC, int MAXD>
void launchFlash(const float* qkv, const naive::RowInfo* rows, const TileInfo* tiles,
                 std::size_t num_tiles, std::size_t d, std::size_t heads, std::size_t context,
                 std::size_t hd, std::size_t window, float scale, const float* keys,
                 const float* values, float* out) {
  launch(flashKernel<BR, BC, MAXD>,
         dim3(static_cast<unsigned>(num_tiles), static_cast<unsigned>(heads)), dim3(kThreads), qkv,
         rows, tiles, d, heads, context, hd, window, scale, keys, values, out);
  TINYLLM_CHECK_LAST();
}

}  // namespace

std::vector<TileInfo> makeTiles(const std::vector<naive::GroupInfo>& groups, int br) {
  std::vector<TileInfo> tiles;
  for (const naive::GroupInfo& g : groups) {
    for (std::int32_t r = 0; r < g.rows; r += br) {
      tiles.push_back({g.start + r, std::min<std::int32_t>(br, g.rows - r)});
    }
  }
  return tiles;
}

void attention(const float* qkv, const naive::RowInfo* rows, const TileInfo* tiles,
               std::size_t num_tiles, std::size_t n, const engine::ModelConfig& cfg, float* keys,
               float* values, float* out, int br, int bc) {
  if (n == 0) return;
  const std::size_t d = static_cast<std::size_t>(cfg.d_model);
  const std::size_t heads = static_cast<std::size_t>(cfg.n_heads);
  const std::size_t context = static_cast<std::size_t>(cfg.context);
  const std::size_t hd = static_cast<std::size_t>(cfg.headDim());
  const std::size_t window = static_cast<std::size_t>(cfg.window);
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
  if ((br != 8 && br != 16) || (bc != 32 && bc != 64) || hd > 128) {
    throw std::invalid_argument("atención fusionada: br " + std::to_string(br) + ", bc " +
                                std::to_string(bc) + ", head_dim " + std::to_string(hd) +
                                " no soportados");
  }
  naive::writeKv(qkv, rows, n, cfg, keys, values);
  const auto args = [&](auto launcher) {
    launcher(qkv, rows, tiles, num_tiles, d, heads, context, hd, window, scale, keys, values, out);
  };
  if (hd > 64) {  // con head_dim 128 solo cabe bc = 32
    if (br == 8) {
      args(launchFlash<8, 32, 128>);
    } else {
      args(launchFlash<16, 32, 128>);
    }
  } else if (br == 8) {
    if (bc == 32) {
      args(launchFlash<8, 32, 64>);
    } else {
      args(launchFlash<8, 64, 64>);
    }
  } else {
    if (bc == 32) {
      args(launchFlash<16, 32, 64>);
    } else {
      args(launchFlash<16, 64, 64>);
    }
  }
}

}  // namespace tinyllm::gpu::fused
