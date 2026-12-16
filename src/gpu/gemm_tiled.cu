#include "gpu/gemm_tiled.cuh"

#include <stdexcept>
#include <string>

#include "gpu/runtime.h"

namespace tinyllm::gpu::tiled {
namespace {

template <int TILE>
__global__ void linearTiledKernel(const float* x, const float* W, const float* b, std::size_t n,
                                  std::size_t in, std::size_t out, float* y) {
  __shared__ float xs[TILE][TILE];      // xs[fila del bloque][k]
  __shared__ float ws[TILE][TILE + 1];  // ws[k][columna de salida del bloque], con relleno

  const std::size_t tx = threadIdx.x, ty = threadIdx.y;
  const std::size_t row = static_cast<std::size_t>(blockIdx.y) * TILE + ty;  // fila de x e y
  const std::size_t col = static_cast<std::size_t>(blockIdx.x) * TILE + tx;  // columna de y
  // Corner turning: el hilo (ty, tx) carga la fila ty del tile de W (columna de salida
  // blockIdx.x·TILE + ty) en la columna k0 + tx, así un warp lee posiciones contiguas.
  const std::size_t w_row = static_cast<std::size_t>(blockIdx.x) * TILE + ty;

  float acc = 0.0f;
  for (std::size_t k0 = 0; k0 < in; k0 += TILE) {
    const std::size_t k = k0 + tx;
    xs[ty][tx] = (row < n && k < in) ? x[row * in + k] : 0.0f;
    ws[tx][ty] = (w_row < out && k < in) ? W[w_row * in + k] : 0.0f;
    __syncthreads();
    for (int kk = 0; kk < TILE; ++kk) acc += xs[ty][kk] * ws[kk][tx];
    __syncthreads();
  }
  if (row < n && col < out) y[row * out + col] = b != nullptr ? acc + b[col] : acc;
}

template <int TILE>
void launchTiled(const float* x, const float* W, const float* b, std::size_t n, std::size_t in,
                 std::size_t out, float* y) {
  const dim3 grid(static_cast<unsigned>((out + TILE - 1) / TILE),
                  static_cast<unsigned>((n + TILE - 1) / TILE));
  launch(linearTiledKernel<TILE>, grid, dim3(TILE, TILE), x, W, b, n, in, out, y);
  TINYLLM_CHECK_LAST();
}

}  // namespace

void linear(const float* x, const float* W, const float* b, std::size_t n, std::size_t in,
            std::size_t out, float* y, int tile) {
  if (n * out == 0) return;
  switch (tile) {
    case 8:
      launchTiled<8>(x, W, b, n, in, out, y);
      break;
    case 16:
      launchTiled<16>(x, W, b, n, in, out, y);
      break;
    case 32:
      launchTiled<32>(x, W, b, n, in, out, y);
      break;
    default:
      throw std::invalid_argument("tile no soportado: " + std::to_string(tile));
  }
}

}  // namespace tinyllm::gpu::tiled
