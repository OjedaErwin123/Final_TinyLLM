#include "gpu/bpe_gpu.h"

#include <algorithm>
#include <stdexcept>

#include "gpu/runtime.h"
#include "tokenizer/bpe_count.h"
#include "tokenizer/bpe_merge.h"
#include "tokenizer/pretokenize.h"

namespace tinyllm::gpu {
namespace {

using tokenizer::kByteVocab;
using tokenizer::kPairSpace;
using u64 = unsigned long long;  // el tipo de atomicMin de 64 bits

constexpr unsigned kBlock = 128;
constexpr unsigned kScanBlock = 256;
constexpr u64 kNone = ~0ull;  // "sin candidato": mayor que cualquier candidato empaquetado

// Bloques del argmax sobre las 2²⁰ claves (grid-stride: el resultado no depende de este número).
// En la GPU, 4 por SM de una T4; en emulación, cada hilo es un std::thread y conviene usar pocos.
#ifdef __CUDACC__
constexpr unsigned kArgmaxBlocks = 160;
#else
constexpr unsigned kArgmaxBlocks = 8;
#endif

// Bloques para recorrer `count` elementos con un bucle grid-stride. El tope no cambia el resultado
// (cada hilo procesa varias posiciones) y evita lanzar millones de hilos en emulación.
unsigned strideBlocks(std::size_t count) {
  return static_cast<unsigned>(std::min<std::size_t>((count + kBlock - 1) / kBlock, 1024));
}

#define GRID_STRIDE(i, count)                                                           \
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; \
       i < (count); i += static_cast<std::size_t>(gridDim.x) * blockDim.x)

__global__ void boundariesKernel(const std::uint8_t* bytes, std::size_t n, std::uint8_t* limite) {
  GRID_STRIDE(i, n) {
    limite[i] = tokenizer::boundaryBefore(bytes, n, i) ? 1 : 0;
  }
}

__global__ void bytesToTokensKernel(const std::uint8_t* bytes, std::size_t n,
                                    std::uint16_t* tokens) {
  GRID_STRIDE(i, n) {
    tokens[i] = bytes[i];
  }
}

// Histograma de pares: cada posición i con limite[i+1] == 0 suma 1 a la clave de (t[i], t[i+1]).
__global__ void countKernel(const std::uint16_t* tokens, const std::uint8_t* limite, std::size_t n,
                            unsigned* hist) {
  GRID_STRIDE(i, n) {
    if (i + 1 < n && limite[i + 1] == 0) {
      atomicAdd(&hist[tokenizer::pairKey(tokens[i], tokens[i + 1])], 1u);
    }
  }
}

// Mejor par: cada hilo reduce sus claves, el bloque reduce en memoria compartida y un solo hilo
// por bloque hace el atomicMin global. Menor empaquetado = mayor cuenta y, si empatan, menor clave.
__global__ void argmaxKernel(const unsigned* hist, u64* best) {
  __shared__ u64 partial[kBlock];
  u64 mine = kNone;
  GRID_STRIDE(k, kPairSpace) {
    if (hist[k] > 0) {
      const u64 c =
          static_cast<u64>(tokenizer::packCandidate(hist[k], static_cast<std::uint32_t>(k)));
      mine = c < mine ? c : mine;
    }
  }
  partial[threadIdx.x] = mine;
  __syncthreads();
  for (unsigned off = blockDim.x / 2; off > 0; off >>= 1) {
    if (threadIdx.x < off && partial[threadIdx.x + off] < partial[threadIdx.x]) {
      partial[threadIdx.x] = partial[threadIdx.x + off];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0 && partial[0] != kNone) atomicMin(best, partial[0]);
}

// Fases 1 y 2 del merge: ¿empieza un par fusionado en i? ¿sobrevive el token i?
__global__ void selectKernel(const std::uint16_t* tokens, const std::uint8_t* limite, std::size_t n,
                             std::uint32_t a, std::uint32_t b, std::uint8_t* selected) {
  GRID_STRIDE(i, n) {
    selected[i] = tokenizer::selectedAt(tokens, limite, n, i, a, b) ? 1 : 0;
  }
}

__global__ void keepKernel(const std::uint8_t* selected, std::size_t n, std::uint8_t* keep) {
  GRID_STRIDE(i, n) {
    keep[i] = (i > 0 && selected[i - 1]) ? 0 : 1;
  }
}

// Scan exclusivo por bloque (Hillis-Steele en memoria compartida) y la suma de cada bloque.
template <typename T>
__global__ void blockScanKernel(const T* in, std::size_t n, std::uint32_t* out,
                                std::uint32_t* block_sums) {
  __shared__ std::uint32_t s[kScanBlock];
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::uint32_t v = i < n ? static_cast<std::uint32_t>(in[i]) : 0u;
  s[threadIdx.x] = v;
  __syncthreads();
  for (unsigned off = 1; off < blockDim.x; off <<= 1) {
    const std::uint32_t add = threadIdx.x >= off ? s[threadIdx.x - off] : 0u;
    __syncthreads();
    s[threadIdx.x] += add;
    __syncthreads();
  }
  if (i < n) out[i] = s[threadIdx.x] - v;  // de inclusivo a exclusivo
  if (threadIdx.x == blockDim.x - 1) block_sums[blockIdx.x] = s[threadIdx.x];
}

__global__ void addOffsetsKernel(std::uint32_t* out, std::size_t n, const std::uint32_t* offsets) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] += offsets[blockIdx.x];
}

// Scan exclusivo de n elementos: por bloques, luego (recursivo) el scan de las sumas de los
// bloques, y se suma a cada bloque lo de los anteriores.
template <typename T>
void exclusiveScan(const T* in, std::size_t n, std::uint32_t* out) {
  const unsigned blocks = static_cast<unsigned>((n + kScanBlock - 1) / kScanBlock);
  DeviceBuffer<std::uint32_t> sums(blocks);
  launch(blockScanKernel<T>, dim3(blocks), dim3(kScanBlock), in, n, out, sums.data());
  TINYLLM_CHECK_LAST();
  if (blocks > 1) {
    DeviceBuffer<std::uint32_t> offsets(blocks);
    exclusiveScan<std::uint32_t>(sums.data(), blocks, offsets.data());
    launch(addOffsetsKernel, dim3(blocks), dim3(kScanBlock), out, n,
           static_cast<const std::uint32_t*>(offsets.data()));
    TINYLLM_CHECK_LAST();
  }
}

// Fase 4: cada sobreviviente va a pos[i]; el fusionado es newId y conserva el límite de su
// primera mitad.
__global__ void scatterKernel(const std::uint16_t* tokens, const std::uint8_t* limite,
                              const std::uint8_t* selected, const std::uint8_t* keep,
                              const std::uint32_t* pos, std::size_t n, std::uint16_t newId,
                              std::uint16_t* out_tokens, std::uint8_t* out_limite) {
  GRID_STRIDE(i, n) {
    if (keep[i]) {
      out_tokens[pos[i]] = selected[i] ? newId : tokens[i];
      out_limite[pos[i]] = limite[i];
    }
  }
}

// La secuencia en la GPU: tokens y límites, con buffers dobles para el scatter.
class DeviceSequence {
 public:
  explicit DeviceSequence(std::string_view text)
      : n_(text.size()),
        tokens_(n_),
        limite_(n_),
        out_tokens_(n_),
        out_limite_(n_),
        selected_(n_),
        keep_(n_),
        pos_(n_) {
    const std::vector<std::uint8_t> host(text.begin(), text.end());
    DeviceBuffer<std::uint8_t> bytes = copyToDevice(host);
    if (n_ == 0) return;
    launch(boundariesKernel, dim3(strideBlocks(n_)), dim3(kBlock),
           static_cast<const std::uint8_t*>(bytes.data()), n_, limite_.data());
    TINYLLM_CHECK_LAST();
    launch(bytesToTokensKernel, dim3(strideBlocks(n_)), dim3(kBlock),
           static_cast<const std::uint8_t*>(bytes.data()), n_, tokens_.data());
    TINYLLM_CHECK_LAST();
  }

  std::size_t size() const { return n_; }
  const std::uint16_t* tokens() const { return tokens_.data(); }
  const std::uint8_t* limite() const { return limite_.data(); }

  // Aplica el merge (a, b) → newId y devuelve cuántos pares se fusionaron.
  std::size_t merge(std::uint32_t a, std::uint32_t b, std::uint16_t newId) {
    if (n_ == 0) return 0;
    const dim3 grid(strideBlocks(n_)), block(kBlock);
    launch(selectKernel, grid, block, tokens(), limite(), n_, a, b, selected_.data());
    TINYLLM_CHECK_LAST();
    launch(keepKernel, grid, block, static_cast<const std::uint8_t*>(selected_.data()), n_,
           keep_.data());
    TINYLLM_CHECK_LAST();
    exclusiveScan<std::uint8_t>(keep_.data(), n_, pos_.data());
    launch(scatterKernel, grid, block, tokens(), limite(),
           static_cast<const std::uint8_t*>(selected_.data()),
           static_cast<const std::uint8_t*>(keep_.data()),
           static_cast<const std::uint32_t*>(pos_.data()), n_, newId, out_tokens_.data(),
           out_limite_.data());
    TINYLLM_CHECK_LAST();

    // Largo nuevo = pos[n−1] + keep[n−1]: los dos últimos valores, 5 bytes.
    std::uint32_t last_pos = 0;
    std::uint8_t last_keep = 0;
    TINYLLM_CUDA_CHECK(
        cudaMemcpy(&last_pos, pos_.data() + (n_ - 1), sizeof last_pos, cudaMemcpyDeviceToHost));
    TINYLLM_CUDA_CHECK(
        cudaMemcpy(&last_keep, keep_.data() + (n_ - 1), sizeof last_keep, cudaMemcpyDeviceToHost));
    const std::size_t new_size = static_cast<std::size_t>(last_pos) + last_keep;
    std::swap(tokens_, out_tokens_);
    std::swap(limite_, out_limite_);
    const std::size_t merged = n_ - new_size;
    n_ = new_size;
    return merged;
  }

  std::vector<std::uint16_t> download() const {
    std::vector<std::uint16_t> out(n_);
    if (n_ > 0) {
      TINYLLM_CUDA_CHECK(cudaMemcpy(out.data(), tokens_.data(), n_ * sizeof(std::uint16_t),
                                    cudaMemcpyDeviceToHost));
    }
    return out;
  }

 private:
  std::size_t n_;  // largo actual (los buffers conservan el tamaño inicial)
  DeviceBuffer<std::uint16_t> tokens_;
  DeviceBuffer<std::uint8_t> limite_;
  DeviceBuffer<std::uint16_t> out_tokens_;
  DeviceBuffer<std::uint8_t> out_limite_;
  DeviceBuffer<std::uint8_t> selected_, keep_;
  DeviceBuffer<std::uint32_t> pos_;
};

}  // namespace

tokenizer::TrainResult trainBpeGpu(std::string_view text, std::size_t numMerges) {
  if (kByteVocab + numMerges > tokenizer::kMaxVocab) {
    throw std::invalid_argument("demasiados merges: el vocabulario no puede pasar de 1024");
  }
  NvtxRange range("bpe_train");
  tokenizer::TrainResult result;
  DeviceSequence seq(text);
  DeviceBuffer<unsigned> hist(kPairSpace);
  DeviceBuffer<u64> best(1);
  const dim3 block(kBlock);

  for (std::size_t rank = 0; rank < numMerges; ++rank) {
    hist.fillZero();
    if (seq.size() > 1) {
      launch(countKernel, dim3(strideBlocks(seq.size())), block, seq.tokens(), seq.limite(),
             seq.size(), hist.data());
      TINYLLM_CHECK_LAST();
    }
    best.upload({kNone});
    launch(argmaxKernel, dim3(kArgmaxBlocks), block, static_cast<const unsigned*>(hist.data()),
           best.data());
    TINYLLM_CHECK_LAST();
    const u64 packed = best.download()[0];
    if (packed == kNone) break;
    const std::uint32_t count = tokenizer::unpackCount(packed);
    if (count < 2) break;  // como la CPU: ya no hay nada que valga la pena fusionar

    const std::uint32_t key = tokenizer::unpackKey(packed);
    const tokenizer::Merge merge{static_cast<std::uint16_t>(tokenizer::keyLeft(key)),
                                 static_cast<std::uint16_t>(tokenizer::keyRight(key))};
    const auto newId = static_cast<std::uint16_t>(kByteVocab + rank);
    const std::size_t merged = seq.merge(merge.left, merge.right, newId);
    result.merges.push_back(merge);
    result.steps.push_back({merge, count, merged, seq.size()});
  }
  result.tokens = seq.download();
  return result;
}

std::vector<std::uint16_t> encodeGpu(std::string_view text,
                                     const std::vector<tokenizer::Merge>& merges) {
  NvtxRange range("tokenize");
  DeviceSequence seq(text);
  for (std::size_t r = 0; r < merges.size(); ++r) {
    seq.merge(merges[r].left, merges[r].right, static_cast<std::uint16_t>(kByteVocab + r));
  }
  return seq.download();
}

}  // namespace tinyllm::gpu
