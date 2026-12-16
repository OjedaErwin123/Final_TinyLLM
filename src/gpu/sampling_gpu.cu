#include "gpu/sampling_gpu.h"

#include <cmath>
#include <stdexcept>
#include <string>

#include "gpu/runtime.h"

namespace tinyllm::gpu {
namespace {

constexpr int kThreads = 256;

// Orden de la CDF (sampler.h): logit mayor primero; ante empate, menor id.
__device__ inline bool before(float ka, std::int32_t ia, float kb, std::int32_t ib) {
  return ka > kb || (ka == kb && ia < ib);
}

// Suma (o mínimo) de un valor por hilo, en árbol sobre memoria compartida; todos los hilos reciben
// el resultado. El orden de las sumas es fijo: el resultado no depende de la planificación.
__device__ inline float blockSum(float v, float* red) {
  const int t = static_cast<int>(threadIdx.x);
  red[t] = v;
  __syncthreads();
  for (int s = kThreads / 2; s > 0; s /= 2) {
    if (t < s) red[t] += red[t + s];
    __syncthreads();
  }
  const float total = red[0];
  __syncthreads();  // nadie reescribe red antes de que todos lean
  return total;
}

__device__ inline int blockMin(int v, int* red) {
  const int t = static_cast<int>(threadIdx.x);
  red[t] = v;
  __syncthreads();
  for (int s = kThreads / 2; s > 0; s /= 2) {
    if (t < s) red[t] = red[t + s] < red[t] ? red[t + s] : red[t];
    __syncthreads();
  }
  const int m = red[0];
  __syncthreads();
  return m;
}

// Prefijo exclusivo de x[0..P) en out. Cada hilo toma un tramo contiguo de P / kThreads elementos,
// los acumula en orden y los tramos se combinan con un scan de Hillis-Steele sobre los totales.
template <int P>
__device__ void exclusiveScan(const float* x, float* out, float* red) {
  constexpr int kChunk = P / kThreads;
  const int t = static_cast<int>(threadIdx.x);
  const int lo = t * kChunk;
  float local = 0.0f;
  for (int i = lo; i < lo + kChunk; ++i) local += x[i];
  red[t] = local;
  __syncthreads();
  for (int s = 1; s < kThreads; s *= 2) {
    const float v = t >= s ? red[t - s] : 0.0f;
    __syncthreads();
    red[t] += v;
    __syncthreads();
  }
  float running = t > 0 ? red[t - 1] : 0.0f;
  for (int i = lo; i < lo + kChunk; ++i) {
    out[i] = running;
    running += x[i];
  }
  __syncthreads();
}

template <int P>
__global__ void sampleKernel(const float* logits, std::size_t n, const float* u,
                             sampling::SamplingParams params, std::int32_t* out) {
  __shared__ float key[P];  // logits ordenados; después, la acumulada
  __shared__ std::int32_t id[P];
  __shared__ float prob[P];
  __shared__ float red[kThreads];
  __shared__ int red_i[kThreads];

  const std::size_t row = blockIdx.x;
  const int t = static_cast<int>(threadIdx.x);
  const int count = static_cast<int>(n);
  const float* x = logits + row * n;

  // 1. Carga, con relleno −∞ e id máximo: el relleno queda al final del orden.
  for (int i = t; i < P; i += kThreads) {
    key[i] = i < count ? x[i] : -INFINITY;
    id[i] = i < count ? i : 0x7fffffff;
  }
  __syncthreads();

  // 2. Bitonic sort en el orden de la CDF.
  for (int k = 2; k <= P; k *= 2) {
    for (int j = k / 2; j > 0; j /= 2) {
      for (int i = t; i < P; i += kThreads) {
        const int l = i ^ j;
        if (l > i) {
          const bool up = (i & k) == 0;
          const bool swap =
              up ? before(key[l], id[l], key[i], id[i]) : before(key[i], id[i], key[l], id[l]);
          if (swap) {
            const float kt = key[i];
            key[i] = key[l];
            key[l] = kt;
            const std::int32_t it = id[i];
            id[i] = id[l];
            id[l] = it;
          }
        }
      }
      __syncthreads();
    }
  }

  if (params.greedy) {  // uniforme en el bloque: todos salen juntos
    if (t == 0) out[row] = id[0];
    return;
  }

  // 3. top-k y softmax con temperatura, restando el máximo (el primero).
  int keep = count;
  if (params.top_k > 0 && params.top_k < keep) keep = params.top_k;
  const float inv_t = 1.0f / params.temperature;
  const float max_logit = key[0] * inv_t;
  float partial = 0.0f;
  for (int i = t; i < P; i += kThreads) {
    prob[i] = i < keep ? expf(key[i] * inv_t - max_logit) : 0.0f;
    partial += prob[i];
  }
  const float sum = blockSum(partial, red);
  for (int i = t; i < P; i += kThreads) prob[i] /= sum;
  __syncthreads();

  // 4. top-p: se conserva el token i si la masa de los anteriores es < P.
  if (params.top_p < 1.0f) {
    exclusiveScan<P>(prob, key, red);
    float kept_count = 0.0f;
    for (int i = t; i < P; i += kThreads) kept_count += (i < keep && key[i] < params.top_p);
    keep = static_cast<int>(blockSum(kept_count, red));
  }

  // 5. Renormaliza los que quedan y busca el primero cuya acumulada supera u.
  partial = 0.0f;
  for (int i = t; i < P; i += kThreads) {
    if (i >= keep) prob[i] = 0.0f;
    partial += prob[i];
  }
  const float kept = blockSum(partial, red);
  for (int i = t; i < P; i += kThreads) prob[i] /= kept;
  __syncthreads();
  exclusiveScan<P>(prob, key, red);
  const float ur = u[row];
  int first = keep - 1;  // por redondeo la acumulada puede quedar apenas debajo de 1
  for (int i = t; i < keep; i += kThreads) {
    if (ur < key[i] + prob[i] && i < first) first = i;
  }
  first = blockMin(first, red_i);
  if (t == 0) out[row] = id[first];
}

template <int P>
void launchSample(const float* logits, std::size_t rows, std::size_t n, const float* u,
                  const sampling::SamplingParams& params, std::int32_t* out) {
  launch(sampleKernel<P>, dim3(static_cast<unsigned>(rows)), dim3(kThreads), logits, n, u, params,
         out);
  TINYLLM_CHECK_LAST();
}

}  // namespace

struct GpuSampler::Impl {
  DeviceBuffer<float> logits, u;
  DeviceBuffer<std::int32_t> out;
  std::size_t rows = 0, n = 0;

  void launchKernel(const sampling::SamplingParams& params) {
    sampling::validate(params);
    if (rows == 0) return;
    if (n <= 256) {
      launchSample<256>(logits.data(), rows, n, u.data(), params, out.data());
    } else if (n <= 512) {
      launchSample<512>(logits.data(), rows, n, u.data(), params, out.data());
    } else if (n <= 1024) {
      launchSample<1024>(logits.data(), rows, n, u.data(), params, out.data());
    } else {
      launchSample<2048>(logits.data(), rows, n, u.data(), params, out.data());
    }
  }
};

GpuSampler::GpuSampler() : impl_(std::make_unique<Impl>()) {}
GpuSampler::~GpuSampler() = default;

void GpuSampler::upload(const float* logits, std::size_t rows, std::size_t n, const float* u) {
  if (n == 0 || n > kMaxVocab) {
    throw std::invalid_argument("GpuSampler: vocabulario de " + std::to_string(n) +
                                " (debe estar entre 1 y " + std::to_string(kMaxVocab) + ")");
  }
  Impl& m = *impl_;
  if (m.logits.size() < rows * n) m.logits = DeviceBuffer<float>(rows * n);
  if (m.u.size() < rows) {
    m.u = DeviceBuffer<float>(rows);
    m.out = DeviceBuffer<std::int32_t>(rows);
  }
  m.rows = rows;
  m.n = n;
  if (rows == 0) return;
  TINYLLM_CUDA_CHECK(
      cudaMemcpy(m.logits.data(), logits, rows * n * sizeof(float), cudaMemcpyHostToDevice));
  TINYLLM_CUDA_CHECK(cudaMemcpy(m.u.data(), u, rows * sizeof(float), cudaMemcpyHostToDevice));
}

void GpuSampler::run(const sampling::SamplingParams& params) {
  impl_->launchKernel(params);
  TINYLLM_CUDA_CHECK(cudaDeviceSynchronize());
}

double GpuSampler::runMs(const sampling::SamplingParams& params) {
  GpuTimer timer;
  timer.start();
  impl_->launchKernel(params);
  timer.stop();
  return timer.elapsedMs();
}

std::vector<std::int32_t> GpuSampler::tokens() const {
  std::vector<std::int32_t> host(impl_->rows);
  if (impl_->rows == 0) return host;
  TINYLLM_CUDA_CHECK(cudaMemcpy(host.data(), impl_->out.data(), impl_->rows * sizeof(std::int32_t),
                                cudaMemcpyDeviceToHost));
  return host;
}

std::vector<std::int32_t> GpuSampler::sample(const float* logits, std::size_t rows, std::size_t n,
                                             const sampling::SamplingParams& params,
                                             const float* u) {
  upload(logits, rows, n, u);
  impl_->launchKernel(params);
  return tokens();  // cudaMemcpy espera al kernel
}

}  // namespace tinyllm::gpu
