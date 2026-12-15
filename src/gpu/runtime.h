#pragma once

// Capa sobre cuda_compat.h con la misma interfaz en nvcc y en emulación (ADR-0007):
//
//   DeviceBuffer<T>   memoria del dispositivo con RAII (cudaMalloc / cudaFree)
//   copyToDevice / copyToHost
//   GpuTimer          con nvcc, eventos CUDA; en emulación, steady_clock
//   NvtxRange         con nvcc, un rango NVTX (nsys lo muestra en la línea de tiempo); en
//                     emulación no hace nada
//   TINYLLM_CUDA_CHECK(llamada) y TINYLLM_CHECK_LAST()  lanzan std::runtime_error con el error,
//                     el archivo y la línea (a diferencia del CHECK del curso, que termina el
//                     programa: los tests necesitan poder atrapar el error)
//
// Solo se incluye desde archivos .cu. Un .cu se compila con nvcc (USE_CUDA=ON) o con g++ como C++
// (emulación); un .cpp siempre con g++. Si un .cpp incluyera este header en un build con CUDA,
// vería la versión emulada y mezclaría las dos en un mismo programa.

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cuda_compat.h"

#ifdef __CUDACC__
#include <nvtx3/nvToolsExt.h>
#else
#include <chrono>
#endif

namespace tinyllm::gpu {

inline const char* backendName() {
  return CUDA_BACKEND;
}

inline void check(cudaError_t err, const char* what, const char* file, int line) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("error CUDA en ") + what + " (" + file + ":" +
                             std::to_string(line) + "): " + cudaGetErrorString(err));
  }
}

#define TINYLLM_CUDA_CHECK(call) ::tinyllm::gpu::check((call), #call, __FILE__, __LINE__)
// Después de lanzar un kernel: los errores de configuración del lanzamiento solo se ven así.
#define TINYLLM_CHECK_LAST() \
  ::tinyllm::gpu::check(cudaGetLastError(), "lanzamiento de kernel", __FILE__, __LINE__)

template <typename T>
class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  explicit DeviceBuffer(std::size_t count) : count_(count) {
    if (count_ > 0) TINYLLM_CUDA_CHECK(cudaMalloc(&ptr_, count_ * sizeof(T)));
  }
  ~DeviceBuffer() { release(); }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& o) noexcept
      : ptr_(std::exchange(o.ptr_, nullptr)), count_(std::exchange(o.count_, 0)) {}
  DeviceBuffer& operator=(DeviceBuffer&& o) noexcept {
    if (this != &o) {
      release();
      ptr_ = std::exchange(o.ptr_, nullptr);
      count_ = std::exchange(o.count_, 0);
    }
    return *this;
  }

  T* data() { return ptr_; }
  const T* data() const { return ptr_; }
  std::size_t size() const { return count_; }

  // Copias completas desde y hacia el host. Lanzan std::invalid_argument si el tamaño no coincide.
  void upload(const std::vector<T>& host) {
    if (host.size() != count_) throw std::invalid_argument("upload: tamaño distinto");
    if (count_ > 0) {
      TINYLLM_CUDA_CHECK(cudaMemcpy(ptr_, host.data(), count_ * sizeof(T), cudaMemcpyHostToDevice));
    }
  }
  std::vector<T> download() const {
    std::vector<T> host(count_);
    if (count_ > 0) {
      TINYLLM_CUDA_CHECK(cudaMemcpy(host.data(), ptr_, count_ * sizeof(T), cudaMemcpyDeviceToHost));
    }
    return host;
  }
  void fillZero() {
    if (count_ > 0) TINYLLM_CUDA_CHECK(cudaMemset(ptr_, 0, count_ * sizeof(T)));
  }

 private:
  void release() noexcept {
    if (ptr_ != nullptr) cudaFree(ptr_);  // en un destructor no se lanza
    ptr_ = nullptr;
    count_ = 0;
  }

  T* ptr_ = nullptr;
  std::size_t count_ = 0;
};

template <typename T>
DeviceBuffer<T> copyToDevice(const std::vector<T>& host) {
  DeviceBuffer<T> d(host.size());
  d.upload(host);
  return d;
}

template <typename T>
std::vector<T> copyToHost(const DeviceBuffer<T>& d) {
  return d.download();
}

// Tiempo en la GPU entre start() y stop(). Con nvcc mide con eventos en el stream por defecto, que
// es lo que exige el enunciado; elapsedMs() espera a que termine el evento de stop.
class GpuTimer {
 public:
#ifdef __CUDACC__
  GpuTimer() {
    TINYLLM_CUDA_CHECK(cudaEventCreate(&start_));
    TINYLLM_CUDA_CHECK(cudaEventCreate(&stop_));
  }
  ~GpuTimer() {
    cudaEventDestroy(start_);
    cudaEventDestroy(stop_);
  }
  void start() { TINYLLM_CUDA_CHECK(cudaEventRecord(start_)); }
  void stop() { TINYLLM_CUDA_CHECK(cudaEventRecord(stop_)); }
  double elapsedMs() {
    TINYLLM_CUDA_CHECK(cudaEventSynchronize(stop_));
    float ms = 0;
    TINYLLM_CUDA_CHECK(cudaEventElapsedTime(&ms, start_, stop_));
    return ms;
  }
#else
  GpuTimer() = default;
  void start() { start_ = std::chrono::steady_clock::now(); }
  void stop() { stop_ = std::chrono::steady_clock::now(); }
  double elapsedMs() { return std::chrono::duration<double, std::milli>(stop_ - start_).count(); }
#endif
  GpuTimer(const GpuTimer&) = delete;
  GpuTimer& operator=(const GpuTimer&) = delete;

 private:
#ifdef __CUDACC__
  cudaEvent_t start_{}, stop_{};
#else
  std::chrono::steady_clock::time_point start_{}, stop_{};
#endif
};

// Rango NVTX con RAII: aparece con ese nombre en la línea de tiempo de Nsight Systems.
class NvtxRange {
 public:
#ifdef __CUDACC__
  explicit NvtxRange(const char* name) { nvtxRangePushA(name); }
  ~NvtxRange() { nvtxRangePop(); }
#else
  explicit NvtxRange(const char*) {}
#endif
  NvtxRange(const NvtxRange&) = delete;
  NvtxRange& operator=(const NvtxRange&) = delete;
};

}  // namespace tinyllm::gpu
