// Tests de gpu/runtime.h (issue #24): los mismos en emulación (CI) y con nvcc (Colab).

#include <gtest/gtest.h>

#include <stdexcept>
#include <thread>
#include <vector>

#include "gpu/runtime.h"

namespace tinyllm::gpu {
namespace {

__global__ void addOne(float* x, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] += 1.0f;
}

TEST(GpuRuntime, BackendSegunElCompilador) {
#ifdef __CUDACC__
  EXPECT_STREQ(backendName(), "GPU (nvcc)");
#else
  EXPECT_STREQ(backendName(), "CPU emulation (threads)");
#endif
}

TEST(GpuRuntime, IdaYVueltaConUnKernel) {
  const std::vector<float> host = {1, 2, 3, 4, 5, 6, 7};
  DeviceBuffer<float> d = copyToDevice(host);
  ASSERT_EQ(d.size(), host.size());
  launch(addOne, dim3(2), dim3(4), d.data(), 7);  // 8 hilos para 7 elementos
  TINYLLM_CHECK_LAST();
  EXPECT_EQ(copyToHost(d), (std::vector<float>{2, 3, 4, 5, 6, 7, 8}));
}

TEST(GpuRuntime, BuffersVaciosMoverYLlenarConCeros) {
  DeviceBuffer<int> empty(0);
  EXPECT_EQ(empty.data(), nullptr);
  EXPECT_TRUE(empty.download().empty());

  DeviceBuffer<int> a = copyToDevice(std::vector<int>{5, 6, 7});
  const int* ptr = a.data();
  DeviceBuffer<int> b = std::move(a);
  EXPECT_EQ(b.data(), ptr);
  EXPECT_EQ(a.data(), nullptr);  // NOLINT(bugprone-use-after-move): es lo que se prueba
  EXPECT_EQ(a.size(), 0u);
  b.fillZero();
  EXPECT_EQ(b.download(), (std::vector<int>{0, 0, 0}));
  EXPECT_THROW(b.upload({1, 2}), std::invalid_argument);
}

// Un bloque de 2048 hilos no es válido (el máximo es 1024): el error se ve en cudaGetLastError.
// compute-sanitizer informa toda llamada a CUDA que falla, también esta, que es a propósito: por
// eso run_all_tests.sh excluye los tests con "ErrorIntencional" en el nombre cuando corre bajo
// el sanitizer (en la suite normal sí corren).
TEST(GpuRuntime, ErrorDeLanzamientoErrorIntencional) {
  DeviceBuffer<float> d(4);
  launch(addOne, dim3(1), dim3(2048), d.data(), 4);
  EXPECT_THROW(TINYLLM_CHECK_LAST(), std::runtime_error);
  TINYLLM_CHECK_LAST();  // el error se consume al leerlo
}

TEST(GpuRuntime, TimerYNvtx) {
  NvtxRange range("test");
  DeviceBuffer<float> d = copyToDevice(std::vector<float>(1000, 0.0f));
  GpuTimer timer;
  timer.start();
  for (int k = 0; k < 3; ++k) launch(addOne, dim3(4), dim3(256), d.data(), 1000);
  timer.stop();
  const double ms = timer.elapsedMs();
  EXPECT_GE(ms, 0.0);
  EXPECT_LT(ms, 60000.0);
  EXPECT_EQ(d.download()[999], 3.0f);
}

}  // namespace
}  // namespace tinyllm::gpu
