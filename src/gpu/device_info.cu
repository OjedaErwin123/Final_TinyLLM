#include "gpu/device_info.h"
#include "gpu/runtime.h"

namespace tinyllm::gpu {
#ifdef __CUDACC__
namespace {

std::string version(int v) {
  return std::to_string(v / 1000) + "." + std::to_string(v % 1000 / 10);
}

}  // namespace
#endif

DeviceInfo deviceInfo() {
  DeviceInfo info;
#ifdef __CUDACC__
  cudaDeviceProp prop{};
  TINYLLM_CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  info.name = prop.name;
  info.sm_count = prop.multiProcessorCount;
  info.memory_gb = static_cast<double>(prop.totalGlobalMem) / 1e9;
  int driver = 0, runtime = 0;
  TINYLLM_CUDA_CHECK(cudaDriverGetVersion(&driver));
  TINYLLM_CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
  info.driver = version(driver);
  info.runtime = version(runtime);
#else
  info.name = backendName();
#endif
  return info;
}

}  // namespace tinyllm::gpu
