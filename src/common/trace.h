#pragma once

// Rangos con nombre para Nsight Systems (§6.6: tokenize, prefill, decode, sample), usables desde
// cualquier archivo .cpp. Con un build de CUDA son rangos NVTX; si no, no hacen nada. La
// implementación está en trace.cu para que este header no traiga nada de CUDA.

namespace tinyllm::trace {

class Range {
 public:
  explicit Range(const char* name);
  ~Range();
  Range(const Range&) = delete;
  Range& operator=(const Range&) = delete;
};

}  // namespace tinyllm::trace
