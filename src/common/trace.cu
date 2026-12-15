#include "common/trace.h"
#include "gpu/runtime.h"

namespace tinyllm::trace {

#ifdef __CUDACC__
Range::Range(const char* name) {
  nvtxRangePushA(name);
}
Range::~Range() {
  nvtxRangePop();
}
#else
Range::Range(const char*) {}
Range::~Range() {}
#endif

}  // namespace tinyllm::trace
