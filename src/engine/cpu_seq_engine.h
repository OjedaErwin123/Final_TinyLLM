#pragma once

// Backend cpu-seq: el motor en CPU con un solo hilo. Es la referencia en C++ para los demás.

#include <cstddef>
#include <utility>

#include "engine/cpu_engine.h"

namespace tinyllm::engine {

class CpuSeqEngine final : public CpuEngine {
 public:
  CpuSeqEngine(Weights weights, std::size_t slots) : CpuEngine(std::move(weights), slots, 1) {}
};

}  // namespace tinyllm::engine
