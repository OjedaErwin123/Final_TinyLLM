#pragma once

// Backend cpu-mt (ADR-0010): el motor en CPU con un pool de `threads` hilos, contando al que
// llama. Da los mismos resultados que cpu-seq bit a bit (ver cpu_engine.h).

#include <cstddef>
#include <utility>

#include "engine/cpu_engine.h"

namespace tinyllm::engine {

class CpuMtEngine final : public CpuEngine {
 public:
  CpuMtEngine(Weights weights, std::size_t slots, std::size_t threads)
      : CpuEngine(std::move(weights), slots, threads) {}
};

}  // namespace tinyllm::engine
