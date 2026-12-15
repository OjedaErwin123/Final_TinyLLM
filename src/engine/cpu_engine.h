#pragma once

// Backend cpu-seq: el forward completo con las operaciones de cpu_ops, causal_conv y attention,
// en un solo hilo. Es la referencia en C++ para los demás backends.

#include <cstddef>
#include <cstdint>
#include <vector>

#include "engine/engine.h"
#include "engine/kv_cache.h"
#include "engine/weights.h"

namespace tinyllm::engine {

class CpuSeqEngine final : public Engine {
 public:
  CpuSeqEngine(Weights weights, std::size_t slots);

  const ModelConfig& config() const override { return weights_.config(); }
  std::size_t slots() const override { return cache_.slots(); }
  std::vector<float> forward(const std::vector<std::int32_t>& tokens) override;
  std::vector<float> prefill(std::size_t slot, const std::vector<std::int32_t>& tokens) override;
  std::vector<float> decode(const std::vector<std::size_t>& slots,
                            const std::vector<std::int32_t>& tokens) override;
  std::size_t position(std::size_t slot) const override;

 private:
  // Filas consecutivas de la entrada que pertenecen a una misma secuencia: `rows` tokens del
  // `slot`, a partir de la posición `first_pos`. Prefill es un grupo de n filas; decode, B grupos
  // de 1 fila. La convolución y la atención se hacen por grupo; lo demás, sobre todas las filas.
  struct Group {
    std::size_t slot, first_pos, rows;
  };

  // Corre todas las capas y devuelve los logits de las filas pedidas (todas, o solo la última
  // de cada grupo).
  std::vector<float> run(const std::vector<std::int32_t>& tokens, const std::vector<Group>& groups,
                         KvCache& cache, bool all_rows);
  void checkTokens(const std::vector<std::int32_t>& tokens) const;

  Weights weights_;
  KvCache cache_;
  std::vector<std::size_t> pos_;
};

}  // namespace tinyllm::engine
