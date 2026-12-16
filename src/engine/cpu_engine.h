#pragma once

// Motor en CPU: el forward completo con las operaciones de cpu_ops, causal_conv y attention.
//
// Con 1 hilo es el backend cpu-seq, la referencia en C++ para los demás. Con más hilos es cpu-mt
// (ADR-0010): un pool reparte las columnas de salida de los lineales (también el un-embedding),
// las cabezas de la atención y los elementos de GELU, que son casi todo el cómputo. Cada salida se
// calcula con las mismas operaciones en el mismo orden que con 1 hilo, así que cpu-mt da
// resultados idénticos bit a bit. El embedding, LayerNorm, la convolución y los residuales siguen
// en serie: son O(n·d), frente al O(n·d²) de los lineales.
//
// Los backends concretos son CpuSeqEngine (cpu_seq_engine.h) y CpuMtEngine (cpu_mt_engine.h).

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "common/thread_pool.h"

#include "engine/engine.h"
#include "engine/kv_cache.h"
#include "engine/weights.h"

namespace tinyllm::engine {

class CpuEngine : public Engine {
 public:
  // threads = 1: sin pool, todo en el hilo que llama.
  CpuEngine(Weights weights, std::size_t slots, std::size_t threads);

  std::size_t threads() const { return pool_ ? pool_->threads() : 1; }

  const ModelConfig& config() const override { return weights_.config(); }
  std::size_t slots() const override { return cache_.slots(); }
  std::vector<float> forward(const std::vector<std::int32_t>& tokens) override;
  std::vector<float> prefill(std::size_t slot, const std::vector<std::int32_t>& tokens) override;
  std::vector<float> decode(const std::vector<std::size_t>& slots,
                            const std::vector<std::int32_t>& tokens) override;
  std::size_t position(std::size_t slot) const override;
  void rewind(std::size_t slot, std::size_t pos) override;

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
  void linear(const float* x, const float* W, const float* b, std::size_t n, std::size_t in,
              std::size_t out, float* y);
  void parallelFor(std::size_t n, const std::function<void(std::size_t, std::size_t)>& fn);

  Weights weights_;
  KvCache cache_;
  std::vector<std::size_t> pos_;
  std::unique_ptr<common::ThreadPool> pool_;  // nullptr con 1 hilo
};

}  // namespace tinyllm::engine
