#pragma once

// Servidor de inferencia concurrente (issue #21): patrón Active Object, adaptado de tiny_server.
//
//   clientes ──submit──► cola (mutex + cv) ──► scheduler (único hilo que toca el motor)
//                                                │  admite hasta llenar los slots libres:
//                                                │    prefill y primer token de cada uno
//                                                │  un paso de decode para todo el batch
//   future.get() ◄── promise.set_value ◄─────────┘  saca los terminados (stable_partition)
//
// Invariante de propiedad: solo el hilo scheduler usa el Engine (que no es thread-safe). Los
// clientes solo tocan la cola, los atómicos de las métricas y su future.
//
// Cada token del request con ID r se sortea con uniform01(semilla, r, paso), así que la respuesta
// es la misma que daría generation::generate con ese request_id, sin importar con cuántos otros
// requests compartió el batch ni en qué orden llegaron. Dónde se sortea es una estrategia
// (sampling::BatchSampler, EXP-009): en la CPU por defecto, o en la GPU con gpu::GpuBatchSampler,
// que da el mismo token salvo en casi-empates de la CDF (gpu/sampling_gpu.h).

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <future>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "engine/engine.h"
#include "generation/generate.h"
#include "sampling/batch_sampler.h"
#include "sampling/sampler.h"
#include "server/metrics.h"
#include "server/request_queue.h"
#include "tokenizer/tokenizer.h"

namespace tinyllm::server {

using Clock = std::chrono::steady_clock;

struct Options {
  std::size_t max_new_tokens = 50;
  sampling::SamplingParams params;
  std::uint64_t seed = 0;
};

struct Completion {
  std::uint64_t id = 0;  // request_id del generador
  std::vector<std::int32_t> prompt_tokens;
  std::vector<std::int32_t> tokens;  // solo los generados
  std::string text;                  // prompt + generado (si el servidor tiene tokenizer)
  generation::StopReason reason = generation::StopReason::kMaxNewTokens;
  double queue_ms = 0;        // de submit a la admisión
  double first_token_ms = 0;  // de submit al primer token (time to first token)
  double total_ms = 0;        // de submit a la respuesta
};

class Server {
 public:
  // El servidor no es dueño del motor, del tokenizer ni del sampler: deben vivir más que él.
  // `tokenizer` puede ser nullptr (entonces solo se aceptan prompts en tokens y Completion::text
  // queda vacío). `sampler` nullptr: sampling::CpuBatchSampler.
  Server(engine::Engine& engine, const tokenizer::Tokenizer* tokenizer,
         sampling::BatchSampler* sampler = nullptr);
  ~Server();  // apaga: termina lo encolado y lo que está en vuelo

  Server(const Server&) = delete;
  Server& operator=(const Server&) = delete;

  // Encola un request y devuelve su future. Valida en el hilo que llama y lanza
  // std::invalid_argument si el prompt está vacío, no entra en el contexto, tiene tokens fuera del
  // vocabulario, max_new_tokens es 0 o los parámetros de sampling no son válidos; std::logic_error
  // si se pasa texto sin tokenizer; std::runtime_error si el servidor ya está apagado.
  std::future<Completion> submit(const std::string& prompt, const Options& options);
  std::future<Completion> submitTokens(std::vector<std::int32_t> prompt, const Options& options);

  // Deja de aceptar requests, espera a que se completen los ya aceptados y termina el scheduler.
  // Se puede llamar más de una vez.
  void shutdown();

  const Metrics& metrics() const { return metrics_; }
  std::size_t queued() { return queue_.size(); }
  std::size_t maxBatch() const { return max_batch_; }

 private:
  struct Pending {
    std::uint64_t id = 0;
    std::vector<std::int32_t> prompt;
    Options options;
    Clock::time_point submitted;
    std::promise<Completion> done;
  };

  struct Sequence {
    std::unique_ptr<Pending> request;
    std::size_t slot = 0;
    std::vector<std::int32_t> generated;
    Clock::time_point admitted, first_token;
    bool finished = false;
    generation::StopReason reason = generation::StopReason::kMaxNewTokens;
  };

  void schedulerLoop();
  void admit(std::unique_ptr<Pending> request);
  void decodeStep();
  void push(Sequence& s, std::int32_t token);  // agrega el token y decide si terminó
  void complete(Sequence& s);
  void fail(Sequence& s, std::exception_ptr error);

  engine::Engine& engine_;
  const tokenizer::Tokenizer* tokenizer_;
  const engine::ModelConfig config_;  // copia: submit la lee desde otros hilos sin tocar el motor
  const std::size_t max_batch_;
  sampling::CpuBatchSampler cpu_sampler_;
  sampling::BatchSampler& sampler_;  // solo lo usa el hilo scheduler
  RequestQueue<Pending> queue_;
  Metrics metrics_;
  std::atomic<std::uint64_t> next_id_{0};

  // Solo los usa el hilo scheduler.
  std::vector<Sequence> active_;
  std::vector<std::size_t> free_slots_;

  std::thread scheduler_;  // último miembro: arranca con todo lo demás ya construido
};

}  // namespace tinyllm::server
