#pragma once

// Pool de hilos para el backend cpu-mt (ADR-0010): hilos fijos creados una vez, una cola de tareas
// con mutex + variable de condición, y parallelFor, que reparte un rango en bloques contiguos.
//
// `threads` cuenta también al hilo que llama: el pool crea threads − 1 trabajadores y el que llama
// a parallelFor procesa el último bloque en lugar de quedarse esperando. Con threads = 1 no hay
// trabajadores y parallelFor corre todo en el hilo que llama.
//
// Lo usa un solo hilo a la vez (el dueño del motor): parallelFor no es reentrante ni se puede
// llamar desde varios hilos al mismo tiempo.

#include <condition_variable>
#include <cstddef>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace tinyllm::common {

class ThreadPool {
 public:
  explicit ThreadPool(std::size_t threads);  // lanza std::invalid_argument si threads == 0
  ~ThreadPool();

  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  std::size_t threads() const { return workers_.size() + 1; }

  // Llama a fn(lo, hi) sobre min(threads, n) bloques contiguos que cubren [0, n), en paralelo, y
  // vuelve cuando terminaron todos. Si alguno lanza, relanza la primera excepción.
  void parallelFor(std::size_t n, const std::function<void(std::size_t, std::size_t)>& fn);

 private:
  void workerLoop();

  std::vector<std::thread> workers_;
  std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<std::function<void()>> tasks_;
  bool stop_ = false;
};

}  // namespace tinyllm::common
