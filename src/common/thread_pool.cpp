#include "common/thread_pool.h"

#include <algorithm>
#include <exception>
#include <stdexcept>
#include <utility>

namespace tinyllm::common {

ThreadPool::ThreadPool(std::size_t threads) {
  if (threads == 0) throw std::invalid_argument("el pool necesita al menos un hilo");
  workers_.reserve(threads - 1);
  for (std::size_t i = 0; i + 1 < threads; ++i) workers_.emplace_back([this] { workerLoop(); });
}

ThreadPool::~ThreadPool() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stop_ = true;
  }
  ready_.notify_all();
  for (std::thread& t : workers_) t.join();
}

void ThreadPool::workerLoop() {
  for (;;) {
    std::function<void()> task;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      ready_.wait(lock, [&] { return stop_ || !tasks_.empty(); });
      if (tasks_.empty()) return;  // stop_ y no queda trabajo
      task = std::move(tasks_.front());
      tasks_.pop_front();
    }
    task();
  }
}

void ThreadPool::parallelFor(std::size_t n,
                             const std::function<void(std::size_t, std::size_t)>& fn) {
  if (n == 0) return;
  const std::size_t chunks = std::min(threads(), n);
  if (chunks == 1) {
    fn(0, n);
    return;
  }

  // Estado de esta llamada, en la pila del que llama. El contador se protege con el mutex del job
  // y el último trabajador avisa con el lock tomado: así el que llama no puede ver "0 pendientes"
  // y destruir el job mientras un trabajador todavía lo está tocando.
  struct Job {
    std::mutex mutex;
    std::condition_variable done;
    std::size_t pending;
    std::exception_ptr error;
  } job;
  job.pending = chunks - 1;

  const auto bounds = [n, chunks](std::size_t i) { return i * n / chunks; };
  {
    std::lock_guard<std::mutex> lock(mutex_);
    for (std::size_t i = 0; i + 1 < chunks; ++i) {
      tasks_.emplace_back([&job, &fn, lo = bounds(i), hi = bounds(i + 1)] {
        std::exception_ptr error;
        try {
          fn(lo, hi);
        } catch (...) {
          error = std::current_exception();
        }
        std::lock_guard<std::mutex> job_lock(job.mutex);
        if (error && !job.error) job.error = error;
        if (--job.pending == 0) job.done.notify_one();
      });
    }
  }
  ready_.notify_all();

  std::exception_ptr own_error;
  try {
    fn(bounds(chunks - 1), n);  // el último bloque lo hace el que llama
  } catch (...) {
    own_error = std::current_exception();
  }
  std::unique_lock<std::mutex> lock(job.mutex);
  job.done.wait(lock, [&] { return job.pending == 0; });
  if (own_error) std::rethrow_exception(own_error);
  if (job.error) std::rethrow_exception(job.error);
}

}  // namespace tinyllm::common
