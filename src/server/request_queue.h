#pragma once

// Cola de requests entre los hilos clientes y el scheduler (como RequestQueue de tiny_server).
// Mutex + variable de condición; cerrarla despierta al scheduler para que termine.

#include <condition_variable>
#include <cstddef>
#include <deque>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace tinyllm::server {

template <typename T>
class RequestQueue {
 public:
  // Lanza std::runtime_error si la cola ya está cerrada.
  void push(std::unique_ptr<T> item) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (closed_) throw std::runtime_error("el servidor está apagado");
      items_.push_back(std::move(item));
    }
    ready_.notify_one();
  }

  // Saca hasta `max_count` elementos. Con `wait_for_work`, primero espera a que haya alguno o a que
  // la cola se cierre (el scheduler espera así cuando no tiene nada en vuelo).
  std::vector<std::unique_ptr<T>> take(std::size_t max_count, bool wait_for_work) {
    std::unique_lock<std::mutex> lock(mutex_);
    if (wait_for_work) ready_.wait(lock, [&] { return !items_.empty() || closed_; });
    std::vector<std::unique_ptr<T>> taken;
    while (!items_.empty() && taken.size() < max_count) {
      taken.push_back(std::move(items_.front()));
      items_.pop_front();
    }
    return taken;
  }

  void close() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      closed_ = true;
    }
    ready_.notify_all();
  }

  bool closedAndEmpty() {
    std::lock_guard<std::mutex> lock(mutex_);
    return closed_ && items_.empty();
  }

  std::size_t size() {
    std::lock_guard<std::mutex> lock(mutex_);
    return items_.size();
  }

 private:
  std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<std::unique_ptr<T>> items_;
  bool closed_ = false;
};

}  // namespace tinyllm::server
