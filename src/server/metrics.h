#pragma once

// Métricas del servidor: contadores atómicos que escribe el scheduler (y submit) y leen otros
// hilos: el impresor y los clientes. Cada contador es independiente: leer varios no da una foto
// atómica del conjunto, y para mostrarlos en vivo no hace falta que la dé.

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>

namespace tinyllm::server {

struct Metrics {
  std::atomic<std::int64_t> submitted{0};
  std::atomic<std::int64_t> completed{0};
  std::atomic<std::int64_t> failed{0};
  std::atomic<std::int64_t> in_flight{0};
  std::atomic<std::int64_t> tokens_generated{0};
  std::atomic<std::int64_t> decode_steps{0};
  std::atomic<std::int64_t> batch_rows{0};  // suma del tamaño del batch en cada paso de decode
};

// Llama a `line` cada `period` hasta que se destruye. La espera es temporizada sobre una variable
// de condición: el destructor la despierta y el hilo termina sin esperar a que se cumpla el
// período.
class MetricsPrinter {
 public:
  MetricsPrinter(std::function<void()> line, std::chrono::milliseconds period)
      : line_(std::move(line)), period_(period), thread_([this] { loop(); }) {}

  ~MetricsPrinter() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    wake_.notify_one();
    thread_.join();
  }

  MetricsPrinter(const MetricsPrinter&) = delete;
  MetricsPrinter& operator=(const MetricsPrinter&) = delete;

 private:
  void loop() {
    std::unique_lock<std::mutex> lock(mutex_);
    while (!wake_.wait_for(lock, period_, [&] { return stop_; })) line_();
  }

  std::function<void()> line_;
  std::chrono::milliseconds period_;
  std::mutex mutex_;
  std::condition_variable wake_;
  bool stop_ = false;
  std::thread thread_;  // último miembro: arranca cuando todo lo demás ya está construido
};

}  // namespace tinyllm::server
