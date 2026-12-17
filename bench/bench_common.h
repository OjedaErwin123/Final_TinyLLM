#pragma once

// Piezas comunes de bench_engine (scoreboard, §6.3) y bench_sweeps (barridos de §6.2): medición,
// variantes de backend, el CSV con el mismo esquema y los motores.
//
// El CSV: scenario,case,backend,implementation,options,model,median,min,max,unit,runs,warmup,
// threads,gpu,driver,cuda,cpu,cpu_threads,commit. scoreboard.py y los gráficos lo leen igual
// venga de donde venga.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "engine/cpu_mt_engine.h"
#include "engine/cpu_seq_engine.h"
#include "gpu/device_info.h"
#include "gpu/gpu_batch_sampler.h"
#include "gpu/gpu_engine.h"
#include "gpu/gpu_options.h"
#include "sampling/rng.h"
#include "sampling/sampler.h"

#ifndef TINYLLM_GIT_COMMIT
#define TINYLLM_GIT_COMMIT "desconocido"
#endif

namespace tinyllm::bench {

using Clock = std::chrono::steady_clock;

inline std::vector<std::string> split(const std::string& s) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  for (std::string item; std::getline(ss, item, ',');) out.push_back(item);
  return out;
}

struct Stats {
  double median, min, max;
};

// Corre setup() y fn() warmup + runs veces y mide solo fn().
inline Stats measure(int warmup, int runs, const std::function<void()>& fn,
                     const std::function<void()>& setup = nullptr) {
  std::vector<double> ms;
  for (int i = 0; i < warmup + runs; ++i) {
    if (setup) setup();
    const auto t0 = Clock::now();
    fn();
    const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    if (i >= warmup) ms.push_back(elapsed);
  }
  std::sort(ms.begin(), ms.end());
  const std::size_t n = ms.size();
  return {n % 2 ? ms[n / 2] : 0.5 * (ms[n / 2 - 1] + ms[n / 2]), ms.front(), ms.back()};
}

inline std::string cpuName() {
  std::ifstream in("/proc/cpuinfo");
  for (std::string line; std::getline(in, line);) {
    if (line.rfind("model name", 0) == 0) return line.substr(line.find(':') + 2);
  }
  return "desconocida";
}

// Lo que se mide: un backend, sus opciones de GPU y sus hilos. Da las columnas implementation,
// options y threads del CSV.
struct Variant {
  std::string backend;
  gpu::GpuOptions opts;
  std::size_t threads = 1;
  // Dónde sortea el servidor (EXP-009): "cpu" o "gpu". Solo cambia los escenarios del servidor.
  std::string sampler = "cpu";

  std::string implementation() const {
    if (backend == "-") return "-";  // filas que no son de un backend (p. ej. memoria calculada)
    if (backend == "gpu") return opts.any() || sampler == "gpu" ? "opt" : "naive";
    return backend == "cpu-mt" ? "mt" : "seq";
  }
  std::string options() const {
    if (backend != "gpu") return "-";
    if (sampler != "gpu") return opts.describe();
    return opts.any() ? opts.describe() + ",sampler=gpu" : "sampler=gpu";
  }
};

class Csv {
 public:
  explicit Csv(const std::string& path) {
    const gpu::DeviceInfo d = gpu::deviceInfo();
    meta_ = "\"" + d.name + "\"," + d.driver + "," + d.runtime + ",\"" + cpuName() + "\"," +
            std::to_string(std::thread::hardware_concurrency()) + "," + TINYLLM_GIT_COMMIT;
    std::printf("GPU %s (driver %s, CUDA %s) | CPU %s | commit %s\n", d.name.c_str(),
                d.driver.c_str(), d.runtime.c_str(), cpuName().c_str(), TINYLLM_GIT_COMMIT);
    if (!path.empty()) {
      out_.open(path);
      out_ << "scenario,case,backend,implementation,options,model,median,min,max,unit,runs,"
              "warmup,threads,gpu,driver,cuda,cpu,cpu_threads,commit\n";
    }
  }

  void add(const std::string& scenario, const std::string& c, const Variant& v,
           const std::string& model, Stats s, const std::string& unit, int runs, int warmup) {
    std::printf("  %-3s %-34s %-8s %-6s median %10.3f %-17s (min %.3f, max %.3f)\n",
                scenario.c_str(), c.c_str(), v.backend.c_str(), v.implementation().c_str(),
                s.median, unit.c_str(), s.min, s.max);
    std::fflush(stdout);
    if (out_) {
      out_ << scenario << ",\"" << c << "\"," << v.backend << ',' << v.implementation() << ",\""
           << v.options() << "\"," << model << ',' << s.median << ',' << s.min << ',' << s.max
           << ',' << unit << ',' << runs << ',' << warmup << ',' << v.threads << ',' << meta_
           << '\n';
      out_.flush();
    }
  }

 private:
  std::string meta_;
  std::ofstream out_;
};

// Escenarios del servidor (EXP-009): cada variante gpu, una vez por sampler ("cpu" o "gpu").
inline std::vector<Variant> withSamplers(const std::vector<Variant>& base,
                                         const std::vector<std::string>& samplers) {
  std::vector<Variant> out;
  for (const Variant& v : base) {
    if (v.backend != "gpu") {
      out.push_back(v);
      continue;
    }
    for (const std::string& s : samplers) {
      Variant vs = v;
      vs.sampler = s;
      out.push_back(vs);
    }
  }
  return out;
}

// nullptr para el sampler de la CPU (el que el servidor usa por defecto).
inline std::unique_ptr<sampling::BatchSampler> makeSampler(const Variant& v) {
  if (v.sampler == "gpu") return std::make_unique<gpu::GpuBatchSampler>();
  if (v.sampler != "cpu") throw std::invalid_argument("sampler desconocido: " + v.sampler);
  return nullptr;
}

inline std::unique_ptr<engine::Engine> makeEngine(const Variant& v, const engine::Weights& w,
                                                  std::size_t slots) {
  if (v.backend == "cpu-seq") return std::make_unique<engine::CpuSeqEngine>(w, slots);
  if (v.backend == "cpu-mt") return std::make_unique<engine::CpuMtEngine>(w, slots, v.threads);
  if (v.backend == "gpu") return std::make_unique<gpu::GpuEngine>(w, slots, v.opts);
  throw std::invalid_argument("backend desconocido: " + v.backend);
}

inline std::vector<std::int32_t> randomTokens(std::size_t n, std::int32_t vocab, unsigned seed) {
  std::mt19937 gen(seed);
  std::uniform_int_distribution<std::int32_t> dist(0, vocab - 1);
  std::vector<std::int32_t> t(n);
  for (auto& x : t) x = dist(gen);
  return t;
}

inline const sampling::SamplingParams kTopP{false, 1.0f, 0, 0.9f};

inline void sampleRows(const std::vector<float>& logits, std::size_t rows, std::size_t vocab,
                       std::uint64_t step) {
  volatile std::int32_t sink = 0;
  for (std::size_t b = 0; b < rows; ++b) {
    sink =
        sampling::sample(logits.data() + b * vocab, vocab, kTopP, sampling::uniform01(0, b, step));
  }
  (void)sink;
}

inline std::string readFile(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("no se pudo abrir " + path);
  std::stringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

}  // namespace tinyllm::bench
