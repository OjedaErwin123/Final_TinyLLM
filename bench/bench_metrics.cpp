// bench_metrics: costo de las métricas del servidor, atómicos contra mutex (issue #23).
//
// Reproduce el patrón del servidor: un hilo escritor (el scheduler) actualiza los contadores por
// cada token generado y por cada paso de decode, mientras R hilos lectores (como el impresor) leen
// todos los contadores. Se mide el costo por token del escritor, que es lo que el scheduler paga en
// su camino crítico.
//
// Variantes:
//   atomic          server::Metrics tal como está (fetch_add con orden seq_cst)
//   atomic-relaxed  los mismos atómicos con memory_order_relaxed
//   mutex           enteros comunes protegidos por un std::mutex (escritor y lectores lo toman)
// Lectores: 0, 1 y 2, leyendo sin pausa (estrés), y 1 que lee cada 5 ms (el impresor real).
//
//   bench_metrics [--runs 10] [--tokens 2000000] [--csv salida.csv]

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "server/metrics.h"

namespace {

using Clock = std::chrono::steady_clock;
constexpr std::int64_t kBatch = 4;  // filas por paso de decode: un paso cada 4 tokens

struct AtomicSeqCst {
  tinyllm::server::Metrics m;
  void token() { m.tokens_generated.fetch_add(1); }
  void step() {
    m.decode_steps.fetch_add(1);
    m.batch_rows.fetch_add(kBatch);
  }
  std::int64_t read() {
    return m.tokens_generated.load() + m.decode_steps.load() + m.batch_rows.load() +
           m.completed.load() + m.in_flight.load();
  }
};

struct AtomicRelaxed {
  tinyllm::server::Metrics m;
  void token() { m.tokens_generated.fetch_add(1, std::memory_order_relaxed); }
  void step() {
    m.decode_steps.fetch_add(1, std::memory_order_relaxed);
    m.batch_rows.fetch_add(kBatch, std::memory_order_relaxed);
  }
  std::int64_t read() {
    constexpr auto r = std::memory_order_relaxed;
    return m.tokens_generated.load(r) + m.decode_steps.load(r) + m.batch_rows.load(r) +
           m.completed.load(r) + m.in_flight.load(r);
  }
};

struct WithMutex {
  std::mutex mu;
  std::int64_t tokens = 0, steps = 0, rows = 0, completed = 0, in_flight = 0;
  void token() {
    std::lock_guard<std::mutex> lock(mu);
    ++tokens;
  }
  void step() {
    std::lock_guard<std::mutex> lock(mu);
    ++steps;
    rows += kBatch;
  }
  std::int64_t read() {  // foto consistente de todos los campos
    std::lock_guard<std::mutex> lock(mu);
    return tokens + steps + rows + completed + in_flight;
  }
};

// Devuelve nanosegundos por token del escritor.
template <typename M>
double runOnce(std::int64_t tokens, int readers, std::chrono::milliseconds reader_period) {
  M metrics;
  std::atomic<bool> stop{false};
  std::atomic<std::int64_t> sink{0};
  std::vector<std::thread> threads;
  for (int r = 0; r < readers; ++r) {
    threads.emplace_back([&] {
      std::int64_t local = 0;
      while (!stop.load(std::memory_order_relaxed)) {
        local += metrics.read();
        if (reader_period.count() > 0) std::this_thread::sleep_for(reader_period);
      }
      sink.fetch_add(local);
    });
  }
  const auto t0 = Clock::now();
  for (std::int64_t t = 0; t < tokens; ++t) {
    metrics.token();
    if (t % kBatch == kBatch - 1) metrics.step();
  }
  const auto t1 = Clock::now();
  stop = true;
  for (std::thread& t : threads) t.join();
  if (metrics.read() < tokens) std::abort();  // que el compilador no elimine el bucle
  return std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(tokens);
}

struct Stats {
  double median, min, max;
};

Stats stats(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  const std::size_t n = v.size();
  const double med = n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
  return {med, v.front(), v.back()};
}

}  // namespace

int main(int argc, char** argv) {
  int runs = 10;
  std::int64_t tokens = 2'000'000;
  std::string csv;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--runs" && i + 1 < argc) {
      runs = std::atoi(argv[++i]);
    } else if (a == "--tokens" && i + 1 < argc) {
      tokens = std::atoll(argv[++i]);
    } else if (a == "--csv" && i + 1 < argc) {
      csv = argv[++i];
    } else {
      std::fprintf(stderr, "uso: bench_metrics [--runs N] [--tokens N] [--csv archivo]\n");
      return 2;
    }
  }

  struct Scenario {
    const char* name;
    int readers;
    int period_ms;
  };
  const Scenario scenarios[] = {
      {"0 lectores", 0, 0},
      {"1 lector cada 5 ms", 1, 5},
      {"1 lector sin pausa", 1, 0},
      {"2 lectores sin pausa", 2, 0},
  };
  struct Variant {
    const char* name;
    double (*fn)(std::int64_t, int, std::chrono::milliseconds);
  };
  const Variant variants[] = {
      {"atomic", runOnce<AtomicSeqCst>},
      {"atomic-relaxed", runOnce<AtomicRelaxed>},
      {"mutex", runOnce<WithMutex>},
  };

  std::ofstream out;
  if (!csv.empty()) {
    out.open(csv);
    out << "variante,escenario,lectores,periodo_ms,tokens,corridas,mediana_ns,min_ns,max_ns\n";
  }
  std::printf(
      "hilos de hardware: %u; %lld tokens por corrida; %d corridas tras 1 de calentamiento\n",
      std::thread::hardware_concurrency(), static_cast<long long>(tokens), runs);
  std::printf("%-15s %-22s %12s %12s %12s\n", "variante", "escenario", "mediana ns", "mín", "máx");
  for (const Scenario& s : scenarios) {
    for (const Variant& v : variants) {
      v.fn(tokens / 10, s.readers, std::chrono::milliseconds(s.period_ms));  // calentamiento
      std::vector<double> ns;
      for (int r = 0; r < runs; ++r) {
        ns.push_back(v.fn(tokens, s.readers, std::chrono::milliseconds(s.period_ms)));
      }
      const Stats st = stats(ns);
      std::printf("%-15s %-22s %12.2f %12.2f %12.2f\n", v.name, s.name, st.median, st.min, st.max);
      if (out) {
        out << v.name << ',' << s.name << ',' << s.readers << ',' << s.period_ms << ',' << tokens
            << ',' << runs << ',' << st.median << ',' << st.min << ',' << st.max << '\n';
      }
    }
  }
  return 0;
}
