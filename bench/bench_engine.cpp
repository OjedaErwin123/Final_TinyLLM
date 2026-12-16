// bench_engine: los escenarios del scoreboard (§6.3) para nuestros backends (issue #35).
//
// Cada escenario se define como en reference/bench_torch.py, para que las dos tablas se puedan
// comparar fila por fila:
//   S1  decode del modelo entrenado: ms por token con sampling top-p; batch 1; contexto 32 y 256
//   S2  decode del modelo de escala (1024 × 12): batch 1 y 16; contexto 2048
//   S3  prefill del modelo de escala: ms hasta el primer token; prompts de 512 y 2048
//   S5  sampling top-p 0,9 sobre filas de logits (vocabulario 1024); batch 1 y 64. En GPU, con los
//       logits ya en la GPU (lanzamiento y espera, como bench_torch) y aparte con las copias PCIe
//   S6  entrenamiento BPE de 768 merges sobre el corpus completo
//   S7  servidor: tokens por segundo con 16 clientes concurrentes (prompt 64, 64 tokens nuevos)
// S4 (la atención sola) mide un kernel y está en bench_attention.
//
// "Contexto c" en el decode = el caché ya tiene c − 1 posiciones y se mide el paso que escribe la
// posición c − 1, como bench_torch. Para repetirlo sin rehacer el prefill se usa Engine::rewind.
//
// Cada medición: --warmup corridas descartadas y --runs medidas; mediana, mínimo y máximo. Con GPU
// los tiempos incluyen la copia de los logits al host, que es lo que espera el que llama.
//
//   bench_engine --models DIR [--corpus C] [--backends cpu-seq,cpu-mt,gpu]
//                [--threads 2] [--runs 10] [--warmup 3] [--only S1,S2,S3,S5,S6,S7] [--csv F]
//                [--slow] [--gpu-opts "none;gemm_tiles,tile=16;gemm_tiles,tile=32,min_rows=1"]
// --gpu-opts: una corrida del backend gpu por cada configuración separada por ';' (formato de
// gpu/gpu_options.h). La columna implementation dice naive u opt y la columna options, cuáles.
// Sin --slow, S2 y S3 (modelo de escala, contexto 2048) solo corren en GPU, como bench_torch en
// CPU, que solo recibe el modelo entrenado.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <future>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "engine/cpu_mt_engine.h"
#include "engine/cpu_seq_engine.h"
#include "gpu/bpe_gpu.h"
#include "gpu/device_info.h"
#include "gpu/gpu_engine.h"
#include "gpu/gpu_options.h"
#include "gpu/sampling_gpu.h"
#include "sampling/rng.h"
#include "sampling/sampler.h"
#include "server/server.h"
#include "tokenizer/bpe_train.h"

#ifndef TINYLLM_GIT_COMMIT
#define TINYLLM_GIT_COMMIT "desconocido"
#endif

namespace {

using namespace tinyllm;
using Clock = std::chrono::steady_clock;

struct Args {
  std::string models, corpus = "data/corpus.txt", csv;
  std::vector<std::string> backends = {"cpu-seq", "cpu-mt", "gpu"};
  std::set<std::string> only = {"S1", "S2", "S3", "S5", "S6", "S7"};
  std::size_t threads = std::max(2u, std::thread::hardware_concurrency());
  int runs = 10, warmup = 3;
  // S2 y S3 en los backends de CPU: el prefill de 2048 tarda minutos por corrida.
  bool slow = false;
  // Configuraciones del backend gpu (--gpu-opts "none;gemm_tiles,tile=16"): una corrida por
  // cada una, para barrer parámetros en una sola ejecución.
  std::vector<gpu::GpuOptions> gpu_configs = {gpu::GpuOptions{}};
};

std::vector<std::string> split(const std::string& s) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  for (std::string item; std::getline(ss, item, ',');) out.push_back(item);
  return out;
}

struct Stats {
  double median, min, max;
};

// Corre setup() y fn() warmup + runs veces y mide solo fn().
Stats measure(int warmup, int runs, const std::function<void()>& fn,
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

std::string cpuName() {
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

  std::string implementation() const {
    if (backend == "gpu") return opts.any() ? "opt" : "naive";
    return backend == "cpu-mt" ? "mt" : "seq";
  }
  std::string options() const { return backend == "gpu" ? opts.describe() : "-"; }
};

class Csv {
 public:
  Csv(const std::string& path, const Args& args) : args_(args) {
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
  const Args& args_;
  std::string meta_;
  std::ofstream out_;
};

std::unique_ptr<engine::Engine> makeEngine(const Variant& v, const engine::Weights& w,
                                           std::size_t slots) {
  if (v.backend == "cpu-seq") return std::make_unique<engine::CpuSeqEngine>(w, slots);
  if (v.backend == "cpu-mt") return std::make_unique<engine::CpuMtEngine>(w, slots, v.threads);
  if (v.backend == "gpu") return std::make_unique<gpu::GpuEngine>(w, slots, v.opts);
  throw std::invalid_argument("backend desconocido: " + v.backend);
}

std::vector<std::int32_t> randomTokens(std::size_t n, std::int32_t vocab, unsigned seed) {
  std::mt19937 gen(seed);
  std::uniform_int_distribution<std::int32_t> dist(0, vocab - 1);
  std::vector<std::int32_t> t(n);
  for (auto& x : t) x = dist(gen);
  return t;
}

const sampling::SamplingParams kTopP{false, 1.0f, 0, 0.9f};

void sampleRows(const std::vector<float>& logits, std::size_t rows, std::size_t vocab,
                std::uint64_t step) {
  volatile std::int32_t sink = 0;
  for (std::size_t b = 0; b < rows; ++b) {
    sink =
        sampling::sample(logits.data() + b * vocab, vocab, kTopP, sampling::uniform01(0, b, step));
  }
  (void)sink;
}

// S1 y S2: el paso de decode en la posición context − 1, con sampling de cada fila.
void decodeScenario(const char* name, engine::Engine& e, std::size_t batch, std::size_t context,
                    const Variant& v, const std::string& model, const Args& args, Csv& csv) {
  const std::size_t vocab = static_cast<std::size_t>(e.config().vocab_size);
  context = std::min(context, static_cast<std::size_t>(e.config().context));
  std::vector<std::size_t> slots(batch);
  for (std::size_t b = 0; b < batch; ++b) {
    slots[b] = b;
    e.prefill(b, randomTokens(context - 1, e.config().vocab_size, static_cast<unsigned>(b)));
  }
  const std::vector<std::int32_t> tokens(batch, 0);
  std::uint64_t step = 0;
  const Stats s = measure(
      args.warmup, args.runs, [&] { sampleRows(e.decode(slots, tokens), batch, vocab, step++); },
      [&] {
        for (std::size_t b = 0; b < batch; ++b) e.rewind(b, context - 1);
      });
  csv.add(name, "batch " + std::to_string(batch) + ", context " + std::to_string(context), v, model,
          s, "ms/token", args.runs, args.warmup);
}

void prefillScenario(engine::Engine& e, std::size_t prompt, const Variant& v,
                     const std::string& model, const Args& args, Csv& csv) {
  prompt = std::min(prompt, static_cast<std::size_t>(e.config().context));
  const auto tokens = randomTokens(prompt, e.config().vocab_size, 7);
  const Stats s = measure(args.warmup, args.runs, [&] { e.prefill(0, tokens); });
  csv.add("S3", "prompt " + std::to_string(prompt), v, model, s, "ms to first token", args.runs,
          args.warmup);
}

void samplingScenario(std::size_t batch, const Args& args, Csv& csv) {
  const std::size_t vocab = 1024;
  std::mt19937 gen(0);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::vector<float> logits(batch * vocab);
  for (float& v : logits) v = dist(gen);
  std::uint64_t step = 0;
  const Stats s =
      measure(args.warmup, args.runs, [&] { sampleRows(logits, batch, vocab, step++); });
  const std::string c = "top-p 0.9, vocab 1024, batch " + std::to_string(batch);
  csv.add("S5", c, Variant{"cpu-seq", {}, 1}, "-", s, "ms", args.runs, args.warmup);
  if (std::find(args.backends.begin(), args.backends.end(), "gpu") == args.backends.end()) return;

  // GPU (#28): un bloque por fila. Los logits ya están en la GPU, como en bench_torch; se mide el
  // lanzamiento y la espera. Aparte, de punta a punta desde el host (logits y u de ida, tokens de
  // vuelta), que es lo que paga quien tiene los logits en la CPU.
  std::vector<float> u(batch);
  for (std::size_t b = 0; b < batch; ++b) u[b] = sampling::uniform01(0, b, 0);
  gpu::GpuSampler sampler;
  sampler.upload(logits.data(), batch, vocab, u.data());
  const Stats resident = measure(args.warmup, args.runs, [&] { sampler.run(kTopP); });
  csv.add("S5", c, Variant{"gpu", {}, 1}, "-", resident, "ms", args.runs, args.warmup);
  const Stats copies = measure(args.warmup, args.runs, [&] {
    volatile std::int32_t sink = sampler.sample(logits.data(), batch, vocab, kTopP, u.data())[0];
    (void)sink;
  });
  csv.add("S5", c + ", with PCIe copies", Variant{"gpu", {}, 1}, "-", copies, "ms", args.runs,
          args.warmup);
}

std::string readFile(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("no se pudo abrir " + path);
  std::stringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

void tokenizerScenario(const Variant& v, const Args& args, Csv& csv) {
  const std::string text = readFile(args.corpus);
  const int runs = std::min(args.runs, 3);  // como bench_torch: a lo sumo 3 corridas
  const int warmup = 1;
  const Stats s = measure(warmup, runs, [&] {
    if (v.backend == "gpu") {
      gpu::trainBpeGpu(text, 768);
    } else {
      tokenizer::trainBpe(text, 768);
    }
  });
  csv.add("S6",
          "BPE, 768 merges, " +
              std::to_string(static_cast<double>(text.size()) / 1e6).substr(0, 3) + " MB",
          v, "-", s, "ms", runs, warmup);
}

// S7: 16 hilos cliente, cada uno manda un request (prompt 64, 64 tokens nuevos) y espera su
// respuesta. Se mide desde el primer submit hasta la última respuesta; tokens/s = 16·64 / tiempo.
void servingScenario(engine::Engine& e, const Variant& v, const Args& args, Csv& csv) {
  constexpr std::size_t kClients = 16, kPrompt = 64, kNew = 64;
  server::Server srv(e, nullptr);
  server::Options opt;
  opt.max_new_tokens = kNew;
  opt.params = kTopP;
  const int runs = std::min(args.runs, 5);
  const int warmup = 1;
  const Stats s = measure(warmup, runs, [&] {
    std::vector<std::thread> clients;
    for (std::size_t c = 0; c < kClients; ++c) {
      clients.emplace_back([&, c] {
        srv.submitTokens(randomTokens(kPrompt, e.config().vocab_size, static_cast<unsigned>(c)),
                         opt)
            .get();
      });
    }
    for (auto& t : clients) t.join();
  });
  const double tokens = kClients * kNew;
  // Mayor tiempo = menos tokens/s: el mínimo y el máximo se invierten.
  csv.add("S7", "16 clients, prompt 64, 64 new tokens", v, "trained",
          {tokens / (s.median / 1e3), tokens / (s.max / 1e3), tokens / (s.min / 1e3)}, "tokens/s",
          runs, warmup);
}

}  // namespace

int main(int argc, char** argv) {
  Args args;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    const auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::invalid_argument("falta el valor de " + a);
      return argv[++i];
    };
    if (a == "--models") {
      args.models = next();
    } else if (a == "--corpus") {
      args.corpus = next();
    } else if (a == "--csv") {
      args.csv = next();
    } else if (a == "--backends") {
      args.backends = split(next());
    } else if (a == "--only") {
      const auto v = split(next());
      args.only = {v.begin(), v.end()};
    } else if (a == "--threads") {
      args.threads = std::stoul(next());
    } else if (a == "--runs") {
      args.runs = std::stoi(next());
    } else if (a == "--warmup") {
      args.warmup = std::stoi(next());
    } else if (a == "--gpu-opts") {
      args.gpu_configs.clear();
      std::stringstream ss(next());
      for (std::string spec; std::getline(ss, spec, ';');) {
        args.gpu_configs.push_back(gpu::GpuOptions::parse(spec));
      }
    } else if (a == "--slow") {
      args.slow = true;
    } else {
      std::fprintf(stderr, "opción desconocida: %s\n", a.c_str());
      return 2;
    }
  }
  try {
    Csv csv(args.csv, args);
    const bool needs_models = args.only.count("S1") || args.only.count("S2") ||
                              args.only.count("S3") || args.only.count("S7");
    if (needs_models && args.models.empty()) throw std::invalid_argument("falta --models");
    std::vector<Variant> variants;
    for (const std::string& backend : args.backends) {
      if (backend == "gpu") {
        for (const gpu::GpuOptions& o : args.gpu_configs) variants.push_back({backend, o, 1});
      } else {
        variants.push_back({backend, {}, backend == "cpu-mt" ? args.threads : 1});
      }
    }
    bool gpu_bpe_done = false;  // S6 no depende de las opciones del motor: una vez por backend
    for (const Variant& v : variants) {
      std::printf("== %s %s\n", v.backend.c_str(), v.options().c_str());
      if (args.only.count("S1") || args.only.count("S7")) {
        const auto w = engine::Weights::load(args.models + "/trained/weights.bin");
        if (args.only.count("S1")) {
          for (const std::size_t ctx : {32u, 256u}) {
            auto e = makeEngine(v, w, 1);
            decodeScenario("S1", *e, 1, ctx, v, "trained", args, csv);
          }
        }
        if (args.only.count("S7")) {
          auto e = makeEngine(v, w, 16);
          servingScenario(*e, v, args, csv);
        }
      }
      const bool scale = v.backend == "gpu" || args.slow;
      if (scale && (args.only.count("S2") || args.only.count("S3"))) {
        const auto w = engine::Weights::load(args.models + "/scale_1024x12/weights.bin");
        if (args.only.count("S3")) {
          auto e = makeEngine(v, w, 1);
          for (const std::size_t n : {512u, 2048u}) {
            prefillScenario(*e, n, v, "scale_1024x12", args, csv);
          }
        }
        if (args.only.count("S2")) {
          for (const std::size_t batch : {1u, 16u}) {
            auto e = makeEngine(v, w, batch);
            decodeScenario("S2", *e, batch, 2048, v, "scale_1024x12", args, csv);
          }
        }
      }
      if (args.only.count("S6") && v.backend == "cpu-seq") tokenizerScenario(v, args, csv);
      if (args.only.count("S6") && v.backend == "gpu" && !gpu_bpe_done) {
        tokenizerScenario(Variant{"gpu", {}, 1}, args, csv);
        gpu_bpe_done = true;
      }
    }
    if (args.only.count("S5")) {
      for (const std::size_t batch : {1u, 64u}) samplingScenario(batch, args, csv);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
