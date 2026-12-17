// bench_sweeps: los barridos del motor y del servidor de §6.2 (issue #36).
//
//   prefill      §6.2.2  tiempo al primer token con prompts de 32, 128, 512 y 2048 tokens (los que
//                        entran en el contexto de cada modelo, y el contexto mismo si es menor),
//                        para el modelo entrenado y las seis configuraciones de escala.
//   decode       §6.2.3  ms por token según el contexto (32 … 2048), con KV cache (un paso de
//                        decode en la posición c − 1, como S1/S2) y sin él (recalcular los c tokens
//                        con un prefill: lo que costaría cada token sin caché), sin ventana
//                        (scale_1024x12) y con ventana de 512 y 128. Incluye el sampling de la
//                        fila.
//   batching     §6.2.4  tokens/s del servidor con 1, 4, 16 y 64 slots (max_batch) y 64 clientes
//                        (prompt 64, 64 tokens nuevos), con el modelo entrenado; y la memoria del
//                        KV cache con esos slots, calculada con el layout del caché (scenario
//                        kv_memory, en MiB) para el modelo entrenado y para scale_1024x12.
//   tokenizer    §6.2.5  entrenamiento BPE de 256, 512 y 768 merges sobre el corpus completo y
//                        encode del corpus completo con los merges de --tokenizer, en cpu-seq y
//                        GPU. No hay CPU-mt del tokenizer (limitación del informe). Hugging Face
//                        tokenizers, la referencia, lo mide python/hf_tokenizer_bench.py.
//   threads      #34     el motor CPU-mt con 1, 2, 4 y 8 hilos (--thread-counts) contra cpu-seq:
//                        prefill de 256 y un paso de decode con contexto 256 del modelo entrenado,
//                        y prefill de 128 de scale_512x12. El caso dice los hilos ("…, 4
//                        threads"), así cada cantidad es una fila. No entra en el --only por
//                        defecto.
//   concurrency  §6.2.6  tokens/s y latencia por request (p50 y p95 del total y del primer token)
//                        con 1, 4 y 16 hilos cliente, cada uno con 4 requests seguidos, contra un
//                        servidor de 16 slots. El costo de las métricas con atómicos o mutex lo
//                        mide bench_metrics.
//
// GPU con las opciones de --gpu-opts (por defecto el atajo opt). En CPU (cpu-seq y cpu-mt) solo los
// modelos de --cpu-models y hasta --cpu-max-tokens tokens: un prefill de 2048 en cpu-seq con el
// modelo de escala tarda minutos por corrida. Mediana de --runs después de --warmup; si una corrida
// tarda más de 1 s, se hacen 3 después de 1 (la columna runs lo dice).
//
//   bench_sweeps --models DIR [--only prefill,decode,batching,tokenizer,concurrency,threads]
//                [--backends cpu-seq,cpu-mt,gpu] [--threads 2] [--gpu-opts opt] [--samplers
//                cpu,gpu]
//                [--cpu-models trained,scale_512x12] [--cpu-max-tokens 512]
//                [--corpus data/corpus.txt] [--tokenizer data/tokenizer.txt]
//                [--thread-counts 1,2,4,8] [--runs 10] [--warmup 3] [--csv F]

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "bench_common.h"
#include "engine/kv_cache.h"
#include "gpu/bpe_gpu.h"
#include "server/server.h"
#include "server/workload.h"
#include "tokenizer/bpe_train.h"
#include "tokenizer/tokenizer.h"

namespace {

using namespace tinyllm;
using server::percentile;
using namespace tinyllm::bench;

struct Args {
  std::string models, csv;
  std::string corpus = "data/corpus.txt", tokenizer = "data/tokenizer.txt";
  std::set<std::string> only = {"prefill", "decode", "batching", "tokenizer", "concurrency"};
  std::vector<std::string> backends = {"cpu-seq", "cpu-mt", "gpu"};
  std::size_t threads = 2;
  std::vector<gpu::GpuOptions> gpu_configs = {gpu::GpuOptions::parse("opt")};
  std::vector<std::string> samplers = {"cpu"};  // batching y concurrency con gpu (EXP-009)
  std::vector<std::size_t> thread_counts = {1, 2, 4, 8};  // escenario threads (#34)
  std::set<std::string> cpu_models = {"trained", "scale_512x12"};
  std::size_t cpu_max_tokens = 512;
  int runs = 10, warmup = 3;
};

const std::vector<std::string> kScaleModels = {"scale_512x12",       "scale_768x12",
                                               "scale_1024x6",       "scale_1024x12",
                                               "scale_1024x12_w128", "scale_1024x12_w512"};

constexpr double kSlowMs = 1000.0;
constexpr int kSlowRuns = 3;

struct Measured {
  Stats stats;
  int runs, warmup;
};

// Como measure(), pero si la primera corrida tarda más de kSlowMs se hacen kSlowRuns después de
// esa sola de calentamiento.
Measured measureAdaptive(const Args& a, const std::function<void()>& fn,
                         const std::function<void()>& setup = nullptr) {
  if (setup) setup();
  const auto t0 = Clock::now();
  fn();
  const double first = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  const bool slow = first > kSlowMs;
  const int warmup = slow ? 1 : a.warmup, runs = slow ? kSlowRuns : a.runs;
  return {measure(warmup - 1, runs, fn, setup), runs, warmup};
}

std::vector<Variant> variantsFor(const Args& a, const std::string& model) {
  std::vector<Variant> out;
  for (const std::string& b : a.backends) {
    if (b == "gpu") {
      for (const gpu::GpuOptions& o : a.gpu_configs) out.push_back({b, o, 1});
    } else if (a.cpu_models.count(model)) {
      out.push_back({b, {}, b == "cpu-mt" ? a.threads : 1});
    }
  }
  return out;
}

bool tooLongForCpu(const Args& a, const Variant& v, std::size_t tokens) {
  return v.backend != "gpu" && tokens > a.cpu_max_tokens;
}

engine::Weights loadModel(const Args& a, const std::string& name) {
  return engine::Weights::load(a.models + "/" + name + "/weights.bin");
}

// §6.2.2: tiempo al primer token. El prefill del slot 0 empieza siempre en la posición 0.
void prefillSweep(const Args& a, Csv& csv) {
  std::vector<std::string> models = {"trained"};
  models.insert(models.end(), kScaleModels.begin(), kScaleModels.end());
  for (const std::string& name : models) {
    const engine::Weights w = loadModel(a, name);
    const std::size_t ctx = static_cast<std::size_t>(w.config().context);
    std::vector<std::size_t> prompts;
    for (const std::size_t p : {32u, 128u, 512u, 2048u}) {
      if (p <= ctx) prompts.push_back(p);
    }
    if (ctx < 2048 && std::find(prompts.begin(), prompts.end(), ctx) == prompts.end()) {
      prompts.push_back(ctx);  // el entrenado llega hasta su contexto de 256
    }
    for (const Variant& v : variantsFor(a, name)) {
      std::printf("== prefill %s %s %s\n", name.c_str(), v.backend.c_str(), v.options().c_str());
      auto e = makeEngine(v, w, 1);
      for (const std::size_t p : prompts) {
        if (tooLongForCpu(a, v, p)) continue;
        const auto tokens = randomTokens(p, w.config().vocab_size, 7);
        const Measured m = measureAdaptive(a, [&] { e->prefill(0, tokens); });
        csv.add("prefill", "prompt " + std::to_string(p), v, name, m.stats, "ms to first token",
                m.runs, m.warmup);
      }
    }
  }
}

// §6.2.3: ms por token según el contexto, con y sin KV cache.
void decodeSweep(const Args& a, Csv& csv) {
  for (const char* name :
       {"trained", "scale_1024x12", "scale_1024x12_w512", "scale_1024x12_w128"}) {
    const engine::Weights w = loadModel(a, name);
    const std::size_t ctx = static_cast<std::size_t>(w.config().context);
    const std::size_t vocab = static_cast<std::size_t>(w.config().vocab_size);
    for (const Variant& v : variantsFor(a, name)) {
      std::printf("== decode %s %s %s\n", name, v.backend.c_str(), v.options().c_str());
      auto e = makeEngine(v, w, 1);
      for (std::size_t c = 32; c <= ctx; c *= 2) {
        if (tooLongForCpu(a, v, c)) continue;
        // Con caché: el caché ya tiene c − 1 posiciones; se mide el paso que escribe la c − 1.
        e->prefill(0, randomTokens(c - 1, w.config().vocab_size, 3));
        std::uint64_t step = 0;
        const Measured cached = measureAdaptive(
            a, [&] { sampleRows(e->decode({0}, {0}), 1, vocab, step++); },
            [&] { e->rewind(0, c - 1); });
        csv.add("decode", "context " + std::to_string(c) + ", kv cache", v, name, cached.stats,
                "ms/token", cached.runs, cached.warmup);
        // Sin caché: cada token nuevo recalcula los c tokens desde la posición 0.
        const auto all = randomTokens(c, w.config().vocab_size, 3);
        const Measured fresh =
            measureAdaptive(a, [&] { sampleRows(e->prefill(0, all), 1, vocab, step++); });
        csv.add("decode", "context " + std::to_string(c) + ", no cache", v, name, fresh.stats,
                "ms/token", fresh.runs, fresh.warmup);
      }
    }
  }
}

// Bytes del KV cache con este layout: K y V [capa][slot][cabeza][pos][head_dim] y la historia de
// la convolución [capa][slot][w − 1][d]. Es lo que reservan KvCache y DeviceKvCache.
double kvMiB(const engine::ModelConfig& c, std::size_t slots) {
  const double L = c.n_layers, S = static_cast<double>(slots), d = c.d_model;
  const double floats = 2.0 * L * S * c.context * d + L * S * (c.conv_width - 1) * d;
  return floats * sizeof(float) / (1024.0 * 1024.0);
}

// Un lote de clientes contra el servidor: cada uno manda `per_client` requests seguidos (prompt
// 64, 64 tokens nuevos). Devuelve el tiempo total y las completions.
std::vector<server::Completion> runClients(server::Server& srv, std::size_t clients,
                                           std::size_t per_client, std::int32_t vocab,
                                           double& wall_ms) {
  constexpr std::size_t kPrompt = 64, kNew = 64;
  server::Options opt;
  opt.max_new_tokens = kNew;
  opt.params = kTopP;
  std::vector<std::vector<server::Completion>> done(clients);
  const auto t0 = Clock::now();
  std::vector<std::thread> threads;
  for (std::size_t c = 0; c < clients; ++c) {
    threads.emplace_back([&, c] {
      for (std::size_t r = 0; r < per_client; ++r) {
        const auto prompt = randomTokens(kPrompt, vocab, static_cast<unsigned>(c * 1000 + r));
        done[c].push_back(srv.submitTokens(prompt, opt).get());
      }
    });
  }
  for (auto& t : threads) t.join();
  wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  std::vector<server::Completion> all;
  for (auto& d : done) all.insert(all.end(), d.begin(), d.end());
  return all;
}

std::size_t generatedTokens(const std::vector<server::Completion>& all) {
  std::size_t n = 0;
  for (const auto& c : all) n += c.tokens.size();
  return n;
}

// tokens/s: mayor tiempo = menos tokens/s, así que el mínimo y el máximo se invierten.
Stats throughput(std::vector<double> tokens_per_s) {
  std::sort(tokens_per_s.begin(), tokens_per_s.end());
  const std::size_t n = tokens_per_s.size();
  return {n % 2 ? tokens_per_s[n / 2] : 0.5 * (tokens_per_s[n / 2 - 1] + tokens_per_s[n / 2]),
          tokens_per_s.front(), tokens_per_s.back()};
}

// §6.2.4: tokens/s con max_batch 1, 4, 16 y 64.
void batchingSweep(const Args& a, Csv& csv) {
  const engine::Weights w = loadModel(a, "trained");
  const int runs = std::min(a.runs, 5), warmup = 1;
  constexpr std::size_t kClients = 64;
  for (const Variant& v : withSamplers(variantsFor(a, "trained"), a.samplers)) {
    std::printf("== batching %s %s\n", v.backend.c_str(), v.options().c_str());
    const auto sampler = makeSampler(v);
    for (const std::size_t slots : {1u, 4u, 16u, 64u}) {
      auto e = makeEngine(v, w, slots);
      server::Server srv(*e, nullptr, sampler.get());
      std::vector<double> tps;
      for (int i = 0; i < warmup + runs; ++i) {
        double wall = 0;
        const auto all = runClients(srv, kClients, 1, w.config().vocab_size, wall);
        if (i >= warmup) tps.push_back(static_cast<double>(generatedTokens(all)) / (wall / 1e3));
      }
      csv.add("batching", "max batch " + std::to_string(slots) + ", 64 clients", v, "trained",
              throughput(tps), "tokens/s", runs, warmup);
    }
  }
  // Memoria: con el modelo entrenado y con el de escala, aunque este no se sirva con 64 slots.
  const Variant computed{"-", {}, 0};
  for (const char* name : {"trained", "scale_1024x12"}) {
    const engine::ModelConfig cfg = loadModel(a, name).config();
    for (const std::size_t slots : {1u, 4u, 16u, 64u}) {
      const double mib = kvMiB(cfg, slots);
      csv.add("kv_memory", "slots " + std::to_string(slots), computed, name, {mib, mib, mib}, "MiB",
              1, 0);
    }
  }
}

// §6.2.5: entrenamiento con 256, 512 y 768 merges y encode del corpus completo. El entrenamiento
// de 768 merges en cpu-seq tarda segundos: como bench_torch, a lo sumo 3 corridas tras 1.
void tokenizerSweep(const Args& a, Csv& csv) {
  const std::string text = readFile(a.corpus);
  const tokenizer::Tokenizer tok = tokenizer::Tokenizer::load(a.tokenizer);
  const std::string mb = std::to_string(static_cast<double>(text.size()) / 1e6).substr(0, 4);
  const int runs = std::min(a.runs, 3), warmup = 1;
  for (const std::string& backend : a.backends) {
    if (backend == "cpu-mt") continue;  // no hay entrenamiento ni encode multihilo
    const Variant v{backend, {}, 1};
    std::printf("== tokenizer %s\n", backend.c_str());
    for (const std::size_t merges : {256u, 512u, 768u}) {
      const Stats s = measure(warmup, runs, [&] {
        if (backend == "gpu") {
          gpu::trainBpeGpu(text, merges);
        } else {
          tokenizer::trainBpe(text, merges);
        }
      });
      csv.add("tokenizer", "train " + std::to_string(merges) + " merges, " + mb + " MB", v, "-", s,
              "ms", runs, warmup);
    }
    std::size_t tokens = 0;
    const Measured enc = measureAdaptive(a, [&] {
      tokens =
          backend == "gpu" ? gpu::encodeGpu(text, tok.merges()).size() : tok.encode(text).size();
    });
    csv.add("tokenizer", "encode " + mb + " MB", v, "-", enc.stats, "ms", enc.runs, enc.warmup);
    std::printf("  %zu tokens, %.1f MB/s\n", tokens,
                static_cast<double>(text.size()) / 1e3 / enc.stats.median);
  }
}

Stats acrossRuns(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  const std::size_t n = v.size();
  return {n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]), v.front(), v.back()};
}

// §6.2.6: 1, 4 y 16 hilos cliente contra un servidor de 16 slots. Cada percentil se calcula por
// corrida, y la fila da su mediana, mínimo y máximo entre corridas.
void concurrencySweep(const Args& a, Csv& csv) {
  const engine::Weights w = loadModel(a, "trained");
  const int runs = std::min(a.runs, 5), warmup = 1;
  constexpr std::size_t kSlots = 16, kPerClient = 4;
  for (const Variant& v : withSamplers(variantsFor(a, "trained"), a.samplers)) {
    std::printf("== concurrency %s %s\n", v.backend.c_str(), v.options().c_str());
    auto e = makeEngine(v, w, kSlots);
    const auto sampler = makeSampler(v);
    server::Server srv(*e, nullptr, sampler.get());
    for (const std::size_t clients : {1u, 4u, 16u}) {
      std::vector<double> tps, p50, p95, ttft50, ttft95;
      for (int i = 0; i < warmup + runs; ++i) {
        double wall = 0;
        const auto all = runClients(srv, clients, kPerClient, w.config().vocab_size, wall);
        if (i < warmup) continue;
        std::vector<double> total, first;
        for (const auto& c : all) {
          total.push_back(c.total_ms);
          first.push_back(c.first_token_ms);
        }
        tps.push_back(static_cast<double>(generatedTokens(all)) / (wall / 1e3));
        p50.push_back(percentile(total, 0.5));
        p95.push_back(percentile(total, 0.95));
        ttft50.push_back(percentile(first, 0.5));
        ttft95.push_back(percentile(first, 0.95));
      }
      const std::string c = std::to_string(clients) + " clients";
      csv.add("concurrency", c, v, "trained", throughput(tps), "tokens/s", runs, warmup);
      csv.add("concurrency", c + ", latency p50", v, "trained", acrossRuns(p50), "ms", runs,
              warmup);
      csv.add("concurrency", c + ", latency p95", v, "trained", acrossRuns(p95), "ms", runs,
              warmup);
      csv.add("concurrency", c + ", first token p50", v, "trained", acrossRuns(ttft50), "ms", runs,
              warmup);
      csv.add("concurrency", c + ", first token p95", v, "trained", acrossRuns(ttft95), "ms", runs,
              warmup);
    }
  }
}

// #34: cuánto acelera el pool de hilos. cpu-seq es la referencia; cpu-mt con 1 hilo mide lo que
// cuesta el pool sin paralelismo, y más hilos que vCPU, la sobresuscripción.
void threadsSweep(const Args& a, Csv& csv) {
  struct Case {
    const char* model;
    std::size_t prefill;
    std::size_t decode_context;  // 0: sin decode
  };
  for (const Case& c : {Case{"trained", 256, 256}, Case{"scale_512x12", 128, 0}}) {
    const engine::Weights w = loadModel(a, c.model);
    const std::size_t vocab = static_cast<std::size_t>(w.config().vocab_size);
    std::vector<Variant> variants = {{"cpu-seq", {}, 1}};
    for (const std::size_t t : a.thread_counts) variants.push_back({"cpu-mt", {}, t});
    for (const Variant& v : variants) {
      const std::string threads =
          std::to_string(v.threads) + (v.threads == 1 ? " thread" : " threads");
      std::printf("== threads %s %s %s\n", c.model, v.backend.c_str(), threads.c_str());
      auto e = makeEngine(v, w, 1);
      const auto prompt = randomTokens(c.prefill, w.config().vocab_size, 7);
      const Measured p = measureAdaptive(a, [&] { e->prefill(0, prompt); });
      csv.add("threads", "prefill " + std::to_string(c.prefill) + ", " + threads, v, c.model,
              p.stats, "ms", p.runs, p.warmup);
      if (c.decode_context == 0) continue;
      e->prefill(0, randomTokens(c.decode_context - 1, w.config().vocab_size, 3));
      std::uint64_t step = 0;
      const Measured d = measureAdaptive(
          a, [&] { sampleRows(e->decode({0}, {0}), 1, vocab, step++); },
          [&] { e->rewind(0, c.decode_context - 1); });
      csv.add("threads", "decode, context " + std::to_string(c.decode_context) + ", " + threads, v,
              c.model, d.stats, "ms/token", d.runs, d.warmup);
    }
  }
}

std::set<std::string> splitSet(const std::string& s) {
  const auto v = split(s);
  return {v.begin(), v.end()};
}

}  // namespace

int main(int argc, char** argv) {
  Args a;
  try {
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      const auto next = [&]() -> std::string {
        if (i + 1 >= argc) throw std::invalid_argument("falta el valor de " + arg);
        return argv[++i];
      };
      if (arg == "--models") {
        a.models = next();
      } else if (arg == "--csv") {
        a.csv = next();
      } else if (arg == "--only") {
        a.only = splitSet(next());
      } else if (arg == "--backends") {
        a.backends = split(next());
      } else if (arg == "--threads") {
        a.threads = std::stoul(next());
      } else if (arg == "--gpu-opts") {
        a.gpu_configs.clear();
        std::stringstream ss(next());
        for (std::string spec; std::getline(ss, spec, ';');) {
          a.gpu_configs.push_back(gpu::GpuOptions::parse(spec));
        }
      } else if (arg == "--thread-counts") {
        a.thread_counts.clear();
        for (const std::string& t : split(next())) a.thread_counts.push_back(std::stoul(t));
      } else if (arg == "--samplers") {
        a.samplers = split(next());
      } else if (arg == "--cpu-models") {
        a.cpu_models = splitSet(next());
      } else if (arg == "--cpu-max-tokens") {
        a.cpu_max_tokens = std::stoul(next());
      } else if (arg == "--corpus") {
        a.corpus = next();
      } else if (arg == "--tokenizer") {
        a.tokenizer = next();
      } else if (arg == "--runs") {
        a.runs = std::stoi(next());
      } else if (arg == "--warmup") {
        a.warmup = std::stoi(next());
      } else {
        std::fprintf(stderr, "opción desconocida: %s\n", arg.c_str());
        return 2;
      }
    }
    if (a.models.empty()) throw std::invalid_argument("falta --models");
    if (a.warmup < 1) throw std::invalid_argument("--warmup debe ser >= 1");
    // El cálculo de la memoria tiene que coincidir con lo que reserva el caché de verdad.
    const engine::ModelConfig trained = loadModel(a, "trained").config();
    if (engine::KvCache(trained, 4).bytes() !=
        static_cast<std::size_t>(kvMiB(trained, 4) * 1024.0 * 1024.0)) {
      throw std::logic_error("kvMiB no coincide con KvCache::bytes");
    }
    Csv csv(a.csv);
    if (a.only.count("prefill")) prefillSweep(a, csv);
    if (a.only.count("decode")) decodeSweep(a, csv);
    if (a.only.count("batching")) batchingSweep(a, csv);
    if (a.only.count("tokenizer")) tokenizerSweep(a, csv);
    if (a.only.count("concurrency")) concurrencySweep(a, csv);
    if (a.only.count("threads")) threadsSweep(a, csv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
