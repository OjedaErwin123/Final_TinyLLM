// tinyllm_serve: N clientes concurrentes mandan texto al servidor y esperan su respuesta (#38).
//
//   tinyllm_serve --weights <weights.bin> --tokenizer <tokenizer.txt> --corpus <texto.txt>
//                 [--clients 16] [--prompt-chars 200] [--max-new 64] [--warmup 1] [--show 1]
//                 [--backend cpu|cpu-mt|gpu] [--threads T] [--gpu-opts OPCIONES] [--seed S]
//                 [--sampler auto|cpu|gpu]
//
// Es el programa de las líneas de tiempo de nsys de §6.6 (1 request: --clients 1; un batch de 16:
// --clients 16) y de la demo. Cada cliente toma un trozo distinto del corpus, lo manda como texto
// (el tokenizer corre en su hilo) y espera el future. El motor tiene un slot por cliente.
// --sampler: dónde sortea el servidor. auto (por defecto) usa gpu::GpuBatchSampler con el
// backend gpu (EXP-009: S7 1,67×) y la CPU con los otros backends.
//
// Rangos NVTX (con un build de CUDA): "warmup" (requests de a uno antes de medir), "batch" (del
// primer submit a la última respuesta) y "request" en cada hilo cliente (de submit a get), además
// de tokenize, prefill, decode y sample que marcan el tokenizer, el motor y el servidor.
//
// Imprime, por request, los tokens y los tiempos de cola, primer token y total, y después el
// resumen: tokens/s y p50 y p95. Con --show K, el texto completo de los primeros K requests.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <fstream>
#include <future>
#include <iostream>
#include <iterator>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "common/trace.h"
#include "engine/cpu_mt_engine.h"
#include "engine/cpu_seq_engine.h"
#include "gpu/gpu_batch_sampler.h"
#include "gpu/gpu_engine.h"
#include "server/server.h"
#include "server/workload.h"
#include "tokenizer/tokenizer.h"

namespace {

using tinyllm::server::Clock;
using tinyllm::server::Completion;

int usage() {
  std::cerr << "uso: tinyllm_serve --weights <weights.bin> --tokenizer <tokenizer.txt>"
               " --corpus <texto.txt>\n"
               "                     [--clients 16] [--prompt-chars 200] [--max-new 64]"
               " [--warmup 1] [--show 1]\n"
               "                     [--backend cpu|cpu-mt|gpu] [--threads T]"
               " [--gpu-opts OPCIONES] [--seed S] [--sampler auto|cpu|gpu]\n";
  return 2;
}

std::string readFile(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("no se pudo abrir " + path);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

std::unique_ptr<tinyllm::engine::Engine> makeEngine(const std::string& backend,
                                                    tinyllm::engine::Weights w, std::size_t slots,
                                                    std::size_t threads,
                                                    const std::string& gpu_opts) {
  using namespace tinyllm;
  if (backend == "cpu") return std::make_unique<engine::CpuSeqEngine>(std::move(w), slots);
  if (backend == "cpu-mt")
    return std::make_unique<engine::CpuMtEngine>(std::move(w), slots, threads);
  if (backend == "gpu")
    return std::make_unique<gpu::GpuEngine>(std::move(w), slots, gpu::GpuOptions::parse(gpu_opts));
  throw std::invalid_argument("backend desconocido: " + backend);
}

}  // namespace

int main(int argc, char** argv) {
  namespace srv = tinyllm::server;
  std::string weights, tokenizer, corpus, backend = "gpu", gpu_opts = "opt", sampler = "auto";
  std::size_t clients = 16, prompt_chars = 200, warmup = 1, show = 1, threads = 2;
  srv::Options options;
  options.max_new_tokens = 64;
  options.params.top_p = 0.9f;
  try {
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      const auto next = [&]() -> std::string {
        if (i + 1 >= argc) throw std::invalid_argument("falta el valor de " + a);
        return argv[++i];
      };
      if (a == "--weights") {
        weights = next();
      } else if (a == "--tokenizer") {
        tokenizer = next();
      } else if (a == "--corpus") {
        corpus = next();
      } else if (a == "--clients") {
        clients = std::stoul(next());
      } else if (a == "--prompt-chars") {
        prompt_chars = std::stoul(next());
      } else if (a == "--max-new") {
        options.max_new_tokens = std::stoul(next());
      } else if (a == "--warmup") {
        warmup = std::stoul(next());
      } else if (a == "--show") {
        show = std::stoul(next());
      } else if (a == "--backend") {
        backend = next();
      } else if (a == "--threads") {
        threads = std::stoul(next());
      } else if (a == "--gpu-opts") {
        gpu_opts = next();
      } else if (a == "--sampler") {
        sampler = next();
      } else if (a == "--seed") {
        options.seed = std::stoull(next());
      } else {
        std::cerr << "opción desconocida: " << a << '\n';
        return usage();
      }
    }
    if (weights.empty() || tokenizer.empty() || corpus.empty() || clients == 0) return usage();

    const auto tok = tinyllm::tokenizer::Tokenizer::load(tokenizer);
    const std::vector<std::string> prompts =
        srv::promptsFromText(readFile(corpus), clients, prompt_chars);
    auto engine =
        makeEngine(backend, tinyllm::engine::Weights::load(weights), clients, threads, gpu_opts);
    if (sampler == "auto") sampler = backend == "gpu" ? "gpu" : "cpu";
    std::unique_ptr<tinyllm::sampling::BatchSampler> batch_sampler;
    if (sampler == "gpu") {
      batch_sampler = std::make_unique<tinyllm::gpu::GpuBatchSampler>();
    } else if (sampler != "cpu") {
      throw std::invalid_argument("sampler desconocido: " + sampler);
    }
    srv::Server server(*engine, &tok, batch_sampler.get());

    {
      tinyllm::trace::Range range("warmup");
      for (std::size_t i = 0; i < warmup; ++i) server.submit(prompts[i % clients], options).get();
    }

    // Todos los clientes esperan la misma señal para mandar a la vez.
    std::promise<void> go;
    const std::shared_future<void> start = go.get_future().share();
    std::vector<Completion> done(clients);
    std::vector<std::exception_ptr> errors(clients);
    std::vector<std::thread> workers;
    for (std::size_t c = 0; c < clients; ++c) {
      workers.emplace_back([&, c] {
        start.wait();
        try {
          tinyllm::trace::Range range("request");
          done[c] = server.submit(prompts[c], options).get();
        } catch (...) {
          errors[c] = std::current_exception();
        }
      });
    }
    Clock::time_point t0;
    {
      tinyllm::trace::Range range("batch");
      t0 = Clock::now();
      go.set_value();
      for (std::thread& t : workers) t.join();
    }
    const double wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    for (const std::exception_ptr& e : errors) {
      if (e) std::rethrow_exception(e);
    }

    std::printf(
        "backend %s (%s), sampler %s, %zu clientes, prompt de hasta %zu bytes, %zu tokens nuevos\n",
        backend.c_str(), backend == "gpu" ? gpu_opts.c_str() : "-", sampler.c_str(), clients,
        prompt_chars, options.max_new_tokens);
    std::printf("%8s %8s %9s %10s %13s %10s\n", "request", "prompt", "generados", "cola ms",
                "1.er token ms", "total ms");
    for (const Completion& c : done) {
      std::printf("%8llu %8zu %9zu %10.2f %13.2f %10.2f\n", static_cast<unsigned long long>(c.id),
                  c.prompt_tokens.size(), c.tokens.size(), c.queue_ms, c.first_token_ms,
                  c.total_ms);
    }
    const srv::LoadSummary s = srv::summarize(done, wall_ms);
    std::printf(
        "\n%zu requests en %.1f ms: %.1f tokens/s\n"
        "cola p50 %.2f p95 %.2f ms | primer token p50 %.2f p95 %.2f ms | "
        "total p50 %.2f p95 %.2f ms\n",
        s.requests, s.wall_ms, s.tokens_per_s, s.queue_p50, s.queue_p95, s.first_token_p50,
        s.first_token_p95, s.total_p50, s.total_p95);
    for (std::size_t i = 0; i < show && i < done.size(); ++i) {
      std::printf("\n--- request %llu ---\n%s\n", static_cast<unsigned long long>(done[i].id),
                  done[i].text.c_str());
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
  }
}
