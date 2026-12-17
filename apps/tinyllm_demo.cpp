// tinyllm_demo: la demo de 3 minutos (§8, issue #41). El servidor responde a varios clientes a la
// vez, en fases de carga creciente, e imprime las métricas en vivo.
//
//   tinyllm_demo --weights <weights.bin> --tokenizer <tokenizer.txt> --corpus <texto.txt>
//                [--phases 1:30,4:30,16:30,64:30] [--live-ms 1000] [--text-every 10]
//                [--prompt-chars 200] [--max-new 64] [--stdin] [--ask SEGUNDOS:TEXTO ...]
//                [--backend cpu|cpu-mt|gpu] [--threads T] [--gpu-opts OPCIONES]
//                [--sampler auto|cpu|gpu] [--seed S] [--csv fases.csv]
//
// Cada fase lanza N clientes en bucle cerrado: mandan un trozo del corpus, esperan la respuesta y
// mandan otro, hasta que se acaba la fase. Cada --live-ms se imprime una línea con tokens/s,
// totales, en vuelo, cola, batch medio de decode y p50/p95 de primer token y total de las
// respuestas del intervalo; cada --text-every segundos, el final del prompt y el texto generado de
// una respuesta que acaba de llegar. Al terminar, la tabla de las fases.
//
// Prompts propios en medio de la carga: con --stdin, cada línea que se escribe es un request más
// (su respuesta se imprime completa, con sus tiempos); con --ask "75:texto", el mismo request a los
// 75 s, para una demo grabada o si la entrada no llega al programa.
//
// El motor tiene un slot por cliente de la fase más grande más uno para los prompts propios. El
// hilo de la entrada espera con poll() y un tope de 200 ms, así puede terminar sin que nadie
// escriba.

#include <poll.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <fstream>
#include <future>
#include <iostream>
#include <iterator>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "common/trace.h"
#include "engine/cpu_mt_engine.h"
#include "engine/cpu_seq_engine.h"
#include "gpu/gpu_batch_sampler.h"
#include "gpu/gpu_engine.h"
#include "server/live.h"
#include "server/server.h"
#include "server/workload.h"
#include "tokenizer/tokenizer.h"

namespace {

namespace srv = tinyllm::server;
using srv::Clock;
using srv::Completion;

int usage() {
  std::cerr << "uso: tinyllm_demo --weights <weights.bin> --tokenizer <tokenizer.txt>"
               " --corpus <texto.txt>\n"
               "                    [--phases 1:30,4:30,16:30,64:30] [--live-ms 1000]"
               " [--text-every 10]\n"
               "                    [--prompt-chars 200] [--max-new 64] [--stdin]"
               " [--ask SEGUNDOS:TEXTO ...]\n"
               "                    [--backend cpu|cpu-mt|gpu] [--threads T]"
               " [--gpu-opts OPCIONES]\n"
               "                    [--sampler auto|cpu|gpu] [--seed S] [--csv fases.csv]\n";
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

std::string clientsLabel(std::size_t n) {
  return std::to_string(n) + (n == 1 ? " cliente" : " clientes");
}

double secondsSince(Clock::time_point t0) {
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

// Lo generado de una respuesta: el texto completo menos el prompt (que el tokenizer reproduce
// tal cual al decodificar). Si no empieza con el prompt, el texto entero.
std::string generatedPart(const Completion& c, const std::string& prompt) {
  if (c.text.compare(0, prompt.size(), prompt) == 0) return c.text.substr(prompt.size());
  return c.text;
}

// Salida compartida por el impresor, los prompts propios y el hilo principal: una línea (o un
// bloque) a la vez, y flush después de cada una para que se vea en vivo también por un pipe.
class Console {
 public:
  void print(const std::string& text) {
    std::lock_guard<std::mutex> lock(mutex_);
    std::fwrite(text.data(), 1, text.size(), stdout);
    std::fputc('\n', stdout);
    std::fflush(stdout);
  }

 private:
  std::mutex mutex_;
};

// Un prompt propio: se manda, se espera y se imprime completo con sus tiempos.
void answerOwnPrompt(srv::Server& server, const srv::Options& options, Console& out,
                     const std::string& prompt, const char* source) {
  out.print(std::string(">>> prompt ") + source + ": " + prompt);
  try {
    const Completion c = server.submit(prompt, options).get();
    char head[160];
    std::snprintf(head, sizeof head,
                  "<<< request %llu, %zu tokens: cola %.1f ms, primer token %.1f ms, total %.1f ms",
                  static_cast<unsigned long long>(c.id), c.tokens.size(), c.queue_ms,
                  c.first_token_ms, c.total_ms);
    out.print(std::string(head) + "\n" + c.text);
  } catch (const std::exception& e) {
    out.print(std::string("<<< no se pudo responder: ") + e.what());
  }
}

struct PhaseResult {
  srv::Phase phase;
  srv::LoadSummary summary;
};

}  // namespace

int main(int argc, char** argv) {
  std::string weights, tokenizer, corpus, csv, backend = "gpu", gpu_opts = "opt", sampler = "auto";
  std::string phases_spec = "1:30,4:30,16:30,64:30";
  std::size_t prompt_chars = 200, threads = 2, live_ms = 1000;
  double text_every = 10;
  bool use_stdin = false;
  std::vector<srv::ScheduledPrompt> asks;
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
      } else if (a == "--phases") {
        phases_spec = next();
      } else if (a == "--live-ms") {
        live_ms = std::stoul(next());
      } else if (a == "--text-every") {
        text_every = std::stod(next());
      } else if (a == "--prompt-chars") {
        prompt_chars = std::stoul(next());
      } else if (a == "--max-new") {
        options.max_new_tokens = std::stoul(next());
      } else if (a == "--stdin") {
        use_stdin = true;
      } else if (a == "--ask") {
        asks.push_back(srv::parseScheduledPrompt(next()));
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
      } else if (a == "--csv") {
        csv = next();
      } else {
        std::cerr << "opción desconocida: " << a << '\n';
        return usage();
      }
    }
    if (weights.empty() || tokenizer.empty() || corpus.empty() || live_ms == 0) return usage();
    const std::vector<srv::Phase> phases = srv::parsePhases(phases_spec);
    std::size_t max_clients = 0;
    for (const srv::Phase& p : phases) max_clients = std::max(max_clients, p.clients);

    const auto tok = tinyllm::tokenizer::Tokenizer::load(tokenizer);
    // Cuatro prompts por cliente de la fase más grande: cada request toma el siguiente.
    const std::vector<std::string> prompts =
        srv::promptsFromText(readFile(corpus), 4 * max_clients, prompt_chars);
    auto engine = makeEngine(backend, tinyllm::engine::Weights::load(weights), max_clients + 1,
                             threads, gpu_opts);
    if (sampler == "auto") sampler = backend == "gpu" ? "gpu" : "cpu";
    std::unique_ptr<tinyllm::sampling::BatchSampler> batch_sampler;
    if (sampler == "gpu") {
      batch_sampler = std::make_unique<tinyllm::gpu::GpuBatchSampler>();
    } else if (sampler != "cpu") {
      throw std::invalid_argument("sampler desconocido: " + sampler);
    }
    srv::Server server(*engine, &tok, batch_sampler.get());
    Console out;

    {
      const auto& cfg = engine->config();
      char head[256];
      std::snprintf(head, sizeof head,
                    "TinyLLM demo | modelo %d×%d, contexto %d | backend %s (%s), sampler %s | "
                    "%zu tokens nuevos por request | fases %s",
                    cfg.d_model, cfg.n_layers, cfg.context, backend.c_str(),
                    backend == "gpu" ? gpu_opts.c_str() : "-", sampler.c_str(),
                    options.max_new_tokens, phases_spec.c_str());
      out.print(head);
    }

    // Calentamiento: un batch de la fase más grande, para no medir la primera reserva de memoria.
    {
      tinyllm::trace::Range range("warmup");
      std::vector<std::future<Completion>> warm;
      for (std::size_t i = 0; i < max_clients; ++i)
        warm.push_back(server.submit(prompts[i], options));
      for (auto& f : warm) f.get();
      out.print("calentamiento listo");
    }

    const Clock::time_point t0 = Clock::now();
    std::atomic<std::size_t> next_prompt{0};
    std::atomic<std::size_t> phase_index{0};
    std::atomic<bool> finished{false};
    srv::LatencyWindow window;

    // El impresor: una línea por período y, cada text_every segundos, una respuesta de muestra.
    srv::CounterSample prev = srv::sample(server.metrics(), 0.0, server.queued());
    double last_text = 0;
    auto printer = std::make_unique<srv::MetricsPrinter>(
        [&] {
          const srv::CounterSample cur =
              srv::sample(server.metrics(), secondsSince(t0), server.queued());
          srv::LatencyWindow::Snapshot w = window.drain();
          const std::size_t p = std::min(phase_index.load(), phases.size() - 1);
          const std::string label = clientsLabel(phases[p].clients);
          std::string text = srv::formatLiveLine(prev, cur, w, label);
          if (!w.sample_text.empty() && cur.t_s - last_text >= text_every) {
            text += "\n           ▸ request " + std::to_string(w.sample_id) + ": " + w.sample_text;
            last_text = cur.t_s;
          }
          out.print(text);
          prev = cur;
        },
        std::chrono::milliseconds(live_ms));

    // Prompts propios: los programados (--ask) y la entrada estándar (--stdin).
    std::vector<std::thread> own;
    for (const srv::ScheduledPrompt& ask : asks) {
      own.emplace_back([&, ask] {
        while (!finished.load() && secondsSince(t0) < ask.at_s) {
          std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        if (!finished.load()) answerOwnPrompt(server, options, out, ask.text, "programado");
      });
    }
    if (use_stdin) {
      own.emplace_back([&] {
        std::string pending;
        char buffer[512];
        while (!finished.load()) {
          pollfd fd{STDIN_FILENO, POLLIN, 0};
          if (poll(&fd, 1, 200) <= 0) continue;
          const ssize_t n = read(STDIN_FILENO, buffer, sizeof buffer);
          if (n <= 0) return;  // fin de la entrada: ya no se escribirá nada
          pending.append(buffer, static_cast<std::size_t>(n));
          for (std::size_t nl; (nl = pending.find('\n')) != std::string::npos;) {
            std::string line = pending.substr(0, nl);
            pending.erase(0, nl + 1);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (!line.empty() && !finished.load()) {
              answerOwnPrompt(server, options, out, line, "escrito");
            }
          }
        }
      });
    }

    // Las fases: N clientes en bucle cerrado hasta que se acaba el tiempo.
    std::vector<PhaseResult> results;
    for (std::size_t p = 0; p < phases.size(); ++p) {
      const srv::Phase phase = phases[p];
      phase_index.store(p);
      char head[96];
      std::snprintf(head, sizeof head, "\n=== fase %zu de %zu: %s durante %g s ===", p + 1,
                    phases.size(), clientsLabel(phase.clients).c_str(), phase.seconds);
      out.print(head);
      std::atomic<bool> stop{false};
      std::vector<std::vector<Completion>> done(phase.clients);
      std::vector<std::exception_ptr> errors(phase.clients);
      std::vector<std::thread> clients;
      const Clock::time_point start = Clock::now();
      for (std::size_t c = 0; c < phase.clients; ++c) {
        clients.emplace_back([&, c] {
          try {
            while (!stop.load()) {
              const std::string& prompt = prompts[next_prompt.fetch_add(1) % prompts.size()];
              Completion r = server.submit(prompt, options).get();
              window.record(r, srv::tailWords(prompt, 60) + " ⟶ " +
                                   srv::headWords(generatedPart(r, prompt), 180));
              r.text.clear();  // la tabla solo necesita los tiempos
              done[c].push_back(std::move(r));
            }
          } catch (...) {
            errors[c] = std::current_exception();
          }
        });
      }
      std::this_thread::sleep_for(std::chrono::duration<double>(phase.seconds));
      stop.store(true);
      for (std::thread& t : clients) t.join();
      const double wall_ms =
          std::chrono::duration<double, std::milli>(Clock::now() - start).count();
      for (const std::exception_ptr& e : errors) {
        if (e) std::rethrow_exception(e);
      }
      std::vector<Completion> all;
      for (auto& d : done) all.insert(all.end(), d.begin(), d.end());
      results.push_back({phase, srv::summarize(all, wall_ms)});
    }
    finished.store(true);
    for (std::thread& t : own) t.join();
    printer.reset();  // la última línea en vivo sale antes de la tabla

    std::string table =
        "\n=== resumen por fase ===\n"
        "clientes  respuestas   tokens/s   1.er token p50/p95 ms   total p50/p95 ms   tokens/s vs "
        "1.ª fase\n";
    for (const PhaseResult& r : results) {
      char row[160];
      std::snprintf(
          row, sizeof row, "%8zu  %10zu  %9.0f   %8.1f / %-8.1f   %7.1f / %-7.1f   %6.2f×\n",
          r.phase.clients, r.summary.requests, r.summary.tokens_per_s, r.summary.first_token_p50,
          r.summary.first_token_p95, r.summary.total_p50, r.summary.total_p95,
          results.front().summary.tokens_per_s > 0
              ? r.summary.tokens_per_s / results.front().summary.tokens_per_s
              : 0.0);
      table += row;
    }
    out.print(table);

    if (!csv.empty()) {
      std::ofstream f(csv);
      f << "backend,sampler,clients,seconds,requests,generated_tokens,wall_ms,tokens_per_s,"
           "first_token_p50_ms,first_token_p95_ms,total_p50_ms,total_p95_ms\n";
      for (const PhaseResult& r : results) {
        f << backend << ',' << sampler << ',' << r.phase.clients << ',' << r.phase.seconds << ','
          << r.summary.requests << ',' << r.summary.generated_tokens << ',' << r.summary.wall_ms
          << ',' << r.summary.tokens_per_s << ',' << r.summary.first_token_p50 << ','
          << r.summary.first_token_p95 << ',' << r.summary.total_p50 << ',' << r.summary.total_p95
          << '\n';
      }
      if (!f) throw std::runtime_error("no se pudo escribir " + csv);
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
  }
}
