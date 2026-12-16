// bench_kernels: §6.2.1, kernel por kernel (issue #36).
//
// Para cada kernel del motor, el sampling y el encode del tokenizer, desde el tamaño más chico
// hasta el más grande que usa el modelo, mide:
//   cpu-seq   la función de engine/ que usa el motor secuencial;
//   cpu-mt    la misma descomposición que CpuMtEngine (columnas de los lineales, cabezas de la
//             atención, tramos del GELU). Los demás kernels el motor CPU-mt los corre en un solo
//             hilo: no tienen fila cpu-mt y su costo en CPU-mt es el de cpu-seq;
//   gpu       naive (la primera versión correcta, M6) y opt (lo que usa el atajo opt del motor:
//             GEMV o tiles en los lineales, layer norm por warp, atención fusionada en el prefill),
//             con dos tiempos:
//               compute    solo el kernel, con eventos CUDA, con los datos ya en la GPU;
//               with_pcie  copiar las entradas de activación a la GPU, el kernel y traer la salida,
//                          con steady_clock. Los pesos y el KV cache viven en la GPU (como en el
//                          motor) y no se copian.
// El punto de cruce (el primer tamaño desde el que la GPU le gana a cpu-mt) lo calcula
// python/crossover.py a partir del CSV.
//
// Tamaños: filas n (tokens de un prefill, o filas de un batch de decode) para d_model 256 (el
// modelo entrenado: 4 cabezas, contexto 256) y 1024 (el de escala: 16 cabezas, contexto 2048). La
// atención es la de un prefill de n tokens (n queries contra n claves, sin ventana). El sampling
// usa n filas de 1024 logits (no depende de d_model: d_model 0 en el CSV). El encode, trozos del
// corpus de 1 KB hasta el corpus completo.
//
// Mediana de --runs corridas después de --warmup. En CPU, si una corrida tarda más de 1 s, se
// hacen 3 (§6.2 lo permite si se dice): la columna runs dice cuántas.
//
//   bench_kernels [--runs 10] [--warmup 3] [--threads 2] [--dims 256,1024]
//                 [--rows 1,4,16,64,256,1024,2048] [--kernels all|embedding,linear_qkv,...]
//                 [--corpus data/corpus.txt] [--tokenizer data/tokenizer.txt] [--csv F]

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "common/thread_pool.h"
#include "engine/attention.h"
#include "engine/causal_conv.h"
#include "engine/cpu_ops.h"
#include "engine/kv_cache.h"
#include "engine/weights.h"
#include "gpu/attention_fused.cuh"
#include "gpu/attention_naive.cuh"
#include "gpu/bpe_gpu.h"
#include "gpu/device_info.h"
#include "gpu/gemm_tiled.cuh"
#include "gpu/kv_cache.cuh"
#include "gpu/ops_naive.cuh"
#include "gpu/runtime.h"
#include "gpu/sampling_gpu.h"
#include "gpu/warp_ops.cuh"
#include "sampling/rng.h"
#include "sampling/sampler.h"
#include "tokenizer/tokenizer.h"

#ifndef TINYLLM_GIT_COMMIT
#define TINYLLM_GIT_COMMIT "desconocido"
#endif

namespace {

using namespace tinyllm;
using Clock = std::chrono::steady_clock;

struct Args {
  int runs = 10, warmup = 3;
  std::size_t threads = 2;
  std::vector<std::size_t> dims = {256, 1024};
  std::vector<std::size_t> rows = {1, 4, 16, 64, 256, 1024, 2048};
  std::set<std::string> kernels;  // vacío = todos
  std::string corpus = "data/corpus.txt", tokenizer = "data/tokenizer.txt", csv;
};

constexpr double kSlowMs = 1000.0;  // una corrida de CPU más lenta que esto: 3 corridas
constexpr int kSlowRuns = 3;

struct Stats {
  double median, min, max;
  int runs, warmup;
};

Stats summarize(std::vector<double> ms, int warmup) {
  std::sort(ms.begin(), ms.end());
  const std::size_t n = ms.size();
  return {n % 2 ? ms[n / 2] : 0.5 * (ms[n / 2 - 1] + ms[n / 2]), ms.front(), ms.back(),
          static_cast<int>(n), warmup};
}

double elapsedMs(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// CPU (y GPU de punta a punta): steady_clock. Si la primera corrida pasa de kSlowMs, se mide con
// kSlowRuns corridas y esa sola de calentamiento.
Stats measureHost(const Args& a, const std::function<void()>& fn) {
  auto t0 = Clock::now();
  fn();
  const double first = elapsedMs(t0);
  int warmup = a.warmup, runs = a.runs;
  if (first > kSlowMs) {
    warmup = 1;
    runs = kSlowRuns;
  }
  for (int i = 1; i < warmup; ++i) fn();
  std::vector<double> ms;
  for (int i = 0; i < runs; ++i) {
    t0 = Clock::now();
    fn();
    ms.push_back(elapsedMs(t0));
  }
  return summarize(ms, warmup);
}

// Solo el kernel: eventos CUDA alrededor de los lanzamientos.
Stats measureGpu(const Args& a, const std::function<void()>& launch_kernels) {
  for (int i = 0; i < a.warmup; ++i) launch_kernels();
  TINYLLM_CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<double> ms;
  for (int i = 0; i < a.runs; ++i) {
    gpu::GpuTimer timer;
    timer.start();
    launch_kernels();
    timer.stop();
    ms.push_back(timer.elapsedMs());
  }
  return summarize(ms, a.warmup);
}

class Csv {
 public:
  Csv(const std::string& path, const Args& a) : threads_(a.threads) {
    const gpu::DeviceInfo d = gpu::deviceInfo();
    meta_ = "\"" + d.name + "\"," + d.driver + "," + d.runtime + "," +
            std::to_string(std::thread::hardware_concurrency()) + "," + TINYLLM_GIT_COMMIT;
    std::printf("GPU %s (driver %s, CUDA %s) | %u hilos de CPU | commit %s\n", d.name.c_str(),
                d.driver.c_str(), d.runtime.c_str(), std::thread::hardware_concurrency(),
                TINYLLM_GIT_COMMIT);
    if (!path.empty()) {
      out_.open(path);
      out_ << "kernel,d_model,size,size_unit,backend,implementation,timing,median,min,max,unit,"
              "runs,warmup,threads,gpu,driver,cuda,cpu_threads,commit\n";
    }
  }

  void add(const std::string& kernel, std::size_t d, std::size_t size, const std::string& unit_size,
           const std::string& backend, const std::string& impl, const std::string& timing,
           const Stats& s) {
    const std::size_t threads = backend == "cpu-mt" ? threads_ : 1;
    std::printf(
        "  %-12s d=%-5zu %s=%-8zu %-7s %-5s %-9s median %10.4f ms (min %.4f, max %.4f, %d)\n",
        kernel.c_str(), d, unit_size.c_str(), size, backend.c_str(), impl.c_str(), timing.c_str(),
        s.median, s.min, s.max, s.runs);
    std::fflush(stdout);
    if (out_) {
      out_ << kernel << ',' << d << ',' << size << ',' << unit_size << ',' << backend << ',' << impl
           << ',' << timing << ',' << s.median << ',' << s.min << ',' << s.max << ",ms," << s.runs
           << ',' << s.warmup << ',' << threads << ',' << meta_ << '\n';
      out_.flush();
    }
  }

 private:
  std::size_t threads_;
  std::string meta_;
  std::ofstream out_;
};

std::vector<float> randomVector(std::size_t n, unsigned seed, float scale = 0.1f) {
  std::mt19937 gen(seed);
  std::normal_distribution<float> dist(0.0f, scale);
  std::vector<float> v(n);
  for (float& x : v) x = dist(gen);
  return v;
}

engine::ModelConfig configFor(std::size_t d) {
  // d 256: el modelo entrenado; d 1024: el de escala. Cabezas de 64 en los dos.
  const auto di = static_cast<std::int32_t>(d);
  return {1024, di, 1, di / 64, d <= 256 ? 256 : 2048, 4, 0};
}

// Copia síncrona host → GPU y GPU → host de un vector entero.
template <typename T>
void toDevice(gpu::DeviceBuffer<T>& dst, const std::vector<T>& src) {
  TINYLLM_CUDA_CHECK(
      cudaMemcpy(dst.data(), src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
}
template <typename T>
void toHost(std::vector<T>& dst, const gpu::DeviceBuffer<T>& src) {
  TINYLLM_CUDA_CHECK(
      cudaMemcpy(dst.data(), src.data(), dst.size() * sizeof(T), cudaMemcpyDeviceToHost));
}

// Un kernel con sus entradas en el host y en la GPU. compute(opt) lanza la versión de GPU;
// cpu(pool) la de CPU (pool nulo = cpu-seq). La entrada y la salida de activaciones son las que
// se copian en with_pcie.
struct Case {
  std::string kernel;
  std::function<void(common::ThreadPool*)> cpu;
  bool cpu_mt = false;  // ¿CpuMtEngine lo reparte entre hilos?
  std::function<void(bool opt)> gpu;
  bool gpu_opt = false;  // ¿el atajo opt usa otra versión que la naive?
  std::function<void()> upload, download;
};

void runCase(const Args& a, Csv& csv, std::size_t d, std::size_t n, const Case& c,
             common::ThreadPool& pool) {
  csv.add(c.kernel, d, n, "rows", "cpu-seq", "seq", "compute",
          measureHost(a, [&] { c.cpu(nullptr); }));
  if (c.cpu_mt && a.threads > 1) {
    csv.add(c.kernel, d, n, "rows", "cpu-mt", "mt", "compute",
            measureHost(a, [&] { c.cpu(&pool); }));
  }
  csv.add(c.kernel, d, n, "rows", "gpu", "naive", "compute", measureGpu(a, [&] { c.gpu(false); }));
  if (c.gpu_opt) {
    csv.add(c.kernel, d, n, "rows", "gpu", "opt", "compute", measureGpu(a, [&] { c.gpu(true); }));
  }
  const bool best = c.gpu_opt;  // la versión que usa el motor con opt
  csv.add(c.kernel, d, n, "rows", "gpu", best ? "opt" : "naive", "with_pcie", measureHost(a, [&] {
            c.upload();
            c.gpu(best);
            c.download();
          }));
}

void parallelRange(common::ThreadPool* pool, std::size_t n,
                   const std::function<void(std::size_t, std::size_t)>& fn) {
  if (pool != nullptr) {
    pool->parallelFor(n, fn);
  } else {
    fn(0, n);
  }
}

bool wanted(const Args& a, const std::string& k) {
  return a.kernels.empty() || a.kernels.count(k);
}

// Kernels del motor para d_model d y n filas.
void benchModelKernels(const Args& a, Csv& csv, std::size_t d, std::size_t n,
                       common::ThreadPool& pool) {
  const engine::ModelConfig cfg = configFor(d);
  const std::size_t vocab = static_cast<std::size_t>(cfg.vocab_size);
  const std::size_t width = static_cast<std::size_t>(cfg.conv_width);
  using gpu::DeviceBuffer;

  // Activaciones en el host (entrada x, salida y) y sus copias en la GPU, del tamaño más grande.
  const std::size_t wide = 4 * d;
  std::vector<float> hx = randomVector(n * wide, 1, 1.0f), hy(n * wide);
  DeviceBuffer<float> dx(n * wide), dy(n * wide);
  toDevice(dx, hx);
  const auto upload = [&](std::size_t count) {
    TINYLLM_CUDA_CHECK(
        cudaMemcpy(dx.data(), hx.data(), count * sizeof(float), cudaMemcpyHostToDevice));
  };
  const auto download = [&](std::size_t count) {
    TINYLLM_CUDA_CHECK(
        cudaMemcpy(hy.data(), dy.data(), count * sizeof(float), cudaMemcpyDeviceToHost));
  };

  // Filas de un prefill de n tokens en el slot 0.
  std::vector<gpu::naive::RowInfo> rows(n);
  std::vector<std::int32_t> tokens(n), positions(n);
  std::mt19937 gen(2);
  for (std::size_t r = 0; r < n; ++r) {
    rows[r] = {0, static_cast<std::int32_t>(r), 0};
    tokens[r] = static_cast<std::int32_t>(gen() % vocab);
    positions[r] = static_cast<std::int32_t>(r);
  }
  auto d_rows = gpu::copyToDevice(rows);
  auto d_tokens = gpu::copyToDevice(tokens);
  auto d_positions = gpu::copyToDevice(positions);

  if (wanted(a, "embedding")) {
    const auto tok = randomVector(vocab * d, 3), pos = randomVector(cfg.context * d, 4);
    auto d_tok = gpu::copyToDevice(tok), d_pos = gpu::copyToDevice(pos);
    runCase(a, csv, d, n,
            {"embedding",
             [&](common::ThreadPool*) {
               engine::cpu::embedding(tok.data(), pos.data(), tokens.data(), n, 0, d, hy.data());
             },
             false,
             [&](bool) {
               gpu::naive::embedding(d_tok.data(), d_pos.data(), d_tokens.data(),
                                     d_positions.data(), n, d, dy.data());
             },
             false, [&] { toDevice(d_tokens, tokens); }, [&] { download(n * d); }},
            pool);
  }

  if (wanted(a, "layernorm")) {
    const auto w = randomVector(d, 5), b = randomVector(d, 6);
    auto dw = gpu::copyToDevice(w), db = gpu::copyToDevice(b);
    runCase(a, csv, d, n,
            {"layernorm",
             [&](common::ThreadPool*) {
               engine::cpu::layerNorm(hx.data(), w.data(), b.data(), n, d, hy.data());
             },
             false,
             [&](bool opt) {
               if (opt) {
                 gpu::warp::layerNorm(dx.data(), dw.data(), db.data(), n, d, dy.data());
               } else {
                 gpu::naive::layerNorm(dx.data(), dw.data(), db.data(), n, d, dy.data());
               }
             },
             true, [&] { upload(n * d); }, [&] { download(n * d); }},
            pool);
  }

  if (wanted(a, "causal_conv")) {
    const auto W = randomVector(d * width, 7), b = randomVector(d, 8);
    const std::vector<float> history((width - 1) * d, 0.0f);
    auto dW = gpu::copyToDevice(W), db = gpu::copyToDevice(b), dh = gpu::copyToDevice(history);
    runCase(a, csv, d, n,
            {"causal_conv",
             [&](common::ThreadPool*) {
               engine::cpu::causalConv(hx.data(), history.data(), W.data(), b.data(), n, d, width,
                                       hy.data());
             },
             false,
             [&](bool) {
               gpu::naive::causalConv(dx.data(), d_rows.data(), n, dh.data(), d, width, dW.data(),
                                      db.data(), dy.data());
             },
             false, [&] { upload(n * d); }, [&] { download(n * d); }},
            pool);
  }

  // Los lineales de un bloque y el un-embedding final, con sus formas (in → out).
  struct Linear {
    const char* name;
    std::size_t in, out;
  };
  for (const Linear& L :
       {Linear{"linear_qkv", d, 3 * d}, Linear{"linear_proj", d, d}, Linear{"linear_fc1", d, 4 * d},
        Linear{"linear_fc2", 4 * d, d}, Linear{"linear_logits", d, vocab}}) {
    if (!wanted(a, L.name) && !wanted(a, "linear")) continue;
    const auto W = randomVector(L.out * L.in, 9), b = randomVector(L.out, 10);
    auto dW = gpu::copyToDevice(W), db = gpu::copyToDevice(b);
    DeviceBuffer<float> dout(n * L.out);
    std::vector<float> hout(n * L.out);
    runCase(a, csv, d, n,
            {L.name,
             [&](common::ThreadPool* p) {
               parallelRange(p, L.out, [&](std::size_t lo, std::size_t hi) {
                 engine::cpu::linearColumns(hx.data(), W.data(), b.data(), n, L.in, L.out, lo, hi,
                                            hout.data());
               });
             },
             true,
             [&](bool opt) {
               if (!opt) {
                 gpu::naive::linear(dx.data(), dW.data(), db.data(), n, L.in, L.out, dout.data());
               } else if (n <= 4) {  // opt: GEMV hasta 4 filas, tiles (auto) desde ahí
                 gpu::warp::linear(dx.data(), dW.data(), db.data(), n, L.in, L.out, dout.data());
               } else {
                 gpu::tiled::linear(dx.data(), dW.data(), db.data(), n, L.in, L.out, dout.data(),
                                    n >= 32 ? 32 : 16);
               }
             },
             true, [&] { upload(n * L.in); }, [&] { toHost(hout, dout); }},
            pool);
  }

  if (wanted(a, "gelu")) {
    const std::size_t count = n * 4 * d;
    std::copy(hx.begin(), hx.begin() + static_cast<long>(count), hy.begin());
    runCase(a, csv, d, n,
            {"gelu",
             [&](common::ThreadPool* p) {  // en el lugar, como el motor: repetir no desborda
               parallelRange(p, count, [&](std::size_t lo, std::size_t hi) {
                 engine::cpu::geluInPlace(hy.data() + lo, hi - lo);
               });
             },
             true, [&](bool) { gpu::naive::geluInPlace(dx.data(), count); }, false,
             [&] { upload(count); }, [&] { download(count); }},
            pool);
  }

  if (wanted(a, "residual_add")) {
    const auto other = randomVector(n * d, 11);
    auto d_other = gpu::copyToDevice(other);
    runCase(a, csv, d, n,
            {"residual_add",
             [&](common::ThreadPool*) { engine::cpu::addInPlace(hy.data(), other.data(), n * d); },
             false, [&](bool) { gpu::naive::addInPlace(dy.data(), d_other.data(), n * d); }, false,
             [&] { upload(n * d); }, [&] { download(n * d); }},
            pool);
  }

  if (wanted(a, "attention")) {
    const std::size_t heads = static_cast<std::size_t>(cfg.n_heads);
    const auto qkv = randomVector(n * 3 * d, 12, 1.0f);
    std::vector<float> out(n * d);
    engine::KvCache cache(cfg, 1);
    gpu::DeviceKvCache d_cache(cfg, 1);
    auto d_qkv = gpu::copyToDevice(qkv);
    DeviceBuffer<float> d_out(n * d), scores(n * heads * static_cast<std::size_t>(cfg.context));
    auto d_tiles =
        gpu::copyToDevice(gpu::fused::makeTiles({{0, 0, static_cast<std::int32_t>(n)}}, 16));
    runCase(
        a, csv, d, n,
        {"attention",
         [&](common::ThreadPool* p) {
           parallelRange(p, heads, [&](std::size_t lo, std::size_t hi) {
             engine::cpu::attentionHeads(qkv.data(), n, 0, cfg, cache, 0, 0, lo, hi, out.data());
           });
         },
         true,
         [&](bool opt) {
           if (opt && n >= 2) {  // opt: fusionada en el prefill (attn_min_rows 2), BR 16, BC 32
             gpu::fused::attention(d_qkv.data(), d_rows.data(), d_tiles.data(), d_tiles.size(), n,
                                   cfg, d_cache.keys(0), d_cache.values(0), d_out.data(), 16, 32);
           } else {  // naive; opt con una fila: naive con el softmax por warp
             gpu::naive::attention(d_qkv.data(), d_rows.data(), n, cfg, d_cache.keys(0),
                                   d_cache.values(0), scores.data(), d_out.data(), opt);
           }
         },
         true, [&] { toDevice(d_qkv, qkv); }, [&] { toHost(out, d_out); }},
        pool);
  }
}

// Sampling top-p 0,9 sobre n filas de 1024 logits: no depende de d_model (d_model 0 en el CSV).
// El motor sortea en la CPU, en el hilo del scheduler: no hay cpu-mt.
void benchSampling(const Args& a, Csv& csv) {
  const std::size_t vocab = 1024;
  const sampling::SamplingParams top_p{false, 1.0f, 0, 0.9f};
  for (const std::size_t n : a.rows) {
    const auto logits = randomVector(n * vocab, 13, 3.0f);
    std::vector<float> u(n);
    for (std::size_t r = 0; r < n; ++r) u[r] = sampling::uniform01(0, r, 0);
    gpu::GpuSampler sampler;
    sampler.upload(logits.data(), n, vocab, u.data());
    std::vector<std::int32_t> picked(n);
    csv.add("sampling", 0, n, "rows", "cpu-seq", "seq", "compute", measureHost(a, [&] {
              for (std::size_t r = 0; r < n; ++r) {
                picked[r] = sampling::sample(&logits[r * vocab], vocab, top_p, u[r]);
              }
            }));
    csv.add("sampling", 0, n, "rows", "gpu", "naive", "compute",
            measureGpu(a, [&] { sampler.run(top_p); }));
    csv.add("sampling", 0, n, "rows", "gpu", "naive", "with_pcie", measureHost(a, [&] {
              picked = sampler.sample(logits.data(), n, vocab, top_p, u.data());
            }));
  }
}

std::string readFile(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("no se pudo abrir " + path);
  std::stringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

// Encode BPE sobre trozos del corpus. El encode de GPU incluye sus copias (encodeGpu recibe y
// devuelve datos del host): solo hay tiempo with_pcie. CPU-mt no existe (limitación del informe).
void benchEncode(const Args& a, Csv& csv) {
  const std::string corpus = readFile(a.corpus);
  const tokenizer::Tokenizer tok = tokenizer::Tokenizer::load(a.tokenizer);
  std::vector<std::size_t> sizes;
  for (std::size_t s = 1024; s < corpus.size(); s *= 8) sizes.push_back(s);
  sizes.push_back(corpus.size());
  for (const std::size_t bytes : sizes) {
    const std::string_view text(corpus.data(), bytes);
    std::size_t tokens = 0;
    csv.add("bpe_encode", 0, bytes, "bytes", "cpu-seq", "seq", "compute",
            measureHost(a, [&] { tokens = tok.encode(text).size(); }));
    csv.add("bpe_encode", 0, bytes, "bytes", "gpu", "naive", "with_pcie",
            measureHost(a, [&] { tokens = gpu::encodeGpu(text, tok.merges()).size(); }));
    (void)tokens;
  }
}

std::vector<std::size_t> parseSizes(const std::string& s) {
  std::vector<std::size_t> out;
  std::stringstream ss(s);
  for (std::string item; std::getline(ss, item, ',');) out.push_back(std::stoul(item));
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    const auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::invalid_argument("falta el valor de " + arg);
      return argv[++i];
    };
    if (arg == "--runs") {
      a.runs = std::stoi(next());
    } else if (arg == "--warmup") {
      a.warmup = std::stoi(next());
    } else if (arg == "--threads") {
      a.threads = std::stoul(next());
    } else if (arg == "--dims") {
      a.dims = parseSizes(next());
    } else if (arg == "--rows") {
      a.rows = parseSizes(next());
    } else if (arg == "--kernels") {
      const std::string v = next();
      std::stringstream ss(v);
      for (std::string k; std::getline(ss, k, ',');) {
        if (k != "all") a.kernels.insert(k);
      }
    } else if (arg == "--corpus") {
      a.corpus = next();
    } else if (arg == "--tokenizer") {
      a.tokenizer = next();
    } else if (arg == "--csv") {
      a.csv = next();
    } else {
      std::fprintf(stderr, "opción desconocida: %s\n", arg.c_str());
      return 2;
    }
  }
  try {
    Csv csv(a.csv, a);
    common::ThreadPool pool(a.threads);
    for (const std::size_t d : a.dims) {
      const std::size_t context = static_cast<std::size_t>(configFor(d).context);
      for (const std::size_t n : a.rows) {
        if (n > context) continue;  // el modelo no usa más filas que su contexto
        std::printf("== d_model %zu, %zu filas\n", d, n);
        benchModelKernels(a, csv, d, n, pool);
      }
    }
    if (wanted(a, "sampling")) benchSampling(a, csv);
    if (wanted(a, "bpe_encode")) benchEncode(a, csv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
