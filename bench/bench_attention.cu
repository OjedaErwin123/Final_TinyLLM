// bench_attention: S4 del scoreboard, la atención sola (issue #35).
//
// Como attention_scenario de bench_torch.py: una capa, 16 cabezas de 64, N queries contra N claves,
// causal completa o con ventana 128, para N = 512, 1024 y 2048. Se mide con eventos CUDA (GpuTimer)
// el tiempo de nuestra atención: escribir K y V en el caché y los kernels de la atención. PyTorch
// recibe q, k y v ya separados y no escribe ningún caché; la diferencia es una copia de 2·N·d
// floats, y queda dicha en el informe.
//
//   bench_attention [--runs 10] [--warmup 3] [--sizes 512,1024,2048] [--csv F]

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine/weights.h"
#include "gpu/attention_fused.cuh"
#include "gpu/attention_naive.cuh"
#include "gpu/device_info.h"
#include "gpu/kv_cache.cuh"
#include "gpu/runtime.h"

#ifndef TINYLLM_GIT_COMMIT
#define TINYLLM_GIT_COMMIT "desconocido"
#endif

namespace {

using namespace tinyllm;

struct Stats {
  double median, min, max;
};

Stats summarize(std::vector<double> ms) {
  std::sort(ms.begin(), ms.end());
  const std::size_t n = ms.size();
  return {n % 2 ? ms[n / 2] : 0.5 * (ms[n / 2 - 1] + ms[n / 2]), ms.front(), ms.back()};
}

// Una forma de calcular la atención: "naive", "warp" (naive con el softmax por warp, EXP-007) o
// "fused:BR:BC" (atención fusionada, EXP-008).
struct Variant {
  std::string kind;
  int br = 0, bc = 0;
  std::string implementation() const { return kind == "naive" ? "naive" : "opt"; }
  std::string options() const {
    if (kind == "naive") return "-";
    if (kind == "warp") return "warp_reductions";
    return "fused_attention,attn_br=" + std::to_string(br) + ",attn_bc=" + std::to_string(bc);
  }
};

Variant parseVariant(const std::string& spec) {
  if (spec == "naive" || spec == "warp") return {spec};
  if (spec.rfind("fused:", 0) == 0) {
    const auto a = spec.find(':'), b = spec.find(':', a + 1);
    if (b == std::string::npos) throw std::invalid_argument("variante: " + spec);
    return {"fused", std::stoi(spec.substr(a + 1, b - a - 1)), std::stoi(spec.substr(b + 1))};
  }
  throw std::invalid_argument("variante desconocida: " + spec);
}

}  // namespace

int main(int argc, char** argv) {
  int runs = 10, warmup = 3;
  std::vector<std::size_t> sizes = {512, 1024, 2048};
  std::string csv_path;
  std::vector<Variant> variants = {parseVariant("naive")};
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--runs" && i + 1 < argc) {
      runs = std::stoi(argv[++i]);
    } else if (a == "--warmup" && i + 1 < argc) {
      warmup = std::stoi(argv[++i]);
    } else if (a == "--csv" && i + 1 < argc) {
      csv_path = argv[++i];
    } else if (a == "--variants" && i + 1 < argc) {
      variants.clear();
      std::stringstream ss(argv[++i]);
      for (std::string v; std::getline(ss, v, ';');) variants.push_back(parseVariant(v));
    } else if (a == "--sizes" && i + 1 < argc) {
      sizes.clear();
      std::stringstream ss(argv[++i]);
      for (std::string s; std::getline(ss, s, ',');) sizes.push_back(std::stoul(s));
    } else {
      std::fprintf(stderr,
                   "uso: bench_attention [--runs N] [--warmup N] [--sizes a,b] [--csv F]"
                   " [--variants \"naive;warp;fused:8:32\"]\n");
      return 2;
    }
  }
  const gpu::DeviceInfo dev = gpu::deviceInfo();
  std::printf("GPU %s (driver %s, CUDA %s) | commit %s\n", dev.name.c_str(), dev.driver.c_str(),
              dev.runtime.c_str(), TINYLLM_GIT_COMMIT);
  std::ofstream csv;
  if (!csv_path.empty()) {
    csv.open(csv_path);
    csv << "scenario,case,backend,implementation,options,model,median,min,max,unit,runs,warmup,"
           "threads,gpu,driver,cuda,cpu,cpu_threads,commit\n";
  }

  for (const std::size_t n : sizes) {
    for (const int window : {0, 128}) {
      // Contexto = N: el caché tiene justo las posiciones que se usan.
      const engine::ModelConfig cfg{1024, 1024, 1, 16, static_cast<std::int32_t>(n), 4, window};
      gpu::DeviceKvCache cache(cfg, 1);
      std::mt19937 gen(0);
      std::normal_distribution<float> dist(0.0f, 1.0f);
      std::vector<float> qkv(n * 3 * 1024);
      for (float& v : qkv) v = dist(gen);
      std::vector<gpu::naive::RowInfo> rows(n);
      for (std::size_t r = 0; r < n; ++r) rows[r] = {0, static_cast<std::int32_t>(r), 0};
      auto d_qkv = gpu::copyToDevice(qkv);
      auto d_rows = gpu::copyToDevice(rows);
      gpu::DeviceBuffer<float> out(n * 1024);
      const std::string label =
          "N " + std::to_string(n) + ", " + (window == 0 ? "full causal" : "window 128");
      for (const Variant& v : variants) {
        // La naive necesita la matriz de scores (n · 16 · n floats: 268 MB con N = 2048); la
        // fusionada no.
        gpu::DeviceBuffer<float> scores(v.kind == "fused" ? 0 : n * 16 * n);
        gpu::DeviceBuffer<gpu::fused::TileInfo> tiles;
        if (v.kind == "fused") {
          tiles = gpu::copyToDevice(
              gpu::fused::makeTiles({{0, 0, static_cast<std::int32_t>(n)}}, v.br));
        }
        std::vector<double> ms;
        for (int k = 0; k < warmup + runs; ++k) {
          gpu::GpuTimer timer;
          timer.start();
          if (v.kind == "fused") {
            gpu::fused::attention(d_qkv.data(), d_rows.data(), tiles.data(), tiles.size(), n, cfg,
                                  cache.keys(0), cache.values(0), out.data(), v.br, v.bc);
          } else {
            gpu::naive::attention(d_qkv.data(), d_rows.data(), n, cfg, cache.keys(0),
                                  cache.values(0), scores.data(), out.data(), v.kind == "warp");
          }
          timer.stop();
          const double t = timer.elapsedMs();
          if (k >= warmup) ms.push_back(t);
        }
        const Stats s = summarize(ms);
        std::printf("  S4  %-26s gpu %-36s median %10.3f ms  (min %.3f, max %.3f)\n", label.c_str(),
                    v.options().c_str(), s.median, s.min, s.max);
        if (csv) {
          csv << "S4,\"" << label << "\",gpu," << v.implementation() << ",\"" << v.options()
              << "\",-," << s.median << ',' << s.min << ',' << s.max << ",ms," << runs << ','
              << warmup << ",1,\"" << dev.name << "\"," << dev.driver << ',' << dev.runtime
              << ",-,-," << TINYLLM_GIT_COMMIT << '\n';
        }
      }
    }
  }
  return 0;
}
