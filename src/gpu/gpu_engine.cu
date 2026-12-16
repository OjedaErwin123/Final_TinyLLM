#include "gpu/gpu_engine.h"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "gpu/attention_fused.cuh"
#include "gpu/attention_naive.cuh"
#include "gpu/gemm_tiled.cuh"
#include "gpu/kv_cache.cuh"
#include "gpu/ops_naive.cuh"
#include "gpu/runtime.h"
#include "gpu/warp_ops.cuh"

namespace tinyllm::gpu {

using engine::LayerRefs;
using engine::ModelConfig;
using engine::TensorRef;
using engine::WeightLayout;
using naive::GroupInfo;
using naive::RowInfo;

static_assert(GpuOptions::kMaxGemvRows == warp::kMaxGemvRows,
              "el tope de filas del GEMV tiene que ser el mismo en GpuOptions y en warp_ops");

struct GpuEngine::Impl {
  Impl(const engine::Weights& w, std::size_t slots, GpuOptions opts)
      : options(opts),
        config(w.config()),
        layout(w.layout()),
        weights(w.size()),
        cache(w.config(), slots),
        pos(slots, 0) {
    TINYLLM_CUDA_CHECK(
        cudaMemcpy(weights.data(), w.data(), w.size() * sizeof(float), cudaMemcpyHostToDevice));
  }

  const float* W(TensorRef t) const { return weights.data() + t.offset; }

  // Cada lineal pasa por aquí: elige el kernel según las opciones (EXP-006).
  void linear(const float* src, const float* w, const float* bias, std::size_t n, std::size_t in,
              std::size_t out, float* dst) const {
    if (options.gemv && n <= static_cast<std::size_t>(options.gemv_max_rows)) {
      warp::linear(src, w, bias, n, in, out, dst);
    } else if (options.gemm_tiles && n >= static_cast<std::size_t>(options.gemm_min_rows)) {
      tiled::linear(src, w, bias, n, in, out, dst, options.tileFor(n));
    } else {
      naive::linear(src, w, bias, n, in, out, dst);
    }
  }

  void layerNorm(const float* src, const float* w, const float* bias, std::size_t n, std::size_t d,
                 float* dst) const {
    if (options.warp_reductions) {
      warp::layerNorm(src, w, bias, n, d, dst);
    } else {
      naive::layerNorm(src, w, bias, n, d, dst);
    }
  }

  // Buffers de trabajo: crecen hasta la mayor cantidad de filas vista y se reusan.
  void ensureRows(std::size_t rows) {
    if (rows <= capacity) return;
    const std::size_t d = static_cast<std::size_t>(config.d_model);
    x = DeviceBuffer<float>(rows * d);
    a = DeviceBuffer<float>(rows * d);
    b = DeviceBuffer<float>(rows * d);
    qkv = DeviceBuffer<float>(rows * 3 * d);
    hidden = DeviceBuffer<float>(rows * 4 * d);
    capacity = rows;
  }

  // Matriz de scores de la atención naive. Aparte de ensureRows porque con fused_attention solo la
  // usan las llamadas que van por la naive (el decode): con 2 048 filas y 16 cabezas son 268 MB.
  void ensureScores(std::size_t rows) {
    if (rows <= scores_capacity) return;
    const std::size_t heads = static_cast<std::size_t>(config.n_heads);
    const std::size_t ctx = static_cast<std::size_t>(config.context);
    scores = DeviceBuffer<float>(rows * heads * ctx);
    scores_capacity = rows;
  }

  struct Group {
    std::size_t slot, first_pos, rows;
  };

  std::vector<float> run(const std::vector<std::int32_t>& tokens, const std::vector<Group>& groups,
                         bool all_rows);

  GpuOptions options;
  ModelConfig config;
  WeightLayout layout;
  DeviceBuffer<float> weights;
  DeviceKvCache cache;
  std::vector<std::size_t> pos;
  std::size_t capacity = 0, scores_capacity = 0;
  DeviceBuffer<float> x, a, b, qkv, hidden, scores;
};

std::vector<float> GpuEngine::Impl::run(const std::vector<std::int32_t>& tokens,
                                        const std::vector<Group>& groups, bool all_rows) {
  const std::size_t n = tokens.size(), d = static_cast<std::size_t>(config.d_model);
  const std::size_t width = static_cast<std::size_t>(config.conv_width);
  const std::size_t vocab = static_cast<std::size_t>(config.vocab_size);
  ensureRows(n);

  // Descripción de filas y grupos (pocos bytes por fila): se arma en el host y se copia.
  std::vector<RowInfo> rows(n);
  std::vector<GroupInfo> group_info;
  std::vector<std::int32_t> positions(n);
  std::size_t row = 0;
  for (const Group& g : groups) {
    group_info.push_back({static_cast<std::int32_t>(g.slot), static_cast<std::int32_t>(row),
                          static_cast<std::int32_t>(g.rows)});
    for (std::size_t r = 0; r < g.rows; ++r, ++row) {
      positions[row] = static_cast<std::int32_t>(g.first_pos + r);
      rows[row] = {static_cast<std::int32_t>(g.slot), positions[row],
                   static_cast<std::int32_t>(row - r)};
    }
  }
  auto d_tokens = copyToDevice(tokens);
  auto d_positions = copyToDevice(positions);
  auto d_rows = copyToDevice(rows);
  auto d_groups = copyToDevice(group_info);
  // La API nunca mezcla prefill y decode en una llamada (forward y prefill son 1 grupo, decode son
  // grupos de 1 fila), así que la atención se elige por llamada con el grupo más grande.
  std::size_t max_group_rows = 0;
  for (const Group& g : groups) max_group_rows = std::max(max_group_rows, g.rows);
  const bool fused_now = options.fusedAttentionFor(max_group_rows);
  DeviceBuffer<fused::TileInfo> d_tiles;
  if (fused_now) {
    d_tiles = copyToDevice(fused::makeTiles(group_info, options.attn_br));
  } else {
    ensureScores(n);
  }

  naive::embedding(W(layout.tok_emb), W(layout.pos_emb), d_tokens.data(), d_positions.data(), n, d,
                   x.data());
  for (std::size_t l = 0; l < layout.layers.size(); ++l) {
    const LayerRefs& R = layout.layers[l];
    layerNorm(x.data(), W(R.ln1_w), W(R.ln1_b), n, d, a.data());
    naive::causalConv(a.data(), d_rows.data(), n, cache.convHistory(l), d, width, W(R.conv_w),
                      W(R.conv_b), b.data());
    naive::updateConvHistory(a.data(), d_groups.data(), group_info.size(), cache.convHistory(l), d,
                             width);
    naive::addInPlace(x.data(), b.data(), n * d);

    layerNorm(x.data(), W(R.ln2_w), W(R.ln2_b), n, d, a.data());
    linear(a.data(), W(R.qkv_w), W(R.qkv_b), n, d, 3 * d, qkv.data());
    if (fused_now) {
      fused::attention(qkv.data(), d_rows.data(), d_tiles.data(), d_tiles.size(), n, config,
                       cache.keys(l), cache.values(l), a.data(), options.attn_br, options.attn_bc);
    } else {
      naive::attention(qkv.data(), d_rows.data(), n, config, cache.keys(l), cache.values(l),
                       scores.data(), a.data(), options.warp_reductions);
    }
    linear(a.data(), W(R.proj_w), W(R.proj_b), n, d, d, b.data());
    naive::addInPlace(x.data(), b.data(), n * d);

    layerNorm(x.data(), W(R.ln3_w), W(R.ln3_b), n, d, a.data());
    linear(a.data(), W(R.fc1_w), W(R.fc1_b), n, d, 4 * d, hidden.data());
    naive::geluInPlace(hidden.data(), n * 4 * d);
    linear(hidden.data(), W(R.fc2_w), W(R.fc2_b), n, 4 * d, d, b.data());
    naive::addInPlace(x.data(), b.data(), n * d);
  }

  // Filas de las que se quieren logits: todas (forward, decode) o la última de cada grupo
  // (prefill). Si no son todas, se juntan en `b` para no calcular logits que nadie usa.
  const float* final_rows = x.data();
  std::size_t out_rows = n;
  if (!all_rows) {
    out_rows = groups.size();
    std::size_t start = 0;
    for (std::size_t g = 0; g < groups.size(); ++g) {
      const std::size_t last = start + groups[g].rows - 1;
      TINYLLM_CUDA_CHECK(cudaMemcpy(b.data() + g * d, x.data() + last * d, d * sizeof(float),
                                    cudaMemcpyDeviceToDevice));
      start += groups[g].rows;
    }
    final_rows = b.data();
  }
  layerNorm(final_rows, W(layout.ln_f_w), W(layout.ln_f_b), out_rows, d, a.data());
  DeviceBuffer<float> logits(out_rows * vocab);
  linear(a.data(), W(layout.tok_emb), nullptr, out_rows, d, vocab, logits.data());
  return logits.download();  // la copia espera a que terminen los kernels
}

GpuEngine::GpuEngine(const engine::Weights& weights, std::size_t slots, GpuOptions options) {
  if (slots == 0) throw std::invalid_argument("el motor necesita al menos un slot");
  if (options.gemm_tiles &&
      ((options.gemm_tile != GpuOptions::kAutoTile && options.gemm_tile != 8 &&
        options.gemm_tile != 16 && options.gemm_tile != 32) ||
       options.gemm_min_rows < 1)) {
    throw std::invalid_argument("opciones de GEMM inválidas: " + options.describe());
  }
  if (options.gemv && (options.gemv_max_rows < 1 || options.gemv_max_rows > warp::kMaxGemvRows)) {
    throw std::invalid_argument("opciones de GEMV inválidas: " + options.describe());
  }
  impl_ = std::make_unique<Impl>(weights, slots, options);
}

GpuEngine::~GpuEngine() = default;

const ModelConfig& GpuEngine::config() const {
  return impl_->config;
}
std::size_t GpuEngine::slots() const {
  return impl_->pos.size();
}
const GpuOptions& GpuEngine::options() const {
  return impl_->options;
}
const char* GpuEngine::backend() const {
  return backendName();
}

std::size_t GpuEngine::position(std::size_t slot) const {
  if (slot >= impl_->pos.size()) throw std::invalid_argument("slot fuera de rango");
  return impl_->pos[slot];
}

void GpuEngine::rewind(std::size_t slot, std::size_t pos) {
  if (slot >= impl_->pos.size()) throw std::invalid_argument("slot fuera de rango");
  if (pos == 0 || pos > impl_->pos[slot]) throw std::invalid_argument("rewind: posición inválida");
  impl_->pos[slot] = pos;
}

namespace {

void checkTokens(const ModelConfig& cfg, const std::vector<std::int32_t>& tokens) {
  for (const std::int32_t t : tokens) {
    if (t < 0 || t >= cfg.vocab_size) {
      throw std::invalid_argument("token " + std::to_string(t) + " fuera del vocabulario");
    }
  }
}

}  // namespace

std::vector<float> GpuEngine::forward(const std::vector<std::int32_t>& tokens) {
  const ModelConfig& cfg = impl_->config;
  if (tokens.empty() || tokens.size() > static_cast<std::size_t>(cfg.context)) {
    throw std::invalid_argument("forward necesita entre 1 y context tokens");
  }
  checkTokens(cfg, tokens);
  // Usa un caché aparte de un slot, como CpuEngine: no toca las secuencias del motor.
  DeviceKvCache scratch(cfg, 1);
  std::swap(scratch, impl_->cache);
  std::vector<float> logits;
  try {
    logits = impl_->run(tokens, {{0, 0, tokens.size()}}, true);
  } catch (...) {
    std::swap(scratch, impl_->cache);
    throw;
  }
  std::swap(scratch, impl_->cache);
  return logits;
}

std::vector<float> GpuEngine::prefill(std::size_t slot, const std::vector<std::int32_t>& tokens) {
  NvtxRange range("prefill");
  const ModelConfig& cfg = impl_->config;
  if (slot >= slots()) throw std::invalid_argument("slot fuera de rango");
  if (tokens.empty() || tokens.size() > static_cast<std::size_t>(cfg.context)) {
    throw std::invalid_argument("el prompt necesita entre 1 y context tokens");
  }
  checkTokens(cfg, tokens);
  impl_->cache.resetSlot(slot);
  std::vector<float> logits = impl_->run(tokens, {{slot, 0, tokens.size()}}, false);
  impl_->pos[slot] = tokens.size();
  return logits;
}

std::vector<float> GpuEngine::decode(const std::vector<std::size_t>& slots,
                                     const std::vector<std::int32_t>& tokens) {
  NvtxRange range("decode");
  const ModelConfig& cfg = impl_->config;
  if (slots.empty() || slots.size() != tokens.size()) {
    throw std::invalid_argument("decode necesita un token por slot, y al menos uno");
  }
  checkTokens(cfg, tokens);
  std::vector<bool> seen(this->slots(), false);
  std::vector<Impl::Group> groups;
  for (const std::size_t s : slots) {
    if (s >= this->slots()) throw std::invalid_argument("slot fuera de rango");
    if (seen[s]) throw std::invalid_argument("slot repetido en el batch");
    seen[s] = true;
    if (impl_->pos[s] == 0) throw std::logic_error("decode sobre un slot sin prefill");
    if (impl_->pos[s] >= static_cast<std::size_t>(cfg.context)) {
      throw std::out_of_range("el contexto del slot está lleno");
    }
    groups.push_back({s, impl_->pos[s], 1});
  }
  // En decode todas las filas son la última de su grupo: se piden todas y no hace falta juntar.
  std::vector<float> logits = impl_->run(tokens, groups, true);
  for (const std::size_t s : slots) ++impl_->pos[s];
  return logits;
}

}  // namespace tinyllm::gpu
