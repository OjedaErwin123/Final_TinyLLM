#include "engine/cpu_engine.h"

#include <stdexcept>
#include <string>
#include <utility>

#include "engine/attention.h"
#include "engine/causal_conv.h"
#include "engine/cpu_ops.h"

namespace tinyllm::engine {

CpuEngine::CpuEngine(Weights weights, std::size_t slots, std::size_t threads)
    : weights_(std::move(weights)), cache_(weights_.config(), slots), pos_(slots, 0) {
  if (slots == 0) throw std::invalid_argument("el motor necesita al menos un slot");
  if (threads == 0) throw std::invalid_argument("el motor necesita al menos un hilo");
  if (threads > 1) pool_ = std::make_unique<common::ThreadPool>(threads);
}

void CpuEngine::parallelFor(std::size_t n,
                            const std::function<void(std::size_t, std::size_t)>& fn) {
  if (pool_) {
    pool_->parallelFor(n, fn);
  } else if (n > 0) {
    fn(0, n);
  }
}

void CpuEngine::linear(const float* x, const float* W, const float* b, std::size_t n,
                       std::size_t in, std::size_t out, float* y) {
  parallelFor(out, [&](std::size_t lo, std::size_t hi) {
    cpu::linearColumns(x, W, b, n, in, out, lo, hi, y);
  });
}

std::size_t CpuEngine::position(std::size_t slot) const {
  if (slot >= pos_.size()) throw std::invalid_argument("slot fuera de rango");
  return pos_[slot];
}

void CpuEngine::rewind(std::size_t slot, std::size_t pos) {
  if (slot >= pos_.size()) throw std::invalid_argument("slot fuera de rango");
  if (pos == 0 || pos > pos_[slot]) throw std::invalid_argument("rewind: posición inválida");
  pos_[slot] = pos;
}

void CpuEngine::checkTokens(const std::vector<std::int32_t>& tokens) const {
  for (const std::int32_t t : tokens) {
    if (t < 0 || t >= config().vocab_size) {
      throw std::invalid_argument("token " + std::to_string(t) + " fuera del vocabulario");
    }
  }
}

std::vector<float> CpuEngine::forward(const std::vector<std::int32_t>& tokens) {
  if (tokens.empty() || tokens.size() > static_cast<std::size_t>(config().context)) {
    throw std::invalid_argument("forward necesita entre 1 y context tokens");
  }
  checkTokens(tokens);
  KvCache scratch(config(), 1);  // no toca los slots del motor
  return run(tokens, {{0, 0, tokens.size()}}, scratch, /*all_rows=*/true);
}

std::vector<float> CpuEngine::prefill(std::size_t slot, const std::vector<std::int32_t>& tokens) {
  if (slot >= slots()) throw std::invalid_argument("slot fuera de rango");
  if (tokens.empty() || tokens.size() > static_cast<std::size_t>(config().context)) {
    throw std::invalid_argument("el prompt necesita entre 1 y context tokens");
  }
  checkTokens(tokens);
  cache_.resetSlot(slot);
  std::vector<float> logits = run(tokens, {{slot, 0, tokens.size()}}, cache_, false);
  pos_[slot] = tokens.size();
  return logits;
}

std::vector<float> CpuEngine::decode(const std::vector<std::size_t>& slots,
                                     const std::vector<std::int32_t>& tokens) {
  if (slots.empty() || slots.size() != tokens.size()) {
    throw std::invalid_argument("decode necesita un token por slot, y al menos uno");
  }
  checkTokens(tokens);
  std::vector<bool> seen(this->slots(), false);
  std::vector<Group> groups;
  groups.reserve(slots.size());
  for (const std::size_t s : slots) {
    if (s >= this->slots()) throw std::invalid_argument("slot fuera de rango");
    if (seen[s]) throw std::invalid_argument("slot repetido en el batch");
    seen[s] = true;
    if (pos_[s] == 0) throw std::logic_error("decode sobre un slot sin prefill");
    if (pos_[s] >= static_cast<std::size_t>(config().context)) {
      throw std::out_of_range("el contexto del slot está lleno");
    }
    groups.push_back({s, pos_[s], 1});
  }
  std::vector<float> logits = run(tokens, groups, cache_, false);
  for (const std::size_t s : slots) ++pos_[s];
  return logits;
}

std::vector<float> CpuEngine::run(const std::vector<std::int32_t>& tokens,
                                  const std::vector<Group>& groups, KvCache& cache, bool all_rows) {
  const ModelConfig& cfg = config();
  const WeightLayout& L = weights_.layout();
  const Weights& W = weights_;
  const std::size_t n = tokens.size(), d = static_cast<std::size_t>(cfg.d_model);
  const std::size_t width = static_cast<std::size_t>(cfg.conv_width);
  const std::size_t vocab = static_cast<std::size_t>(cfg.vocab_size);

  std::vector<float> x(n * d), a(n * d), b(n * d), qkv(n * 3 * d), hidden(n * 4 * d);

  std::size_t row = 0;
  for (const Group& g : groups) {
    cpu::embedding(W[L.tok_emb], W[L.pos_emb], tokens.data() + row, g.rows, g.first_pos, d,
                   x.data() + row * d);
    row += g.rows;
  }

  for (std::size_t l = 0; l < L.layers.size(); ++l) {
    const LayerRefs& R = L.layers[l];
    // x = x + conv(ln1(x)); la historia guarda las entradas normalizadas.
    cpu::layerNorm(x.data(), W[R.ln1_w], W[R.ln1_b], n, d, a.data());
    row = 0;
    for (const Group& g : groups) {
      float* history = cache.convHistory(l, g.slot);
      cpu::causalConv(a.data() + row * d, history, W[R.conv_w], W[R.conv_b], g.rows, d, width,
                      b.data() + row * d);
      cpu::updateConvHistory(history, a.data() + row * d, g.rows, d, width);
      row += g.rows;
    }
    cpu::addInPlace(x.data(), b.data(), n * d);

    // x = x + proj(attention(qkv(ln2(x)))).
    cpu::layerNorm(x.data(), W[R.ln2_w], W[R.ln2_b], n, d, a.data());
    linear(a.data(), W[R.qkv_w], W[R.qkv_b], n, d, 3 * d, qkv.data());
    row = 0;
    for (const Group& g : groups) {
      parallelFor(static_cast<std::size_t>(cfg.n_heads), [&](std::size_t lo, std::size_t hi) {
        cpu::attentionHeads(qkv.data() + row * 3 * d, g.rows, g.first_pos, cfg, cache, l, g.slot,
                            lo, hi, a.data() + row * d);
      });
      row += g.rows;
    }
    linear(a.data(), W[R.proj_w], W[R.proj_b], n, d, d, b.data());
    cpu::addInPlace(x.data(), b.data(), n * d);

    // x = x + fc2(gelu(fc1(ln3(x)))).
    cpu::layerNorm(x.data(), W[R.ln3_w], W[R.ln3_b], n, d, a.data());
    linear(a.data(), W[R.fc1_w], W[R.fc1_b], n, d, 4 * d, hidden.data());
    parallelFor(n * 4 * d, [&](std::size_t lo, std::size_t hi) {
      cpu::geluInPlace(hidden.data() + lo, hi - lo);
    });
    linear(hidden.data(), W[R.fc2_w], W[R.fc2_b], n, 4 * d, d, b.data());
    cpu::addInPlace(x.data(), b.data(), n * d);
  }

  // LayerNorm final y un-embedding (pesos atados: logits = x · tok_embᵀ), solo de las filas
  // pedidas.
  std::vector<std::size_t> out_rows;
  row = 0;
  for (const Group& g : groups) {
    if (all_rows) {
      for (std::size_t r = 0; r < g.rows; ++r) out_rows.push_back(row + r);
    } else {
      out_rows.push_back(row + g.rows - 1);
    }
    row += g.rows;
  }
  std::vector<float> logits(out_rows.size() * vocab);
  for (std::size_t k = 0; k < out_rows.size(); ++k) {
    float* normed = a.data();  // a ya no se usa: sirve de buffer para una fila
    cpu::layerNorm(x.data() + out_rows[k] * d, W[L.ln_f_w], W[L.ln_f_b], 1, d, normed);
    linear(normed, W[L.tok_emb], nullptr, 1, d, vocab, logits.data() + k * vocab);
  }
  return logits;
}

}  // namespace tinyllm::engine
