#include "server/server.h"

#include <algorithm>
#include <exception>
#include <stdexcept>
#include <utility>

#include "common/trace.h"
#include "sampling/rng.h"

namespace tinyllm::server {
namespace {

double millisecondsBetween(Clock::time_point from, Clock::time_point to) {
  return std::chrono::duration<double, std::milli>(to - from).count();
}

}  // namespace

Server::Server(engine::Engine& engine, const tokenizer::Tokenizer* tokenizer,
               sampling::BatchSampler* sampler)
    : engine_(engine),
      tokenizer_(tokenizer),
      config_(engine.config()),
      max_batch_(engine.slots()),
      sampler_(sampler != nullptr ? *sampler : cpu_sampler_),
      scheduler_([this] { schedulerLoop(); }) {}

Server::~Server() {
  shutdown();
}

void Server::shutdown() {
  queue_.close();
  if (scheduler_.joinable()) scheduler_.join();
}

std::future<Completion> Server::submit(const std::string& prompt, const Options& options) {
  if (tokenizer_ == nullptr) throw std::logic_error("el servidor no tiene tokenizer");
  const std::vector<std::uint16_t> ids = tokenizer_->encode(prompt);  // en el hilo del cliente
  return submitTokens({ids.begin(), ids.end()}, options);
}

std::future<Completion> Server::submitTokens(std::vector<std::int32_t> prompt,
                                             const Options& options) {
  if (prompt.empty() || prompt.size() > static_cast<std::size_t>(config_.context)) {
    throw std::invalid_argument("el prompt necesita entre 1 y context tokens");
  }
  for (const std::int32_t t : prompt) {
    if (t < 0 || t >= config_.vocab_size)
      throw std::invalid_argument("token fuera del vocabulario");
  }
  if (options.max_new_tokens == 0) throw std::invalid_argument("max_new_tokens debe ser > 0");
  sampling::validate(options.params);

  auto request = std::make_unique<Pending>();
  request->id = next_id_.fetch_add(1);
  request->prompt = std::move(prompt);
  request->options = options;
  request->submitted = Clock::now();
  std::future<Completion> result = request->done.get_future();
  queue_.push(std::move(request));  // lanza si el servidor está apagado
  metrics_.submitted.fetch_add(1);
  return result;
}

void Server::schedulerLoop() {
  free_slots_.resize(max_batch_);
  for (std::size_t s = 0; s < max_batch_; ++s) free_slots_[s] = max_batch_ - 1 - s;  // pila

  for (;;) {
    // Admitir hasta llenar los slots libres. Si no hay nada en vuelo, esperar trabajo.
    for (auto& request : queue_.take(free_slots_.size(), active_.empty())) {
      admit(std::move(request));
    }
    if (active_.empty()) {
      if (queue_.closedAndEmpty()) return;
      continue;
    }
    decodeStep();
  }
}

void Server::admit(std::unique_ptr<Pending> request) {
  Sequence s;
  s.slot = free_slots_.back();
  free_slots_.pop_back();
  s.request = std::move(request);
  s.admitted = Clock::now();
  metrics_.in_flight.fetch_add(1);
  try {
    // El prefill ya da los logits de la última posición: el primer token sale aquí.
    const std::vector<float> logits = engine_.prefill(s.slot, s.request->prompt);
    const Options& o = s.request->options;
    std::int32_t token = 0;
    {
      trace::Range range("sample");
      token = sampler_.sample(logits.data(), 1, logits.size(), {o.params},
                              {sampling::uniform01(o.seed, s.request->id, 0)})[0];
    }
    push(s, token);
    s.first_token = Clock::now();
  } catch (...) {
    fail(s, std::current_exception());
    return;
  }
  if (s.finished) {
    complete(s);
  } else {
    active_.push_back(std::move(s));
  }
}

void Server::decodeStep() {
  std::vector<std::size_t> slots;
  std::vector<std::int32_t> tokens;
  for (const Sequence& s : active_) {
    slots.push_back(s.slot);
    tokens.push_back(s.generated.back());
  }
  try {
    const std::vector<float> logits = engine_.decode(slots, tokens);
    const std::size_t vocab = static_cast<std::size_t>(config_.vocab_size);
    trace::Range range("sample");
    std::vector<sampling::SamplingParams> params;
    std::vector<float> u;
    for (const Sequence& s : active_) {
      const Options& o = s.request->options;
      params.push_back(o.params);
      u.push_back(sampling::uniform01(o.seed, s.request->id, s.generated.size()));
    }
    const std::vector<std::int32_t> next =
        sampler_.sample(logits.data(), active_.size(), vocab, params, u);
    for (std::size_t b = 0; b < active_.size(); ++b) push(active_[b], next[b]);
  } catch (...) {
    // El paso es uno para todo el batch: si falla, fallan todos los que estaban en él.
    const std::exception_ptr error = std::current_exception();
    for (Sequence& s : active_) fail(s, error);
    active_.clear();
    return;
  }
  metrics_.decode_steps.fetch_add(1);
  metrics_.batch_rows.fetch_add(static_cast<std::int64_t>(active_.size()));

  const auto first_finished = std::stable_partition(active_.begin(), active_.end(),
                                                    [](const Sequence& s) { return !s.finished; });
  for (auto it = first_finished; it != active_.end(); ++it) complete(*it);
  active_.erase(first_finished, active_.end());
}

void Server::push(Sequence& s, std::int32_t token) {
  s.generated.push_back(token);
  metrics_.tokens_generated.fetch_add(1);
  // Las mismas reglas, y en el mismo orden, que generation::generate.
  if (s.generated.size() == s.request->options.max_new_tokens) {
    s.finished = true;
    s.reason = generation::StopReason::kMaxNewTokens;
  } else if (engine_.position(s.slot) == static_cast<std::size_t>(config_.context)) {
    s.finished = true;
    s.reason = generation::StopReason::kContextFull;
  }
}

void Server::complete(Sequence& s) {
  const Clock::time_point now = Clock::now();
  Completion c;
  c.id = s.request->id;
  c.prompt_tokens = std::move(s.request->prompt);
  c.tokens = std::move(s.generated);
  c.reason = s.reason;
  if (tokenizer_ != nullptr) {
    std::vector<std::uint16_t> all(c.prompt_tokens.begin(), c.prompt_tokens.end());
    all.insert(all.end(), c.tokens.begin(), c.tokens.end());
    c.text = tokenizer_->decode(all);
  }
  c.queue_ms = millisecondsBetween(s.request->submitted, s.admitted);
  c.first_token_ms = millisecondsBetween(s.request->submitted, s.first_token);
  c.total_ms = millisecondsBetween(s.request->submitted, now);
  free_slots_.push_back(s.slot);
  metrics_.in_flight.fetch_sub(1);
  metrics_.completed.fetch_add(1);
  s.request->done.set_value(std::move(c));
}

void Server::fail(Sequence& s, std::exception_ptr error) {
  free_slots_.push_back(s.slot);
  metrics_.in_flight.fetch_sub(1);
  metrics_.failed.fetch_add(1);
  s.request->done.set_exception(std::move(error));
}

}  // namespace tinyllm::server
