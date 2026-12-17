// Tests funcionales del servidor (issue #21). Los de concurrencia con muchos clientes y el apagado
// bajo carga son del issue #22.

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <future>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "engine/cpu_seq_engine.h"
#include "generation/generate.h"
#include "sampling/batch_sampler.h"
#include "server/server.h"
#include "tokenizer/tokenizer.h"

namespace tinyllm::server {
namespace {

using engine::CpuSeqEngine;
using engine::ModelConfig;
using engine::Weights;

constexpr ModelConfig kCfg{40, 16, 2, 4, 20, 4, 0};  // contexto 20

Weights randomWeights(const ModelConfig& cfg, unsigned seed) {
  std::mt19937 gen(seed);
  std::uniform_real_distribution<float> dist(-0.3f, 0.3f);
  std::vector<float> data(engine::computeLayout(cfg).total);
  for (float& v : data) v = dist(gen);
  return Weights::fromBuffer(cfg, std::move(data));
}

std::vector<std::int32_t> prompt(std::size_t n, std::int32_t salt) {
  std::vector<std::int32_t> p(n);
  for (std::size_t i = 0; i < n; ++i) p[i] = static_cast<std::int32_t>((i * 7 + salt) % 40);
  return p;
}

Options options(std::size_t max_new, bool greedy, std::uint64_t seed) {
  Options o;
  o.max_new_tokens = max_new;
  o.params = greedy ? sampling::SamplingParams{true, 1.0f, 0, 1.0f}
                    : sampling::SamplingParams{false, 1.2f, 10, 0.9f};
  o.seed = seed;
  return o;
}

// Lo que tendría que responder el servidor: generate con el request_id que asignó.
generation::Result expected(const Weights& w, const std::vector<std::int32_t>& p, const Options& o,
                            std::uint64_t id) {
  CpuSeqEngine alone(w, 1);
  generation::Request r;
  r.prompt = p;
  r.max_new_tokens = o.max_new_tokens;
  r.params = o.params;
  r.seed = o.seed;
  r.request_id = id;
  return generation::generate(alone, 0, r);
}

TEST(Server, UnRequestIgualAGenerate) {
  const Weights w = randomWeights(kCfg, 1);
  CpuSeqEngine engine(w, 2);
  Server server(engine, nullptr);
  const auto p = prompt(5, 1);
  const Options o = options(8, false, 77);
  const Completion c = server.submitTokens(p, o).get();
  const generation::Result want = expected(w, p, o, c.id);
  EXPECT_EQ(c.tokens, want.tokens);
  EXPECT_EQ(c.reason, want.reason);
  EXPECT_EQ(c.prompt_tokens, p);
  EXPECT_LE(c.queue_ms, c.first_token_ms);
  EXPECT_LE(c.first_token_ms, c.total_ms);
}

// Más requests que slots, con largos, parámetros y motivos de parada distintos: el batch cambia de
// composición en cada paso, y aun así cada respuesta es la de generate con su request_id.
TEST(Server, VariosRequestsComparteElBatchYCoincideConGenerate) {
  const Weights w = randomWeights(kCfg, 2);
  CpuSeqEngine engine(w, 3);
  Server server(engine, nullptr);
  struct Case {
    std::vector<std::int32_t> p;
    Options o;
    std::future<Completion> f;
  };
  std::vector<Case> cases;
  for (std::int32_t i = 0; i < 9; ++i) {
    const std::size_t len = 1 + static_cast<std::size_t>(i * 2) % 20;  // algunos llenan el contexto
    const Options o = options(1 + static_cast<std::size_t>(i * 3) % 12, i % 3 == 0, 100 + i);
    cases.push_back({prompt(len, i), o, {}});
    cases.back().f = server.submitTokens(cases.back().p, o);
  }
  std::vector<std::uint64_t> ids;
  for (Case& k : cases) {
    const Completion c = k.f.get();
    const generation::Result want = expected(w, k.p, k.o, c.id);
    EXPECT_EQ(c.tokens, want.tokens) << "request " << c.id;
    EXPECT_EQ(c.reason, want.reason) << "request " << c.id;
    ids.push_back(c.id);
  }
  std::sort(ids.begin(), ids.end());
  EXPECT_EQ(std::adjacent_find(ids.begin(), ids.end()), ids.end());  // IDs únicos

  const Metrics& m = server.metrics();
  EXPECT_EQ(m.submitted.load(), 9);
  EXPECT_EQ(m.completed.load(), 9);
  EXPECT_EQ(m.in_flight.load(), 0);
  EXPECT_EQ(m.failed.load(), 0);
  ASSERT_GT(m.decode_steps.load(), 0);
  EXPECT_LE(m.batch_rows.load(), 3 * m.decode_steps.load());  // nunca más filas que slots
}

TEST(Server, TerminaEnLaAdmisionSinPasarPorElBatch) {
  CpuSeqEngine engine(randomWeights(kCfg, 3), 1);
  Server server(engine, nullptr);
  const Completion one = server.submitTokens(prompt(4, 0), options(1, true, 0)).get();
  EXPECT_EQ(one.tokens.size(), 1u);
  EXPECT_EQ(one.reason, generation::StopReason::kMaxNewTokens);
  const Completion full = server.submitTokens(prompt(20, 0), options(5, true, 0)).get();
  EXPECT_EQ(full.tokens.size(), 1u);  // el prompt ya llena el contexto
  EXPECT_EQ(full.reason, generation::StopReason::kContextFull);
  // Las dos condiciones a la vez (el prompt llena el contexto y se pidió 1 token): gana
  // max_new_tokens, como en generate.
  const Completion tie = server.submitTokens(prompt(20, 0), options(1, true, 0)).get();
  EXPECT_EQ(tie.reason, generation::StopReason::kMaxNewTokens);
  EXPECT_EQ(server.metrics().decode_steps.load(), 0);
}

TEST(Server, ValidaEnSubmit) {
  CpuSeqEngine engine(randomWeights(kCfg, 4), 1);
  Server server(engine, nullptr);
  const Options ok = options(3, true, 0);
  EXPECT_THROW(server.submitTokens({}, ok), std::invalid_argument);
  EXPECT_THROW(server.submitTokens(prompt(21, 0), ok), std::invalid_argument);
  EXPECT_THROW(server.submitTokens({1, 40}, ok), std::invalid_argument);
  EXPECT_THROW(server.submitTokens({1}, options(0, true, 0)), std::invalid_argument);
  Options bad = ok;
  bad.params = {false, -1.0f, 0, 1.0f};
  EXPECT_THROW(server.submitTokens({1}, bad), std::invalid_argument);
  EXPECT_THROW(server.submit("hola", ok), std::logic_error);  // sin tokenizer
  EXPECT_EQ(server.metrics().submitted.load(), 0);
  server.shutdown();
  EXPECT_THROW(server.submitTokens({1}, ok), std::runtime_error);
  server.shutdown();  // se puede llamar dos veces
}

TEST(Server, TextoConTokenizer) {
  const auto tok = tokenizer::Tokenizer::load(TINYLLM_DATA_DIR "/tokenizer.txt");
  const ModelConfig cfg{1024, 16, 1, 2, 32, 4, 0};
  CpuSeqEngine engine(randomWeights(cfg, 5), 1);
  Server server(engine, &tok);
  const Completion c = server.submit("En un lugar", options(6, true, 0)).get();
  const auto ids = tok.encode("En un lugar");
  EXPECT_EQ(c.prompt_tokens, std::vector<std::int32_t>(ids.begin(), ids.end()));
  EXPECT_EQ(c.text.rfind("En un lugar", 0), 0u);  // empieza con el prompt
  EXPECT_EQ(c.tokens.size(), 6u);
}

// Un motor que falla en decode cuando se le pide: el error llega al future del cliente y el
// servidor sigue atendiendo.
class FlakyEngine final : public engine::Engine {
 public:
  explicit FlakyEngine(CpuSeqEngine& inner) : inner_(inner) {}
  const ModelConfig& config() const override { return inner_.config(); }
  std::size_t slots() const override { return inner_.slots(); }
  std::vector<float> forward(const std::vector<std::int32_t>& t) override {
    return inner_.forward(t);
  }
  std::vector<float> prefill(std::size_t s, const std::vector<std::int32_t>& t) override {
    return inner_.prefill(s, t);
  }
  std::vector<float> decode(const std::vector<std::size_t>& s,
                            const std::vector<std::int32_t>& t) override {
    if (fail_decode.load()) throw std::runtime_error("falla simulada del motor");
    return inner_.decode(s, t);
  }
  std::size_t position(std::size_t s) const override { return inner_.position(s); }
  void rewind(std::size_t s, std::size_t p) override { inner_.rewind(s, p); }
  std::atomic<bool> fail_decode{false};

 private:
  CpuSeqEngine& inner_;
};

TEST(Server, ErrorDelMotorLlegaAlFutureYElServidorSigue) {
  CpuSeqEngine inner(randomWeights(kCfg, 6), 1);  // un solo slot: si el error lo pierde, se cuelga
  FlakyEngine engine(inner);
  Server server(engine, nullptr);
  engine.fail_decode = true;
  auto failing = server.submitTokens(prompt(3, 0), options(5, true, 0));
  EXPECT_THROW(failing.get(), std::runtime_error);
  engine.fail_decode = false;
  EXPECT_EQ(server.submitTokens(prompt(3, 0), options(5, true, 0)).get().tokens.size(), 5u);
  EXPECT_EQ(server.metrics().failed.load(), 1);
  EXPECT_EQ(server.metrics().completed.load(), 1);
}

TEST(MetricsPrinter, ImprimeYSeDetieneSinEsperarElPeriodo) {
  std::atomic<int> lines{0};
  {
    MetricsPrinter printer([&] { lines.fetch_add(1); }, std::chrono::milliseconds(1));
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
  }
  EXPECT_GT(lines.load(), 0);

  const auto t0 = std::chrono::steady_clock::now();
  {
    MetricsPrinter slow([] {}, std::chrono::hours(1));
  }
  EXPECT_LT(std::chrono::steady_clock::now() - t0, std::chrono::seconds(1));
}

// El servidor sortea con la estrategia que recibe (EXP-009): en el primer token una fila, en cada
// paso de decode todas las del batch, con los parámetros de cada request.
class FixedSampler final : public sampling::BatchSampler {
 public:
  std::vector<std::int32_t> sample(const float*, std::size_t rows, std::size_t vocab,
                                   const std::vector<sampling::SamplingParams>& params,
                                   const std::vector<float>& u) override {
    sampling::checkBatch(rows, params, u);
    EXPECT_EQ(vocab, 40u);
    calls.fetch_add(1);
    max_rows = std::max(max_rows.load(), rows);
    return std::vector<std::int32_t>(rows, 7);
  }
  std::string name() const override { return "fijo"; }
  std::atomic<int> calls{0};
  std::atomic<std::size_t> max_rows{0};
};

TEST(Server, SorteaConElSamplerQueRecibe) {
  const Weights w = randomWeights(kCfg, 5);
  CpuSeqEngine engine(w, 4);
  FixedSampler sampler;
  Options o;
  o.max_new_tokens = 5;
  std::vector<std::future<Completion>> futures;
  {
    Server srv(engine, nullptr, &sampler);
    for (int c = 0; c < 4; ++c) futures.push_back(srv.submitTokens(prompt(4, c), o));
    for (auto& f : futures) EXPECT_EQ(f.get().tokens, std::vector<std::int32_t>(5, 7));
  }
  EXPECT_GE(sampler.calls.load(), 4 + 4);  // un primer token por request y al menos 4 pasos
  EXPECT_LE(sampler.max_rows.load(), 4u);
}

}  // namespace
}  // namespace tinyllm::server
