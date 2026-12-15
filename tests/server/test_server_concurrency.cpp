// Tests de concurrencia del servidor (issue #22). Corren también con ThreadSanitizer en el CI.
// Si un bug deja un future sin respuesta o el apagado no termina, ctest corta el test por TIMEOUT.

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <future>
#include <mutex>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

#include "engine/cpu_seq_engine.h"
#include "generation/generate.h"
#include "server/server.h"

namespace tinyllm::server {
namespace {

using engine::CpuSeqEngine;
using engine::ModelConfig;
using engine::Weights;

constexpr ModelConfig kCfg{40, 16, 2, 4, 24, 4, 0};

Weights randomWeights(unsigned seed) {
  std::mt19937 gen(seed);
  std::uniform_real_distribution<float> dist(-0.3f, 0.3f);
  std::vector<float> data(engine::computeLayout(kCfg).total);
  for (float& v : data) v = dist(gen);
  return Weights::fromBuffer(kCfg, std::move(data));
}

// Request número k del cliente c: largos y parámetros variados, todos deterministas.
struct Spec {
  std::vector<std::int32_t> prompt;
  Options options;
};

Spec spec(int client, int k) {
  Spec s;
  const std::size_t len = 1 + static_cast<std::size_t>(client * 5 + k * 3) % 20;
  for (std::size_t i = 0; i < len; ++i) {
    s.prompt.push_back(static_cast<std::int32_t>((i * 11 + static_cast<std::size_t>(client)) % 40));
  }
  s.options.max_new_tokens = 1 + static_cast<std::size_t>(client + k * 2) % 9;
  s.options.params = (k % 2 == 0) ? sampling::SamplingParams{true, 1.0f, 0, 1.0f}
                                  : sampling::SamplingParams{false, 1.1f, 8, 0.9f};
  s.options.seed = static_cast<std::uint64_t>(client * 1000 + k);
  return s;
}

generation::Result expected(const Weights& w, const Spec& s, std::uint64_t id) {
  CpuSeqEngine alone(w, 1);
  generation::Request r;
  r.prompt = s.prompt;
  r.max_new_tokens = s.options.max_new_tokens;
  r.params = s.options.params;
  r.seed = s.options.seed;
  r.request_id = id;
  return generation::generate(alone, 0, r);
}

// Criterio del issue: N clientes × M requests, cada uno respondido exactamente una vez. Además,
// cada respuesta es la que daría generate con su request_id: el intercalado de los clientes y la
// composición del batch no la cambian.
TEST(ServerConcurrency, CadaRequestSeRespondeUnaVezYBien) {
  constexpr int kClients = 8, kPerClient = 12;
  const Weights w = randomWeights(1);
  CpuSeqEngine engine(w, 4);
  Server server(engine, nullptr);

  struct Answer {
    int client, k;
    Completion c;
  };
  std::mutex answers_mutex;
  std::vector<Answer> answers;
  std::atomic<bool> stop_reader{false};
  std::atomic<std::int64_t> reads{0};

  // Un lector de métricas en paralelo, como el impresor: TSan vigila que no haya carreras.
  std::thread reader([&] {
    while (!stop_reader.load()) {
      const Metrics& m = server.metrics();
      EXPECT_LE(m.in_flight.load(), 4);
      reads.fetch_add(m.tokens_generated.load() >= 0 ? 1 : 0);
      (void)server.queued();
      std::this_thread::yield();
    }
  });

  std::vector<std::thread> clients;
  for (int c = 0; c < kClients; ++c) {
    clients.emplace_back([&, c] {
      std::vector<std::future<Completion>> pending;
      for (int k = 0; k < kPerClient; ++k) {
        const Spec s = spec(c, k);
        pending.push_back(server.submitTokens(s.prompt, s.options));
      }
      for (int k = 0; k < kPerClient; ++k) {
        Completion completion = pending[static_cast<std::size_t>(k)].get();
        std::lock_guard<std::mutex> lock(answers_mutex);
        answers.push_back({c, k, std::move(completion)});
      }
    });
  }
  for (std::thread& t : clients) t.join();
  stop_reader = true;
  reader.join();

  ASSERT_EQ(answers.size(), static_cast<std::size_t>(kClients * kPerClient));
  std::vector<std::uint64_t> ids;
  for (const Answer& a : answers) ids.push_back(a.c.id);
  std::sort(ids.begin(), ids.end());
  EXPECT_EQ(std::adjacent_find(ids.begin(), ids.end()), ids.end()) << "un ID respondido dos veces";
  EXPECT_EQ(ids.front(), 0u);
  EXPECT_EQ(ids.back(), static_cast<std::uint64_t>(kClients * kPerClient - 1));

  for (const Answer& a : answers) {
    const Spec s = spec(a.client, a.k);
    EXPECT_EQ(a.c.prompt_tokens, s.prompt) << "cliente " << a.client << ", request " << a.k;
    const generation::Result want = expected(w, s, a.c.id);
    EXPECT_EQ(a.c.tokens, want.tokens) << "cliente " << a.client << ", request " << a.k;
    EXPECT_EQ(a.c.reason, want.reason);
  }

  const Metrics& m = server.metrics();
  EXPECT_EQ(m.submitted.load(), kClients * kPerClient);
  EXPECT_EQ(m.completed.load(), kClients * kPerClient);
  EXPECT_EQ(m.in_flight.load(), 0);
  EXPECT_GT(reads.load(), 0);
  std::int64_t tokens = 0;
  for (const Answer& a : answers) tokens += static_cast<std::int64_t>(a.c.tokens.size());
  EXPECT_EQ(m.tokens_generated.load(), tokens);
}

// Criterio del issue: apagar con requests en vuelo no se cuelga. Los clientes siguen enviando
// mientras otro hilo apaga: lo aceptado antes del cierre se responde entero, lo que llega después
// se rechaza en submit, y nada queda sin resolver.
TEST(ServerConcurrency, ApagarConRequestsEnVueloNoSeCuelga) {
  constexpr int kClients = 6, kPerClient = 40;
  CpuSeqEngine engine(randomWeights(2), 3);
  Server server(engine, nullptr);

  std::atomic<int> accepted{0}, rejected{0}, answered{0};
  std::atomic<bool> go{false};
  std::vector<std::thread> clients;
  for (int c = 0; c < kClients; ++c) {
    clients.emplace_back([&, c] {
      while (!go.load()) std::this_thread::yield();
      std::vector<std::future<Completion>> pending;
      for (int k = 0; k < kPerClient; ++k) {
        const Spec s = spec(c, k);
        try {
          pending.push_back(server.submitTokens(s.prompt, s.options));
          accepted.fetch_add(1);
        } catch (const std::runtime_error&) {
          rejected.fetch_add(1);  // el servidor ya estaba apagado
        }
      }
      for (auto& f : pending) {
        f.get();
        answered.fetch_add(1);
      }
    });
  }
  go = true;
  while (accepted.load() < 20) std::this_thread::yield();  // que haya trabajo en vuelo
  server.shutdown();
  for (std::thread& t : clients) t.join();

  EXPECT_EQ(accepted.load() + rejected.load(), kClients * kPerClient);
  EXPECT_EQ(answered.load(), accepted.load());
  EXPECT_EQ(server.metrics().completed.load(), accepted.load());
  EXPECT_EQ(server.metrics().in_flight.load(), 0);
}

// El destructor apaga igual que shutdown: los futures obtenidos antes siguen siendo válidos y
// tienen su respuesta aunque el servidor ya no exista.
TEST(ServerConcurrency, ElDestructorTerminaLoPendiente) {
  CpuSeqEngine engine(randomWeights(3), 2);
  std::vector<std::future<Completion>> pending;
  {
    Server server(engine, nullptr);
    for (int k = 0; k < 10; ++k) {
      const Spec s = spec(0, k);
      pending.push_back(server.submitTokens(s.prompt, s.options));
    }
  }  // ~Server
  for (auto& f : pending) {
    ASSERT_EQ(f.wait_for(std::chrono::seconds(0)), std::future_status::ready);
    EXPECT_FALSE(f.get().tokens.empty());
  }
}

}  // namespace
}  // namespace tinyllm::server
