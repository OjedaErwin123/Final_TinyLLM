// Tests del motor cpu-seq con un modelo chico de pesos aleatorios (issue #18). La comparación con
// PyTorch está en test_golden.cpp; aquí se comprueba que las tres formas de usar el motor
// (forward, prefill, decode en batch) son consistentes entre sí y que la interfaz valida.

#include <gtest/gtest.h>

#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

#include "engine/cpu_seq_engine.h"

namespace tinyllm::engine {
namespace {

Weights randomWeights(const ModelConfig& cfg, unsigned seed) {
  std::mt19937 gen(seed);
  std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
  std::vector<float> data(computeLayout(cfg).total);
  for (float& v : data) v = dist(gen);
  return Weights::fromBuffer(cfg, std::move(data));
}

std::vector<std::int32_t> randomTokens(std::size_t n, std::int32_t vocab, unsigned seed) {
  std::mt19937 gen(seed);
  std::uniform_int_distribution<std::int32_t> dist(0, vocab - 1);
  std::vector<std::int32_t> t(n);
  for (auto& x : t) x = dist(gen);
  return t;
}

std::vector<float> row(const std::vector<float>& m, std::size_t r, std::size_t width) {
  return {m.begin() + static_cast<long>(r * width), m.begin() + static_cast<long>((r + 1) * width)};
}

// vocab 50, d 16, 2 capas, 4 cabezas, contexto 24, conv 4.
ModelConfig smallConfig(std::int32_t window) {
  return {50, 16, 2, 4, 24, 4, window};
}

TEST(WeightsFromBuffer, ExigeElTamanoExacto) {
  const ModelConfig cfg = smallConfig(0);
  EXPECT_THROW(Weights::fromBuffer(cfg, std::vector<float>(computeLayout(cfg).total - 1)),
               std::invalid_argument);
}

class EngineConsistency : public ::testing::TestWithParam<int> {};

TEST_P(EngineConsistency, PrefillEsLaUltimaFilaDelForward) {
  const ModelConfig cfg = smallConfig(GetParam());
  CpuSeqEngine engine(randomWeights(cfg, 1), 2);
  const auto tokens = randomTokens(10, cfg.vocab_size, 2);
  const auto all = engine.forward(tokens);
  ASSERT_EQ(all.size(), 10u * 50);
  EXPECT_EQ(engine.prefill(1, tokens), row(all, 9, 50));
  EXPECT_EQ(engine.position(1), 10u);
}

// El criterio central del motor: generar con caché da exactamente lo mismo que recalcular todo.
TEST_P(EngineConsistency, PrefillMasDecodeIgualAlForward) {
  const ModelConfig cfg = smallConfig(GetParam());
  CpuSeqEngine engine(randomWeights(cfg, 3), 1);
  const auto tokens = randomTokens(20, cfg.vocab_size, 4);
  const auto all = engine.forward(tokens);
  const std::size_t prompt = 2;  // más corto que la historia de la convolución
  engine.prefill(0, {tokens.begin(), tokens.begin() + prompt});
  for (std::size_t t = prompt; t < tokens.size(); ++t) {
    EXPECT_EQ(engine.decode({0}, {tokens[t]}), row(all, t, 50)) << "posición " << t;
  }
}

// Un batch de decode con dos secuencias de distinto largo da lo mismo que decodificarlas solas.
TEST_P(EngineConsistency, DecodeEnBatchIgualAPorSeparado) {
  const ModelConfig cfg = smallConfig(GetParam());
  const Weights w = randomWeights(cfg, 5);
  CpuSeqEngine batched(w, 3), alone(w, 3);
  const auto a = randomTokens(7, cfg.vocab_size, 6), b = randomTokens(12, cfg.vocab_size, 7);
  batched.prefill(2, a);
  batched.prefill(0, b);
  alone.prefill(2, a);
  alone.prefill(0, b);
  for (std::int32_t step = 0; step < 5; ++step) {
    const std::int32_t ta = step % 50, tb = (step * 7) % 50;
    const auto both = batched.decode({2, 0}, {ta, tb});
    EXPECT_EQ(row(both, 0, 50), alone.decode({2}, {ta}));
    EXPECT_EQ(row(both, 1, 50), alone.decode({0}, {tb}));
  }
  EXPECT_EQ(batched.position(2), 12u);
  EXPECT_EQ(batched.position(0), 17u);
}

INSTANTIATE_TEST_SUITE_P(Ventanas, EngineConsistency, ::testing::Values(0, 5));

// Un prefill nuevo en un slot usado empieza de cero: da lo mismo que en un motor recién creado.
TEST(CpuSeqEngine, PrefillReiniciaElSlot) {
  const ModelConfig cfg = smallConfig(0);
  const Weights w = randomWeights(cfg, 8);
  CpuSeqEngine used(w, 1), fresh(w, 1);
  used.prefill(0, randomTokens(9, cfg.vocab_size, 9));
  used.decode({0}, {3});
  const auto tokens = randomTokens(4, cfg.vocab_size, 10);
  EXPECT_EQ(used.prefill(0, tokens), fresh.prefill(0, tokens));
  EXPECT_EQ(used.position(0), 4u);
}

TEST(CpuSeqEngine, ValidaLosArgumentos) {
  const ModelConfig cfg = smallConfig(0);
  CpuSeqEngine engine(randomWeights(cfg, 11), 2);
  EXPECT_THROW(engine.prefill(0, {}), std::invalid_argument);
  EXPECT_THROW(engine.prefill(0, std::vector<std::int32_t>(25, 1)), std::invalid_argument);
  EXPECT_THROW(engine.prefill(0, {1, 50}), std::invalid_argument);  // fuera del vocabulario
  EXPECT_THROW(engine.prefill(0, {-1}), std::invalid_argument);
  EXPECT_THROW(engine.prefill(2, {1}), std::invalid_argument);  // slot fuera de rango
  EXPECT_THROW(engine.decode({0}, {1}), std::logic_error);      // sin prefill
  engine.prefill(0, {1, 2});
  engine.prefill(1, {1});
  EXPECT_THROW(engine.decode({0, 0}, {1, 2}), std::invalid_argument);  // slot repetido
  EXPECT_THROW(engine.decode({0, 1}, {1}), std::invalid_argument);     // tamaños distintos
  EXPECT_THROW(engine.decode({}, {}), std::invalid_argument);
  EXPECT_THROW(CpuSeqEngine(randomWeights(cfg, 12), 0), std::invalid_argument);
}

// rewind vuelve la posición atrás: el decode siguiente escribe en esa posición otra vez. Con la
// convolución de ancho 1 (sin historia) los logits son además los de la secuencia original.
TEST(CpuSeqEngine, RewindRepiteElPaso) {
  ModelConfig cfg = smallConfig(0);
  cfg.conv_width = 1;
  CpuSeqEngine engine(randomWeights(cfg, 15), 1);
  engine.prefill(0, randomTokens(10, cfg.vocab_size, 16));
  const auto first = engine.decode({0}, {7});
  EXPECT_EQ(engine.position(0), 11u);
  engine.rewind(0, 10);
  EXPECT_EQ(engine.position(0), 10u);
  EXPECT_EQ(engine.decode({0}, {7}), first);
  EXPECT_THROW(engine.rewind(0, 12), std::invalid_argument);  // no se puede ir hacia adelante
  EXPECT_THROW(engine.rewind(0, 0), std::invalid_argument);
  EXPECT_THROW(engine.rewind(1, 5), std::invalid_argument);
}

TEST(CpuSeqEngine, ContextoLleno) {
  const ModelConfig cfg = smallConfig(0);
  CpuSeqEngine engine(randomWeights(cfg, 13), 1);
  engine.prefill(0, randomTokens(23, cfg.vocab_size, 14));
  engine.decode({0}, {1});  // posición 23, la última
  EXPECT_EQ(engine.position(0), 24u);
  EXPECT_THROW(engine.decode({0}, {1}), std::out_of_range);
}

}  // namespace
}  // namespace tinyllm::engine
