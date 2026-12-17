// Tests de la carga de prueba del servidor (issue #38): prompts sacados del corpus, percentiles y
// resumen de un lote.

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "server/workload.h"

namespace tinyllm::server {
namespace {

bool isSpace(char c) {
  return c == ' ' || c == '\n' || c == '\r' || c == '\t';
}

TEST(PromptsFromText, NoCortaPalabrasYRespetaElLargo) {
  const std::string text = "En un lugar de la Mancha, de cuyo nombre no quiero acordarme, no ha "
                           "mucho tiempo que vivía un hidalgo de los de lanza en astillero.";
  const auto prompts = promptsFromText(text, 4, 20);
  ASSERT_EQ(prompts.size(), 4u);
  for (const std::string& p : prompts) {
    EXPECT_FALSE(p.empty());
    EXPECT_LE(p.size(), 20u);
    EXPECT_FALSE(isSpace(p.front()));
    EXPECT_FALSE(isSpace(p.back()));
    const std::size_t at = text.find(p);
    ASSERT_NE(at, std::string::npos) << p;  // es un trozo contiguo del texto
    EXPECT_TRUE(at == 0 || isSpace(text[at - 1])) << "empieza a mitad de palabra: " << p;
    const std::size_t end = at + p.size();
    EXPECT_TRUE(end == text.size() || isSpace(text[end])) << "corta una palabra: " << p;
  }
}

// UTF-8 válido: cada byte inicial va seguido de la cantidad justa de bytes 10xxxxxx.
bool validUtf8(const std::string& s) {
  for (std::size_t i = 0; i < s.size();) {
    const auto b = static_cast<unsigned char>(s[i]);
    const std::size_t len = b < 0x80 ? 1 : (b >> 5) == 0x6 ? 2 : (b >> 4) == 0xE ? 3 : 0;
    if (len == 0 || i + len > s.size()) return false;
    for (std::size_t k = 1; k < len; ++k) {
      if ((static_cast<unsigned char>(s[i + k]) >> 6) != 0x2) return false;
    }
    i += len;
  }
  return true;
}

TEST(PromptsFromText, NoParteCaracteresUtf8) {
  // Con límites de 1 a 12 bytes, los cortes caen en todas las posiciones, también entre los dos
  // bytes de "í", "ñ" y "ó".
  const std::string text = "vivía señoría acción pequeño niño corazón";
  for (std::size_t chars = 1; chars <= 12; ++chars) {
    try {
      for (const std::string& p : promptsFromText(text, 6, chars)) {
        EXPECT_TRUE(validUtf8(p)) << "chars=" << chars << ": " << p;
      }
    } catch (const std::invalid_argument&) {
      EXPECT_LT(chars, 5u);  // la palabra más corta, "niño", ocupa 5 bytes
    }
  }
}

TEST(PromptsFromText, EmpiezanEnLugaresDistintos) {
  std::string text;
  for (int i = 0; i < 200; ++i) text += "palabra" + std::to_string(i) + " ";
  const auto prompts = promptsFromText(text, 16, 40);
  for (std::size_t i = 1; i < prompts.size(); ++i) EXPECT_NE(prompts[i], prompts[i - 1]);
}

TEST(PromptsFromText, SaltaPalabrasMasLargasQueElLimite) {
  const auto prompts = promptsFromText("supercalifragilistico sol", 1, 5);
  ASSERT_EQ(prompts.size(), 1u);
  EXPECT_EQ(prompts[0], "sol");
  // Si después del punto de partida no queda ninguna que entre, sigue desde el principio.
  const auto wrapped = promptsFromText("sol supercalifragilistico", 2, 5);
  EXPECT_EQ(wrapped[1], "sol");
}

TEST(PromptsFromText, RechazaEntradasInvalidas) {
  EXPECT_THROW(promptsFromText("hola mundo", 0, 10), std::invalid_argument);
  EXPECT_THROW(promptsFromText("hola mundo", 1, 0), std::invalid_argument);
  EXPECT_THROW(promptsFromText("anticonstitucional", 1, 5), std::invalid_argument);
  EXPECT_THROW(promptsFromText("", 1, 5), std::invalid_argument);
}

TEST(Percentile, InterpolaEntreVecinos) {
  EXPECT_DOUBLE_EQ(percentile({3, 1, 2}, 0.5), 2.0);
  EXPECT_DOUBLE_EQ(percentile({1, 2, 3, 4}, 0.5), 2.5);
  EXPECT_DOUBLE_EQ(percentile({10, 20}, 0.95), 19.5);
  EXPECT_DOUBLE_EQ(percentile({7}, 0.95), 7.0);
  EXPECT_DOUBLE_EQ(percentile({1, 2, 3}, 0.0), 1.0);
  EXPECT_DOUBLE_EQ(percentile({1, 2, 3}, 1.0), 3.0);
  EXPECT_THROW(percentile({}, 0.5), std::invalid_argument);
  EXPECT_THROW(percentile({1}, 1.5), std::invalid_argument);
}

TEST(Summarize, SumaTokensYCalculaThroughputYPercentiles) {
  std::vector<Completion> done(2);
  done[0].prompt_tokens = {1, 2, 3};
  done[0].tokens = {4, 5};
  done[0].queue_ms = 1;
  done[0].first_token_ms = 10;
  done[0].total_ms = 100;
  done[1].prompt_tokens = {1};
  done[1].tokens = {6, 7, 8, 9};
  done[1].queue_ms = 3;
  done[1].first_token_ms = 20;
  done[1].total_ms = 200;
  const LoadSummary s = summarize(done, 500);
  EXPECT_EQ(s.requests, 2u);
  EXPECT_EQ(s.prompt_tokens, 4u);
  EXPECT_EQ(s.generated_tokens, 6u);
  EXPECT_DOUBLE_EQ(s.tokens_per_s, 12.0);  // 6 tokens en 0,5 s
  EXPECT_DOUBLE_EQ(s.queue_p50, 2.0);
  EXPECT_DOUBLE_EQ(s.first_token_p95, 19.5);
  EXPECT_DOUBLE_EQ(s.total_p95, 195.0);
}

TEST(Summarize, LoteVacio) {
  const LoadSummary s = summarize({}, 10);
  EXPECT_EQ(s.requests, 0u);
  EXPECT_DOUBLE_EQ(s.tokens_per_s, 0.0);
}

}  // namespace
}  // namespace tinyllm::server
