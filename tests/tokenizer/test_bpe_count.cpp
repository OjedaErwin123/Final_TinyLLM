#include <gtest/gtest.h>

#include <random>
#include <string>
#include <vector>

#include "tokenizer/bpe_count.h"
#include "tokenizer/pretokenize.h"

namespace tk = tinyllm::tokenizer;

namespace {

// Tokens iniciales = bytes del texto, con sus límites de pre-tokenización.
struct Seq {
  std::vector<std::uint16_t> tokens;
  std::vector<std::uint8_t> limite;
};

Seq fromText(const std::string& text) {
  Seq s;
  for (unsigned char c : text) s.tokens.push_back(c);
  s.limite = tk::computeBoundaries(text);
  return s;
}

std::vector<std::uint32_t> histOf(const Seq& s) {
  std::vector<std::uint32_t> hist(tk::kPairSpace, 7u);  // basura: countPairs debe limpiarlo
  tk::countPairs(s.tokens.data(), s.limite.data(), s.tokens.size(), hist.data());
  return hist;
}

std::uint32_t countOf(const std::vector<std::uint32_t>& hist, char a, char b) {
  return hist[tk::pairKey(static_cast<unsigned char>(a), static_cast<unsigned char>(b))];
}

std::uint64_t total(const std::vector<std::uint32_t>& hist) {
  std::uint64_t t = 0;
  for (std::uint32_t c : hist) t += c;
  return t;
}

}  // namespace

TEST(BpeCount, ClaveIdaYVuelta) {
  EXPECT_EQ(tk::pairKey(0, 0), 0u);
  EXPECT_EQ(tk::pairKey(1023, 1023), tk::kPairSpace - 1);
  const std::uint32_t k = tk::pairKey(300, 17);
  EXPECT_EQ(tk::keyLeft(k), 300u);
  EXPECT_EQ(tk::keyRight(k), 17u);
}

TEST(BpeCount, CuentaParesDentroDeUnTrozo) {
  const auto hist = histOf(fromText("abcab"));
  EXPECT_EQ(countOf(hist, 'a', 'b'), 2u);
  EXPECT_EQ(countOf(hist, 'b', 'c'), 1u);
  EXPECT_EQ(countOf(hist, 'c', 'a'), 1u);
  EXPECT_EQ(total(hist), 4u);  // n - 1 pares, ninguno cruza un límite
}

TEST(BpeCount, ConteoSolapado) {
  EXPECT_EQ(countOf(histOf(fromText("aaa")), 'a', 'a'), 2u);
  EXPECT_EQ(countOf(histOf(fromText("aaaa")), 'a', 'a'), 3u);
}

TEST(BpeCount, NoCuentaParesQueCruzanUnLimite) {
  // Trozos: "la" | " casa" | ","
  const auto hist = histOf(fromText("la casa,"));
  EXPECT_EQ(countOf(hist, 'a', ' '), 0u);  // "la" | " casa"
  EXPECT_EQ(countOf(hist, 'a', ','), 0u);  // " casa" | ","
  EXPECT_EQ(countOf(hist, ' ', 'c'), 1u);
  EXPECT_EQ(countOf(hist, 'a', 's'), 1u);
  EXPECT_EQ(total(hist), 5u);  // l-a, ' '-c, c-a, a-s, s-a
}

TEST(BpeCount, SecuenciasCortas) {
  EXPECT_EQ(total(histOf(fromText(""))), 0u);
  EXPECT_EQ(total(histOf(fromText("x"))), 0u);
  std::vector<std::uint32_t> hist(tk::kPairSpace, 0u);
  EXPECT_EQ(tk::selectBest(hist.data()).count, 0u);  // histograma vacío
}

TEST(BpeCount, GanaLaMayorCuenta) {
  // Trozos "abab" | " dedede": (d, e) cuenta 3 y (a, b) 2; gana (d, e) aunque su clave sea mayor.
  const auto best = tk::selectBest(histOf(fromText("abab dedede")).data());
  EXPECT_EQ(best.key, tk::pairKey('d', 'e'));
  EXPECT_EQ(best.count, 3u);
}

TEST(BpeCount, EmpateSeDesempataPorMenorClave) {
  // Trozos "xyxy" | " bcbc": (x, y) y (b, c) cuentan 2 cada uno; el resto, 1. Gana (b, c)
  // por menor clave ('b' < 'x') aunque (x, y) aparezca primero en el texto.
  const auto best = tk::selectBest(histOf(fromText("xyxy bcbc")).data());
  EXPECT_EQ(best.key, tk::pairKey('b', 'c'));
  EXPECT_EQ(best.count, 2u);
}

// El empaquetado de 64 bits debe ordenar exactamente igual que "mayor cuenta, luego menor
// clave". Se compara contra una búsqueda directa sobre histogramas aleatorios dispersos.
TEST(BpeCount, EmpaquetadoEquivaleAlCriterio) {
  std::mt19937 rng(2026);
  std::uniform_int_distribution<std::uint32_t> anyKey(0, tk::kPairSpace - 1);
  std::uniform_int_distribution<std::uint32_t> smallCount(1, 5);  // muchos empates
  std::vector<std::uint32_t> hist(tk::kPairSpace);
  for (int caso = 0; caso < 50; ++caso) {
    std::fill(hist.begin(), hist.end(), 0u);
    std::uint32_t wantKey = 0;
    std::uint32_t wantCount = 0;
    for (int k = 0; k < 200; ++k) {
      const std::uint32_t key = anyKey(rng);
      hist[key] = smallCount(rng);
    }
    for (std::uint32_t key = 0; key < tk::kPairSpace; ++key) {
      if (hist[key] > wantCount) {  // estricto: ante empate se queda la menor clave
        wantCount = hist[key];
        wantKey = key;
      }
    }
    const tk::PairCount got = tk::selectBest(hist.data());
    ASSERT_EQ(got.count, wantCount) << "caso " << caso;
    ASSERT_EQ(got.key, wantKey) << "caso " << caso;
  }
}

TEST(BpeCount, EmpaquetadoIdaYVuelta) {
  for (std::uint32_t count : {1u, 2u, 1000u, 0xFFFFFFFEu}) {
    for (std::uint32_t key : {0u, 12345u, tk::kPairSpace - 1}) {
      const std::uint64_t p = tk::packCandidate(count, key);
      EXPECT_EQ(tk::unpackCount(p), count);
      EXPECT_EQ(tk::unpackKey(p), key);
    }
  }
}
