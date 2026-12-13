#include <gtest/gtest.h>

#include <random>
#include <string>
#include <vector>

#include "tokenizer/bpe_count.h"
#include "tokenizer/bpe_merge.h"
#include "tokenizer/pretokenize.h"

namespace tk = tinyllm::tokenizer;

namespace {

constexpr std::uint16_t kNew = 300;   // ID del token creado por el merge en los tests
constexpr std::uint16_t kNew2 = 301;  // un segundo merge encima del primero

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

std::uint16_t T(char c) {
  return static_cast<unsigned char>(c);
}

// Oráculo: el merge escrito de la forma más directa, un solo bucle de izquierda a derecha.
Seq mergeOracle(const Seq& in, std::uint32_t a, std::uint32_t b, std::size_t* merged) {
  Seq out;
  *merged = 0;
  const std::size_t n = in.tokens.size();
  for (std::size_t i = 0; i < n;) {
    if (i + 1 < n && in.tokens[i] == a && in.tokens[i + 1] == b && in.limite[i + 1] == 0) {
      out.tokens.push_back(kNew);
      out.limite.push_back(in.limite[i]);
      ++*merged;
      i += 2;
    } else {
      out.tokens.push_back(in.tokens[i]);
      out.limite.push_back(in.limite[i]);
      i += 1;
    }
  }
  return out;
}

}  // namespace

TEST(BpeMerge, ScanExclusivo) {
  const std::vector<std::uint8_t> in = {1, 0, 1, 1, 0};
  std::vector<std::uint32_t> out(in.size());
  EXPECT_EQ(tk::exclusiveScan(in.data(), in.size(), out.data()), 3u);
  EXPECT_EQ(out, (std::vector<std::uint32_t>{0, 1, 1, 2, 3}));
  EXPECT_EQ(tk::exclusiveScan(nullptr, 0, nullptr), 0u);
}

TEST(BpeMerge, ParDistintoSeFusionaEnTodasLasPosiciones) {
  Seq s = fromText("abcab");
  const tk::MergeStats st = tk::mergePair(s.tokens, s.limite, T('a'), T('b'), kNew);
  EXPECT_EQ(s.tokens, (std::vector<std::uint16_t>{kNew, T('c'), kNew}));
  EXPECT_EQ(st.merged, 2u);
  EXPECT_EQ(st.newSize, 3u);
}

TEST(BpeMerge, RachasPorParidad) {
  const auto merged = [](const std::string& text) {
    Seq s = fromText(text);
    tk::mergePair(s.tokens, s.limite, T('a'), T('a'), kNew);
    return s.tokens;
  };
  const std::uint16_t a = T('a');
  EXPECT_EQ(merged("aa"), (std::vector<std::uint16_t>{kNew}));
  EXPECT_EQ(merged("aaa"), (std::vector<std::uint16_t>{kNew, a}));
  EXPECT_EQ(merged("aaaa"), (std::vector<std::uint16_t>{kNew, kNew}));
  EXPECT_EQ(merged("aaaaa"), (std::vector<std::uint16_t>{kNew, kNew, a}));
  EXPECT_EQ(merged("baaab"), (std::vector<std::uint16_t>{T('b'), kNew, a, T('b')}));
}

TEST(BpeMerge, UnLimiteCortaLaRacha) {
  // Tokens a a a a a con un límite antes de la posición 1: trozos "a" | "aaaa".
  // Sin el límite sería (aa)(aa)a; con él, la racha empieza en 1: a (aa)(aa).
  const std::uint16_t a = T('a');
  std::vector<std::uint16_t> tokens(5, a);
  std::vector<std::uint8_t> limite = {1, 1, 0, 0, 0};
  const tk::MergeStats st = tk::mergePair(tokens, limite, a, a, kNew);
  EXPECT_EQ(tokens, (std::vector<std::uint16_t>{a, kNew, kNew}));
  EXPECT_EQ(limite, (std::vector<std::uint8_t>{1, 1, 0}));
  EXPECT_EQ(st.merged, 2u);
}

TEST(BpeMerge, NoFusionaAtravesDeUnLimite) {
  Seq s = fromText("la casa,");  // trozos "la" | " casa" | ","
  const tk::MergeStats st = tk::mergePair(s.tokens, s.limite, T('a'), T(','), kNew);
  EXPECT_EQ(st.merged, 0u);
  EXPECT_EQ(s.tokens.size(), 8u);
}

TEST(BpeMerge, ElTokenFusionadoConservaElLimiteDeSuPrimeraMitad) {
  Seq s = fromText("x ab");  // trozos "x" | " ab"; límites 1 1 0 0
  tk::mergePair(s.tokens, s.limite, T(' '), T('a'), kNew);
  EXPECT_EQ(s.tokens, (std::vector<std::uint16_t>{T('x'), kNew, T('b')}));
  EXPECT_EQ(s.limite, (std::vector<std::uint8_t>{1, 1, 0}));
  tk::mergePair(s.tokens, s.limite, kNew, T('b'), kNew2);  // " a" + "b" -> " ab"
  EXPECT_EQ(s.tokens, (std::vector<std::uint16_t>{T('x'), kNew2}));
  EXPECT_EQ(s.limite, (std::vector<std::uint8_t>{1, 1}));
}

TEST(BpeMerge, SecuenciasCortas) {
  Seq vacia;
  EXPECT_EQ(tk::mergePair(vacia.tokens, vacia.limite, 1, 2, kNew).newSize, 0u);
  Seq uno = fromText("a");
  EXPECT_EQ(tk::mergePair(uno.tokens, uno.limite, T('a'), T('a'), kNew).merged, 0u);
  EXPECT_EQ(uno.tokens.size(), 1u);
}

// Propiedad: las cuatro fases dan exactamente lo mismo que el bucle de izquierda a derecha,
// sobre secuencias aleatorias de un alfabeto chico (muchas rachas) y límites aleatorios.
// Además, para a != b se fusionan tantos pares como cuenta countPairs, y para a == b nunca más.
TEST(BpeMerge, FasesIgualAlOraculo) {
  std::mt19937 rng(7);
  std::uniform_int_distribution<int> letra(0, 2);  // a, b, c
  std::uniform_int_distribution<int> len(0, 60);
  std::bernoulli_distribution corte(0.15);
  std::vector<std::uint32_t> hist(tk::kPairSpace);
  const std::uint16_t a = T('a');
  const std::uint16_t b = T('b');

  for (int caso = 0; caso < 3000; ++caso) {
    Seq s;
    const int n = len(rng);
    for (int i = 0; i < n; ++i) {
      s.tokens.push_back(static_cast<std::uint16_t>(a + letra(rng)));
      s.limite.push_back(i == 0 || corte(rng) ? 1 : 0);
    }
    for (const auto& [x, y] : {std::pair{a, b}, std::pair{a, a}}) {
      tk::countPairs(s.tokens.data(), s.limite.data(), s.tokens.size(), hist.data());
      const std::uint32_t contados = hist[tk::pairKey(x, y)];

      std::size_t esperadoMerges = 0;
      const Seq esperado = mergeOracle(s, x, y, &esperadoMerges);
      Seq obtenido = s;
      const tk::MergeStats st = tk::mergePair(obtenido.tokens, obtenido.limite, x, y, kNew);

      ASSERT_EQ(obtenido.tokens, esperado.tokens) << "caso " << caso;
      ASSERT_EQ(obtenido.limite, esperado.limite) << "caso " << caso;
      ASSERT_EQ(st.merged, esperadoMerges) << "caso " << caso;
      ASSERT_EQ(st.newSize + st.merged, s.tokens.size()) << "caso " << caso;
      if (x != y) {
        ASSERT_EQ(st.merged, contados) << "caso " << caso;
      } else {
        ASSERT_LE(st.merged, contados) << "caso " << caso;
      }
    }
  }
}
