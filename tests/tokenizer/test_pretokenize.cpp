#include <gtest/gtest.h>

#include <random>
#include <string>
#include <vector>

#include "tokenizer/pretokenize.h"

namespace tk = tinyllm::tokenizer;

namespace {
std::vector<std::string> chunksOf(std::string_view text) {
  std::vector<std::string> out;
  for (std::string_view c : tk::splitChunks(text)) out.emplace_back(c);
  return out;
}
using Chunks = std::vector<std::string>;
}  // namespace

// Ejemplos de ADR-0004.
TEST(Pretokenize, EjemplosDelAdr) {
  EXPECT_EQ(chunksOf(" Mancha,"), (Chunks{" Mancha", ","}));
  EXPECT_EQ(chunksOf("—dijo"), (Chunks{"—", "dijo"}));
  EXPECT_EQ(chunksOf(" ¿qué?"), (Chunks{" ¿", "qué", "?"}));
}

TEST(Pretokenize, ElEspacioSePegaALoQueSigue) {
  EXPECT_EQ(chunksOf("En un lugar"), (Chunks{"En", " un", " lugar"}));
  EXPECT_EQ(chunksOf("a  b"), (Chunks{"a", " ", " b"}));  // dos espacios: dos trozos
}

TEST(Pretokenize, ElSaltoDeLineaVaSolo) {
  EXPECT_EQ(chunksOf("fin.\nOtro"), (Chunks{"fin", ".", "\n", "Otro"}));
  EXPECT_EQ(chunksOf("a\n\nb"), (Chunks{"a", "\n", "\n", "b"}));
  EXPECT_EQ(chunksOf(" \n "), (Chunks{" ", "\n", " "}));
}

TEST(Pretokenize, LetrasConTildeYDigitosSonLetra) {
  EXPECT_EQ(chunksOf(" niño año1605"), (Chunks{" niño", " año1605"}));
  EXPECT_EQ(chunksOf("CAPÍTULO"), (Chunks{"CAPÍTULO"}));
}

TEST(Pretokenize, PuntuacionSeguidaQuedaJunta) {
  EXPECT_EQ(chunksOf("¡Ay!—"), (Chunks{"¡", "Ay", "!—"}));
  EXPECT_EQ(chunksOf("«Sancho»"), (Chunks{"«", "Sancho", "»"}));
}

TEST(Pretokenize, CasosBorde) {
  EXPECT_TRUE(tk::splitChunks("").empty());
  EXPECT_EQ(chunksOf("x"), (Chunks{"x"}));
  EXPECT_EQ(tk::computeBoundaries("ab").at(0), 1);  // posición 0: siempre límite
}

TEST(Pretokenize, NuncaParteUnCaracterMultibyte) {
  const std::string text = "á—€😀ñ";  // 2, 3, 3, 4 y 2 bytes
  const std::vector<std::uint8_t> limite = tk::computeBoundaries(text);
  for (std::size_t i = 0; i < text.size(); ++i) {
    if (tk::isContinuation(static_cast<std::uint8_t>(text[i]))) {
      EXPECT_EQ(limite[i], 0) << "límite dentro de un carácter, byte " << i;
    }
  }
}

// Propiedades sobre texto aleatorio (incluido UTF-8 inválido):
//  1. concatenar los trozos devuelve el texto original;
//  2. splitChunks y computeBoundaries coinciden;
//  3. ningún límite cae en un byte de continuación.
TEST(Pretokenize, PropiedadesSobreTextoAleatorio) {
  const std::vector<std::string> piezas = {"a", "Z", "7", " ", "\n", ",",  "¿",    "?",   "á",
                                           "ñ", "—", "«", "€", "😀", "\t", "\x80", "\xC3"};
  std::mt19937 rng(12345);
  std::uniform_int_distribution<std::size_t> pick(0, piezas.size() - 1);
  std::uniform_int_distribution<int> len(0, 40);
  for (int caso = 0; caso < 2000; ++caso) {
    std::string text;
    for (int k = len(rng); k > 0; --k) text += piezas[pick(rng)];

    std::string joined;
    for (std::string_view c : tk::splitChunks(text)) joined += c;
    ASSERT_EQ(joined, text) << "caso " << caso;

    const std::vector<std::uint8_t> limite = tk::computeBoundaries(text);
    std::size_t inicios = 0;
    for (std::size_t i = 0; i < text.size(); ++i) {
      inicios += limite[i];
      if (i > 0 && tk::isContinuation(static_cast<std::uint8_t>(text[i]))) {
        ASSERT_EQ(limite[i], 0) << "caso " << caso << ", byte " << i;
      }
    }
    ASSERT_EQ(inicios, tk::splitChunks(text).size()) << "caso " << caso;
  }
}
