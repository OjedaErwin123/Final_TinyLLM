#include <gtest/gtest.h>

#include <fstream>
#include <iterator>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "tokenizer/bpe_train.h"
#include "tokenizer/tokenizer.h"

namespace tk = tinyllm::tokenizer;

namespace {

std::uint16_t T(char c) {
  return static_cast<unsigned char>(c);
}

using Tokens = std::vector<std::uint16_t>;

const char* kParrafo =
    "En un lugar de la Mancha, de cuyo nombre no quiero acordarme, no ha mucho tiempo que "
    "vivía un hidalgo de los de lanza en astillero, adarga antigua, rocín flaco y galgo "
    "corredor.\n¿Qué dice vuestra merced? —dijo Sancho—. ¡Ay, señor!\n";

std::string corpusSlice(std::size_t bytes) {
  std::ifstream in(std::string(TINYLLM_DATA_DIR) + "/corpus.txt", std::ios::binary);
  std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  return text.substr(0, bytes);
}

}  // namespace

TEST(Tokenizer, SinMergesSonLosBytes) {
  const tk::Tokenizer tok({});
  EXPECT_EQ(tok.vocabSize(), 256u);
  EXPECT_EQ(tok.encode("añ"), (Tokens{T('a'), 0xC3, 0xB1}));
}

TEST(Tokenizer, EjemploClasico) {
  const tk::Tokenizer tok({{'a', 'a'}, {'a', 'b'}, {256, 257}});
  EXPECT_EQ(tok.encode("aaabdaaabac"), (Tokens{258, T('d'), 258, T('a'), T('c')}));
}

// El orden lo decide el rango, no la posición: con (b,c) de rango 0 y (a,b) de rango 1,
// "abc" queda a(bc), aunque (a,b) aparezca primero.
TEST(Tokenizer, MandaElRangoNoLaPosicion) {
  const tk::Tokenizer tok({{'b', 'c'}, {'a', 'b'}});
  EXPECT_EQ(tok.encode("abc"), (Tokens{T('a'), 256}));
}

TEST(Tokenizer, NoFusionaAtravesDeUnLimite) {
  const tk::Tokenizer tok({{'a', ' '}});  // el merge existe, pero cruza un límite en "a b"
  EXPECT_EQ(tok.encode("a b"), (Tokens{T('a'), T(' '), T('b')}));
}

// Propiedad central del issue #11: el encode por trozos y por rango da EXACTAMENTE la
// secuencia que produjo el entrenamiento, que aplica los merges en orden sobre todo el texto.
// Se usa un tramo del corpus real.
TEST(Tokenizer, EncodeDelCorpusIgualAlEntrenamiento) {
  const std::string text = corpusSlice(60000);
  ASSERT_EQ(text.size(), 60000u) << "no se encontró data/corpus.txt";
  const tk::TrainResult trained = tk::trainBpe(text, 200);
  const tk::Tokenizer tok(trained.merges);
  EXPECT_EQ(tok.encode(text), trained.tokens);
}

TEST(Tokenizer, DecodeDeEncodeEsLaIdentidad) {
  const tk::Tokenizer tok(tk::trainBpe(kParrafo, 80).merges);
  const std::vector<std::string> piezas = {"a", "e", "o", " ",  "\n",  ",",    "¿",    "?",
                                           "á", "ñ", "—", "de", " la", "\x80", "\xC3", "😀"};
  std::mt19937 rng(11);
  std::uniform_int_distribution<std::size_t> pick(0, piezas.size() - 1);
  std::uniform_int_distribution<int> len(0, 50);
  for (int caso = 0; caso < 1000; ++caso) {
    std::string text;
    for (int k = len(rng); k > 0; --k) text += piezas[pick(rng)];
    ASSERT_EQ(tok.decode(tok.encode(text)), text) << "caso " << caso;
  }
}

TEST(Tokenizer, DecodeRechazaIdsFueraDelVocabulario) {
  const tk::Tokenizer tok({{'a', 'b'}});  // vocabulario 0..256
  EXPECT_EQ(tok.decode({256}), "ab");
  EXPECT_THROW(tok.decode({257}), std::out_of_range);
}

TEST(Tokenizer, ArchivoDeTokensEsLittleEndian) {
  const std::string path = testing::TempDir() + "tinyllm_tokens.bin";
  const Tokens tokens = {1, 256, 1023};
  tk::writeTokens(path, tokens);

  std::ifstream in(path, std::ios::binary);
  const std::string raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  EXPECT_EQ(raw, std::string("\x01\x00\x00\x01\xFF\x03", 6));
  EXPECT_EQ(tk::readTokens(path), tokens);
}

TEST(Tokenizer, ArchivoDeTokensImparSeRechaza) {
  const std::string path = testing::TempDir() + "tinyllm_impar.bin";
  std::ofstream(path, std::ios::binary) << "abc";
  EXPECT_THROW(tk::readTokens(path), std::runtime_error);
}

TEST(Tokenizer, SplitPorPosicion) {
  Tokens tokens(10);
  for (std::size_t i = 0; i < tokens.size(); ++i) tokens[i] = static_cast<std::uint16_t>(i);
  const tk::Split a = tk::splitTrainVal(tokens, 0.1);
  EXPECT_EQ(a.train.size(), 9u);
  EXPECT_EQ(a.val, (Tokens{9}));  // el final del texto, no una muestra al azar
  const tk::Split b = tk::splitTrainVal(tokens, 0.25);
  EXPECT_EQ(b.train.size(), 8u);  // floor(2.5) = 2 tokens de validación
  EXPECT_THROW(tk::splitTrainVal(tokens, 0.0), std::invalid_argument);
  EXPECT_THROW(tk::splitTrainVal(tokens, 1.0), std::invalid_argument);
}
