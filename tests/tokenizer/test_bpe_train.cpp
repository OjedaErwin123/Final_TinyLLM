#include <gtest/gtest.h>

#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "tokenizer/bpe_train.h"
#include "tokenizer/pretokenize.h"

namespace tk = tinyllm::tokenizer;

namespace {

std::uint16_t T(char c) {
  return static_cast<unsigned char>(c);
}

std::string decode(const std::vector<std::uint16_t>& tokens,
                   const std::vector<std::string>& vocab) {
  std::string out;
  for (std::uint16_t t : tokens) out += vocab.at(t);
  return out;
}

const char* kParrafo =
    "En un lugar de la Mancha, de cuyo nombre no quiero acordarme, no ha mucho tiempo que "
    "vivía un hidalgo de los de lanza en astillero, adarga antigua, rocín flaco y galgo "
    "corredor.\n¿Qué dice vuestra merced? —dijo Sancho—. ¡Ay, señor!\n";

}  // namespace

// Ejemplo clásico de BPE, en un solo trozo (sin espacios):
//   aaabdaaabac: (a,a) cuenta 4 (con solapados) -> Z;  Z a b d Z a b a c
//   (Z,a) y (a,b) cuentan 2: gana (a,b) por menor clave -> Y;  Z Y d Z Y a c
//   (Z,Y) cuenta 2 -> X;  X d X a c
TEST(BpeTrain, EjemploClasico) {
  const tk::TrainResult r = tk::trainBpe("aaabdaaabac", 3);
  ASSERT_EQ(r.merges.size(), 3u);
  EXPECT_EQ(r.merges[0].left, T('a'));
  EXPECT_EQ(r.merges[0].right, T('a'));
  EXPECT_EQ(r.merges[1].left, T('a'));
  EXPECT_EQ(r.merges[1].right, T('b'));
  EXPECT_EQ(r.merges[2].left, 256);
  EXPECT_EQ(r.merges[2].right, 257);
  EXPECT_EQ(r.tokens, (std::vector<std::uint16_t>{258, T('d'), 258, T('a'), T('c')}));
  EXPECT_EQ(r.steps[0].count, 4u);   // cuenta con solapados
  EXPECT_EQ(r.steps[0].merged, 2u);  // pero solo se fusionan 2
}

TEST(BpeTrain, SeDetieneSiNingunParSeRepite) {
  const tk::TrainResult r = tk::trainBpe("abcdef", 10);
  EXPECT_TRUE(r.merges.empty());
  EXPECT_EQ(r.tokens.size(), 6u);
}

TEST(BpeTrain, RechazaMasDe768Merges) {
  EXPECT_THROW(tk::trainBpe("aa", 769), std::invalid_argument);
}

// La secuencia final decodificada es el texto original, y ningún token cruza un límite:
// los bytes de cada token del vocabulario forman un solo trozo de pre-tokenización.
TEST(BpeTrain, InvariantesSobreTextoReal) {
  const std::string text = kParrafo;
  const tk::TrainResult r = tk::trainBpe(text, 60);
  const std::vector<std::string> vocab = tk::buildVocab(r.merges);
  EXPECT_EQ(decode(r.tokens, vocab), text);
  EXPECT_LT(r.tokens.size(), text.size());
  for (std::size_t id = tk::kByteVocab; id < vocab.size(); ++id) {
    EXPECT_EQ(tk::splitChunks(vocab[id]).size(), 1u) << "token " << id << " cruza un límite";
  }
  for (const tk::MergeStep& s : r.steps) {
    EXPECT_GE(s.count, 2u);
    EXPECT_LE(s.merged, s.count);
  }
}

TEST(BpeTrain, EsDeterminista) {
  const tk::TrainResult a = tk::trainBpe(kParrafo, 40);
  const tk::TrainResult b = tk::trainBpe(kParrafo, 40);
  ASSERT_EQ(a.merges.size(), b.merges.size());
  for (std::size_t i = 0; i < a.merges.size(); ++i) {
    EXPECT_EQ(a.merges[i].left, b.merges[i].left);
    EXPECT_EQ(a.merges[i].right, b.merges[i].right);
  }
}

TEST(BpeTrain, VocabularioConcatenaLosMerges) {
  const std::vector<std::string> vocab = tk::buildVocab({{'a', 'b'}, {256, 'c'}});
  ASSERT_EQ(vocab.size(), 258u);
  EXPECT_EQ(vocab['a'], "a");
  EXPECT_EQ(vocab[256], "ab");
  EXPECT_EQ(vocab[257], "abc");
}

TEST(BpeTrain, EscapaBytesParaElComentario) {
  EXPECT_EQ(tk::escapeBytes("a\nb"), "a\\nb");
  EXPECT_EQ(tk::escapeBytes("\"#\\"), "\\\"#\\\\");
  EXPECT_EQ(tk::escapeBytes(std::string(1, '\x01')), "\\x01");
  EXPECT_EQ(tk::escapeBytes(" ñ"), " ñ");
}

TEST(BpeTrain, ArchivoIdaYVuelta) {
  const tk::TrainResult r = tk::trainBpe(kParrafo, 50);
  std::stringstream file;
  tk::writeMerges(file, r.merges);
  const std::vector<tk::Merge> back = tk::readMerges(file);
  ASSERT_EQ(back.size(), r.merges.size());
  for (std::size_t i = 0; i < back.size(); ++i) {
    EXPECT_EQ(back[i].left, r.merges[i].left);
    EXPECT_EQ(back[i].right, r.merges[i].right);
  }
}

TEST(BpeTrain, ArchivoConComentarioYNumeral) {
  std::stringstream file("tinyllm-bpe 1 2\n35 35\t# \"##\"\n256 35 # \"###\"\n");
  const std::vector<tk::Merge> m = tk::readMerges(file);
  ASSERT_EQ(m.size(), 2u);
  EXPECT_EQ(m[1].left, 256);
  EXPECT_EQ(m[1].right, 35);
}

TEST(BpeTrain, ArchivoInvalidoSeRechaza) {
  const auto rejects = [](const std::string& content) {
    std::stringstream file(content);
    EXPECT_THROW(tk::readMerges(file), std::runtime_error) << content;
  };
  rejects("");
  rejects("otro-formato 1 0\n");
  rejects("tinyllm-bpe 2 0\n");
  rejects("tinyllm-bpe 1 2\n97 98\n");     // faltan merges
  rejects("tinyllm-bpe 1 1\n256 98\n");    // 256 todavía no existe
  rejects("tinyllm-bpe 1 1\n97\n");        // línea incompleta
  rejects("tinyllm-bpe 1 1\n97 98 99\n");  // sobra un número
  rejects("tinyllm-bpe 1 769\n");          // vocabulario > 1024
}

// Un token BPE puede ser medio carácter: el comentario tiene que escapar esos bytes sueltos
// para que el archivo de merges sea UTF-8 válido (lo lee Python y lo muestra GitHub).
TEST(BpeTrain, EscapaUtf8Incompleto) {
  EXPECT_EQ(tk::escapeBytes("\x80\x94"), "\\x80\\x94");  // "—" sin su primer byte
  EXPECT_EQ(tk::escapeBytes(" \xC2"), " \\xC2");         // "¿" sin su segundo byte
  EXPECT_EQ(tk::escapeBytes("\xC3\xB1\xC3"), "ñ\\xC3");  // un carácter completo y uno a medias
  EXPECT_EQ(tk::escapeBytes("—€😀"), "—€😀");            // 3, 3 y 4 bytes completos
  EXPECT_EQ(tk::escapeBytes("\xC0\xAF"), "\\xC0\\xAF");  // 0xC0 nunca inicia un carácter válido
}

TEST(BpeTrain, ArchivoDeMergesEsUtf8Valido) {
  const auto isValidUtf8 = [](const std::string& s) {
    for (std::size_t i = 0; i < s.size();) {
      const auto b = static_cast<unsigned char>(s[i]);
      std::size_t len = b < 0x80                 ? 1
                        : b >= 0xC2 && b <= 0xDF ? 2
                        : b >= 0xE0 && b <= 0xEF ? 3
                        : b >= 0xF0 && b <= 0xF4 ? 4
                                                 : 0;
      if (len == 0 || i + len > s.size()) return false;
      for (std::size_t k = 1; k < len; ++k) {
        if ((static_cast<unsigned char>(s[i + k]) & 0xC0u) != 0x80u) return false;
      }
      i += len;
    }
    return true;
  };
  // Merges que crean tokens con UTF-8 incompleto: "\xE2\x80" y luego "\xE2\x80" + "\x94".
  std::stringstream file;
  tk::writeMerges(file, {{0xE2, 0x80}, {256, 0x94}, {' ', 0xC2}});
  EXPECT_TRUE(isValidUtf8(file.str())) << file.str();
  EXPECT_NE(file.str().find("\"—\""), std::string::npos);  // el carácter completo sí se ve
}
