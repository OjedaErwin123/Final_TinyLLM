#pragma once

// Tokenizer BPE entrenado: encode, decode y archivos de tokens (ADR-0004).
//
// encode NO repite el entrenamiento (768 pasadas sobre todo el texto). Trabaja trozo por trozo
// de la pre-tokenización y, dentro de cada trozo, aplica siempre el merge de MENOR rango
// presente, fusionando todas sus apariciones de izquierda a derecha. Da el mismo resultado que
// aplicar los merges en orden de rango sobre todo el texto, porque un merge que involucra al
// token 256 + r tiene rango mayor que r: fusionar r nunca crea un par de rango menor.
// El test EncodeDelCorpusIgualAlEntrenamiento verifica esa equivalencia.

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "tokenizer/bpe_train.h"

namespace tinyllm::tokenizer {

class Tokenizer {
 public:
  explicit Tokenizer(std::vector<Merge> merges);

  // Lee un archivo de merges (formato de bpe_train.h). Lanza std::runtime_error si no es válido.
  static Tokenizer load(const std::string& path);

  std::vector<std::uint16_t> encode(std::string_view text) const;

  // Lanza std::out_of_range si algún ID no pertenece al vocabulario.
  std::string decode(const std::vector<std::uint16_t>& tokens) const;

  std::size_t vocabSize() const { return vocab_.size(); }
  const std::vector<Merge>& merges() const { return merges_; }

 private:
  void encodeChunk(std::string_view chunk, std::vector<std::uint16_t>& out) const;

  std::vector<Merge> merges_;
  std::vector<std::string> vocab_;
  std::vector<std::int16_t> rank_;  // rank_[pairKey(a, b)] = rango del merge (a, b), o -1
};

// Archivos de tokens: arreglo plano de uint16 little-endian (lo que lee train.py).
void writeTokens(const std::string& path, const std::vector<std::uint16_t>& tokens);
std::vector<std::uint16_t> readTokens(const std::string& path);

// Split por posición (ADR-0005): validación = los últimos floor(n * valFraction) tokens.
struct Split {
  std::vector<std::uint16_t> train;
  std::vector<std::uint16_t> val;
};
Split splitTrainVal(const std::vector<std::uint16_t>& tokens, double valFraction);

}  // namespace tinyllm::tokenizer
