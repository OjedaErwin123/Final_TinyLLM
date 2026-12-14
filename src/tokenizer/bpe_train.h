#pragma once

// Entrenamiento BPE en CPU y formato del archivo de merges (ADR-0004).
//
// Bucle: tokens = bytes del texto, límites = pre-tokenización; en cada paso se cuentan los
// pares (countPairs), se elige el mejor (selectBest) y se fusiona (mergePair). El merge de
// rango r crea el token 256 + r. Se detiene antes si la mejor cuenta es < 2.
//
// Formato del archivo (texto, una línea por merge en orden de rango):
//   tinyllm-bpe 1 <cantidad>
//   <izquierda> <derecha>    # "<bytes del token nuevo, escapados>"
// Lo que sigue a '#' es solo para lectura humana y el lector lo ignora.

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <string>
#include <string_view>
#include <vector>

namespace tinyllm::tokenizer {

constexpr std::uint32_t kByteVocab = 256;

struct Merge {
  std::uint16_t left = 0;
  std::uint16_t right = 0;
};

// Lo que se registra de cada paso del entrenamiento (para tests y para S6).
struct MergeStep {
  Merge merge;
  std::uint32_t count = 0;  // cuenta del par elegido (incluye solapados)
  std::size_t merged = 0;   // pares fusionados de verdad
  std::size_t newSize = 0;  // largo de la secuencia después del merge
};

struct TrainResult {
  std::vector<Merge> merges;
  std::vector<MergeStep> steps;
  std::vector<std::uint16_t> tokens;  // secuencia final (la usará el test de encode, #11)
};

// numMerges <= 1024 - 256 para que todo ID quepa en el histograma de pares.
TrainResult trainBpe(std::string_view text, std::size_t numMerges);

// Bytes de cada token: 0..255 son los bytes; 256 + r es la concatenación de su merge.
std::vector<std::string> buildVocab(const std::vector<Merge>& merges);

// Para el comentario del archivo: "a\n" -> "a\\n"; los bytes no imprimibles y los de un carácter
// UTF-8 incompleto se escriben como \xNN. El resultado siempre es UTF-8 válido.
std::string escapeBytes(std::string_view bytes);

void writeMerges(std::ostream& out, const std::vector<Merge>& merges);

// Lanza std::runtime_error si el archivo no es válido (cabecera, cantidad, IDs inexistentes).
std::vector<Merge> readMerges(std::istream& in);

}  // namespace tinyllm::tokenizer
