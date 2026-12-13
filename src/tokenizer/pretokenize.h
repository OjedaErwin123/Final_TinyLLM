#pragma once

// Pre-tokenización por límites de palabra (ADR-0004).
//
// limite[i] es verdadero si hay un límite ANTES del byte i. Un par de tokens (t[i], t[i+1])
// solo cuenta y solo se fusiona si limite[i+1] es falso, así que ningún token cruza un límite.
//
// boundaryBefore() es una función pura de la posición: mira el byte i y el carácter anterior,
// sin estado. Por eso la versión de CPU es un bucle y la de GPU será un kernel de un hilo por
// byte (un "map"), y las dos usan exactamente esta misma función.

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

#include "common/hd.h"

namespace tinyllm::tokenizer {

enum class CharClass : std::uint8_t { Space, Newline, Letter, Other };

// Byte de continuación UTF-8: 10xxxxxx. Nunca empieza un carácter.
TINYLLM_HD inline bool isContinuation(std::uint8_t b) {
  return (b & 0xC0u) == 0x80u;
}

// Clase de un carácter según su primer byte (ADR-0004).
TINYLLM_HD inline CharClass classify(std::uint8_t lead) {
  if (lead == 0x20u) return CharClass::Space;
  if (lead == 0x0Au) return CharClass::Newline;
  const bool asciiLetter = (lead >= 'A' && lead <= 'Z') || (lead >= 'a' && lead <= 'z');
  const bool digit = lead >= '0' && lead <= '9';
  // 0xC3: letras latinas U+00C0..U+00FF en UTF-8 (á é í ó ú ñ ü, en NFC).
  if (asciiLetter || digit || lead == 0xC3u) return CharClass::Letter;
  return CharClass::Other;
}

// ¿Hay un límite antes del byte i? Para i == 0 devuelve verdadero: ahí empieza el primer trozo.
TINYLLM_HD inline bool boundaryBefore(const std::uint8_t* bytes, std::size_t n, std::size_t i) {
  if (i == 0) return true;
  if (i >= n || isContinuation(bytes[i])) return false;  // no se parte un carácter

  // Primer byte del carácter anterior: a lo sumo 3 bytes de continuación hacia atrás.
  std::size_t prev = i - 1;
  for (int steps = 0; steps < 3 && prev > 0 && isContinuation(bytes[prev]); ++steps) {
    --prev;
  }
  // UTF-8 inválido (continuación sin byte inicial): se trata como puntuación.
  const CharClass before = isContinuation(bytes[prev]) ? CharClass::Other : classify(bytes[prev]);
  const CharClass current = classify(bytes[i]);

  if (current == CharClass::Space) return true;                                    // regla 1
  if (current == CharClass::Newline || before == CharClass::Newline) return true;  // regla 2
  return before != CharClass::Space && before != current;                          // regla 3
}

// limite[i] para todo el texto (versión de CPU de referencia).
std::vector<std::uint8_t> computeBoundaries(std::string_view text);

// Parte el texto en sus trozos. Útil para tests y para el encode por trozos.
std::vector<std::string_view> splitChunks(std::string_view text);

}  // namespace tinyllm::tokenizer
