#pragma once

// Conteo de pares y elección del mejor par para el entrenamiento BPE (ADR-0004).
//
// Los IDs de token son < kMaxVocab = 1024, así que un par (a, b) se codifica en una clave de
// 20 bits, a·1024 + b, que indexa un histograma denso de 2^20 contadores (4 MB).
//
// Elegir el mejor par = mayor cuenta y, si empatan, menor clave. Para que la GPU pueda
// resolverlo con un solo atomicMin de 64 bits, cada candidato se empaqueta como
//     ((~cuenta) << 32) | clave
// Al negar la cuenta, "mayor cuenta" pasa a ser "menor valor"; y como la clave ocupa los bits
// bajos, ante cuentas iguales gana la menor clave. La CPU usa el mismo empaquetado, así que
// las dos eligen el mismo par por construcción.

#include <cstddef>
#include <cstdint>

#include "common/hd.h"

namespace tinyllm::tokenizer {

constexpr std::uint32_t kMaxVocab = 1024;
constexpr std::uint32_t kPairSpace = kMaxVocab * kMaxVocab;  // 2^20 claves

TINYLLM_HD inline std::uint32_t pairKey(std::uint32_t left, std::uint32_t right) {
  return left * kMaxVocab + right;
}
TINYLLM_HD inline std::uint32_t keyLeft(std::uint32_t key) {
  return key / kMaxVocab;
}
TINYLLM_HD inline std::uint32_t keyRight(std::uint32_t key) {
  return key % kMaxVocab;
}

TINYLLM_HD inline std::uint64_t packCandidate(std::uint32_t count, std::uint32_t key) {
  return (static_cast<std::uint64_t>(~count) << 32) | key;
}
TINYLLM_HD inline std::uint32_t unpackCount(std::uint64_t packed) {
  return ~static_cast<std::uint32_t>(packed >> 32);
}
TINYLLM_HD inline std::uint32_t unpackKey(std::uint64_t packed) {
  return static_cast<std::uint32_t>(packed & 0xFFFFFFFFu);
}

struct PairCount {
  std::uint32_t key = 0;
  std::uint32_t count = 0;  // 0 = no hay ningún par contable
};

// Cuenta todos los pares adyacentes (t[i], t[i+1]) con limite[i+1] == 0, incluidos los
// solapados ("a a a" cuenta 2 para (a, a)). hist debe tener kPairSpace elementos; se pone en
// cero antes de contar. Precondición: todo token < kMaxVocab.
void countPairs(const std::uint16_t* tokens, const std::uint8_t* limite, std::size_t n,
                std::uint32_t* hist);

// El mejor par del histograma según el orden empaquetado. count == 0 si el histograma está vacío.
PairCount selectBest(const std::uint32_t* hist);

}  // namespace tinyllm::tokenizer
