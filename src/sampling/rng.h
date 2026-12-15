#pragma once

// Generador aleatorio basado en contador (ADR-0009): u = uniform01(semilla, request, paso).
//
// No tiene estado: el número del paso t del request r es siempre el mismo, lo calcule quien lo
// calcule y en el orden que sea. Por eso el resultado de un request no depende de cómo el scheduler
// intercale los demás, y la CPU y la GPU sortean el mismo token con los mismos logits.

#include <cstdint>

#include "common/hd.h"

namespace tinyllm::sampling {

// Finalizador de splitmix64 (Steele, Lea y Flood, 2014): una biyección de 64 bits en la que cada
// bit de entrada afecta a todos los de salida.
TINYLLM_HD inline std::uint64_t splitmix64(std::uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

// Un float uniforme en [0, 1). Se encadenan las tres claves (cada una pasa por la mezcla antes de
// combinarse con la siguiente), así que (s, r, t) y (s, t, r) dan números distintos. Se usan los
// 24 bits altos: un float tiene 24 bits de mantisa, así que k·2⁻²⁴ es exacto y nunca llega a 1.
TINYLLM_HD inline float uniform01(std::uint64_t seed, std::uint64_t request, std::uint64_t step) {
  std::uint64_t h = splitmix64(seed);
  h = splitmix64(h ^ request);
  h = splitmix64(h ^ step);
  return static_cast<float>(h >> 40) * (1.0f / 16777216.0f);
}

}  // namespace tinyllm::sampling
