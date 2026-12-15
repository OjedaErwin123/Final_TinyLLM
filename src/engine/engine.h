#pragma once

// Interfaz del motor de inferencia (patrón Strategy, ADR-0008). Backends: CpuSeq, CpuMt, Gpu.
// El servidor y los benchmarks trabajan contra esta interfaz sin saber qué backend corre debajo.
//
// Un motor tiene `slots()` secuencias independientes, cada una con su KV cache y su posición.
// No es thread-safe: lo usa un solo hilo, el dueño del motor (el scheduler del servidor).

#include <cstddef>
#include <cstdint>
#include <vector>

#include "engine/weights.h"

namespace tinyllm::engine {

class Engine {
 public:
  virtual ~Engine() = default;

  virtual const ModelConfig& config() const = 0;
  virtual std::size_t slots() const = 0;

  // Logits [n, vocab] de todas las posiciones, sin tocar los slots. Es lo que compara el golden
  // test (la referencia guarda los de la última posición).
  virtual std::vector<float> forward(const std::vector<std::int32_t>& tokens) = 0;

  // Empieza una secuencia nueva en `slot` con el prompt: llena su caché y devuelve los logits
  // [vocab] de la última posición. Después, position(slot) == tokens.size().
  virtual std::vector<float> prefill(std::size_t slot, const std::vector<std::int32_t>& tokens) = 0;

  // Un paso de decode para varias secuencias a la vez: tokens[b] entra en la posición actual de
  // slots[b]. Devuelve logits [B, vocab] y avanza en 1 la posición de cada slot.
  virtual std::vector<float> decode(const std::vector<std::size_t>& slots,
                                    const std::vector<std::int32_t>& tokens) = 0;

  // Cantidad de tokens que ya hay en el caché del slot.
  virtual std::size_t position(std::size_t slot) const = 0;

  // Para benchmarks: vuelve el slot a una posición anterior (0 < pos ≤ position(slot)), así el
  // mismo paso de decode se puede medir varias veces sin repetir el prefill. K y V de las
  // posiciones anteriores siguen valiendo, pero la historia de la convolución no se restaura: el
  // costo del paso siguiente es el mismo, sus logits no son los de la secuencia original.
  virtual void rewind(std::size_t slot, std::size_t pos) = 0;
};

}  // namespace tinyllm::engine
