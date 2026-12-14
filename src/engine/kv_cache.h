#pragma once

// Estado por secuencia del motor (ADR-0008), preasignado para `slots` secuencias a la vez:
//   - K y V de la atención:  [capa][slot][cabeza][pos][head_dim], pos en [0, context).
//   - historia de la convolución causal: [capa][slot][conv_width − 1][d_model].
// Es el mismo orden que new_cache de la referencia ([B, H, ctx, d] por capa). Para un (capa, slot,
// cabeza) dado, las claves de todas las posiciones son contiguas: la atención las recorre en orden.

#include <cstddef>
#include <vector>

#include "engine/weights.h"

namespace tinyllm::engine {

class KvCache {
 public:
  KvCache(const ModelConfig& cfg, std::size_t slots);

  // [context, head_dim] de un (capa, slot, cabeza).
  float* keys(std::size_t layer, std::size_t slot, std::size_t head);
  float* values(std::size_t layer, std::size_t slot, std::size_t head);
  const float* keys(std::size_t layer, std::size_t slot, std::size_t head) const;
  const float* values(std::size_t layer, std::size_t slot, std::size_t head) const;

  // [conv_width − 1, d_model] de un (capa, slot).
  float* convHistory(std::size_t layer, std::size_t slot);

  // Pone en cero la historia de la convolución del slot en todas las capas (al empezar una
  // secuencia nueva). K y V no hace falta limpiarlos: la atención solo lee posiciones ya escritas.
  void resetSlot(std::size_t slot);

  std::size_t slots() const { return slots_; }
  std::size_t bytes() const { return (k_.size() + v_.size() + conv_.size()) * sizeof(float); }

 private:
  std::size_t kvIndex(std::size_t layer, std::size_t slot, std::size_t head) const;

  std::size_t layers_, slots_, heads_, context_, head_dim_, conv_rows_, d_model_;
  std::vector<float> k_, v_, conv_;
};

}  // namespace tinyllm::engine
