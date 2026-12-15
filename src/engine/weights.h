#pragma once

// Pesos del modelo leídos de weights.bin (formato de `python export.py --format`, ADR-0008).
//
// Todo el archivo queda en UN bloque contiguo de floats y cada tensor es un desplazamiento dentro
// de ese bloque (TensorRef). Se guardan desplazamientos y no punteros: la misma tabla sirve para
// el bloque en la CPU y para su copia en la GPU, y mover un Weights no invalida nada.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace tinyllm::engine {

// Los 7 enteros del encabezado, en el orden del archivo.
struct ModelConfig {
  std::int32_t vocab_size = 0;
  std::int32_t d_model = 0;
  std::int32_t n_layers = 0;
  std::int32_t n_heads = 0;
  std::int32_t context = 0;
  std::int32_t conv_width = 0;
  std::int32_t window = 0;  // 0 = sin ventana

  std::int32_t headDim() const { return d_model / n_heads; }
  bool operator==(const ModelConfig& o) const;
};

// Un tensor dentro del bloque: índice de su primer float y cantidad de floats (row-major).
struct TensorRef {
  std::size_t offset = 0;
  std::size_t count = 0;
};

// Tensores de una capa, en el orden del archivo. d = d_model.
struct LayerRefs {
  TensorRef ln1_w, ln1_b;    // [d], [d]
  TensorRef conv_w, conv_b;  // [d, conv_width], [d]
  TensorRef ln2_w, ln2_b;    // [d], [d]
  TensorRef qkv_w, qkv_b;    // [3d, d], [3d]: primero las filas de q, luego k, luego v
  TensorRef proj_w, proj_b;  // [d, d], [d]
  TensorRef ln3_w, ln3_b;    // [d], [d]
  TensorRef fc1_w, fc1_b;    // [4d, d], [4d]
  TensorRef fc2_w, fc2_b;    // [d, 4d], [d]
};

struct WeightLayout {
  TensorRef tok_emb;  // [vocab, d]; también es el un-embedding (pesos atados)
  TensorRef pos_emb;  // [context, d]
  std::vector<LayerRefs> layers;
  TensorRef ln_f_w, ln_f_b;  // [d], [d]
  std::size_t total = 0;     // cantidad total de floats
};

constexpr std::size_t kHeaderBytes = 36;  // 'TLLM', versión uint32, 7 x int32
constexpr std::uint32_t kWeightsVersion = 1;

// Lanza std::invalid_argument si la configuración no tiene sentido: algún valor no positivo
// (la ventana puede ser 0), d_model no divisible por n_heads, o un tamaño que desborda size_t.
void validateConfig(const ModelConfig& cfg);

// Desplazamientos de todos los tensores, en el orden del archivo. Función pura de la configuración.
// Llama a validateConfig.
WeightLayout computeLayout(const ModelConfig& cfg);

class Weights {
 public:
  // Lanza std::runtime_error si el archivo no se puede leer, no es un weights.bin válido o su
  // tamaño no coincide exactamente con el que implica la configuración de su encabezado.
  static Weights load(const std::string& path);

  // Pesos ya en memoria (tests y herramientas). Lanza std::invalid_argument si la configuración
  // no es válida o `data` no tiene exactamente computeLayout(cfg).total floats.
  static Weights fromBuffer(const ModelConfig& cfg, std::vector<float> data);

  const ModelConfig& config() const { return config_; }
  const WeightLayout& layout() const { return layout_; }

  const float* data() const { return data_.data(); }  // el bloque entero (para copiarlo a la GPU)
  std::size_t size() const { return data_.size(); }
  const float* operator[](TensorRef t) const { return data_.data() + t.offset; }

 private:
  Weights(ModelConfig cfg, WeightLayout layout, std::vector<float> data);

  ModelConfig config_;
  WeightLayout layout_;
  std::vector<float> data_;
};

}  // namespace tinyllm::engine
