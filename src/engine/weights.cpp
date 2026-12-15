#include "engine/weights.h"

#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace tinyllm::engine {
namespace {

constexpr char kMagic[4] = {'T', 'L', 'L', 'M'};

// Con size_t de 64 bits ningún producto de la configuración desborda: el mayor es
// 4·d² ≤ 4·(2³¹ − 1)² < 2⁶⁴. Lo que sí puede desbordar es la SUMA de todos los tensores.
static_assert(sizeof(std::size_t) >= 8, "el cálculo de tamaños supone size_t de 64 bits");

std::size_t checkedAdd(std::size_t a, std::size_t b) {
  if (b > std::numeric_limits<std::size_t>::max() - a) {
    throw std::invalid_argument("la configuración implica un tamaño que desborda size_t");
  }
  return a + b;
}

// Reparte tensores consecutivos: cada llamada devuelve el siguiente y avanza el cursor.
class Cursor {
 public:
  TensorRef take(std::size_t count) {
    TensorRef t{next_, count};
    next_ = checkedAdd(next_, count);
    return t;
  }
  std::size_t position() const { return next_; }

 private:
  std::size_t next_ = 0;
};

bool hostIsLittleEndian() {
  const std::uint32_t probe = 1;
  unsigned char first = 0;
  std::memcpy(&first, &probe, 1);
  return first == 1;
}

}  // namespace

bool ModelConfig::operator==(const ModelConfig& o) const {
  return vocab_size == o.vocab_size && d_model == o.d_model && n_layers == o.n_layers &&
         n_heads == o.n_heads && context == o.context && conv_width == o.conv_width &&
         window == o.window;
}

void validateConfig(const ModelConfig& cfg) {
  if (cfg.vocab_size <= 0 || cfg.d_model <= 0 || cfg.n_layers <= 0 || cfg.n_heads <= 0 ||
      cfg.context <= 0 || cfg.conv_width <= 0) {
    throw std::invalid_argument("configuración con valores no positivos");
  }
  if (cfg.window < 0) throw std::invalid_argument("ventana negativa");
  if (cfg.d_model % cfg.n_heads != 0) {
    throw std::invalid_argument("d_model no es divisible por n_heads");
  }
}

WeightLayout computeLayout(const ModelConfig& cfg) {
  validateConfig(cfg);
  const std::size_t d = static_cast<std::size_t>(cfg.d_model);
  const std::size_t dd = d * d;

  Cursor c;
  WeightLayout w;
  w.tok_emb = c.take(static_cast<std::size_t>(cfg.vocab_size) * d);
  w.pos_emb = c.take(static_cast<std::size_t>(cfg.context) * d);
  w.layers.resize(static_cast<std::size_t>(cfg.n_layers));
  for (LayerRefs& l : w.layers) {
    l.ln1_w = c.take(d);
    l.ln1_b = c.take(d);
    l.conv_w = c.take(d * static_cast<std::size_t>(cfg.conv_width));
    l.conv_b = c.take(d);
    l.ln2_w = c.take(d);
    l.ln2_b = c.take(d);
    l.qkv_w = c.take(3 * dd);
    l.qkv_b = c.take(3 * d);
    l.proj_w = c.take(dd);
    l.proj_b = c.take(d);
    l.ln3_w = c.take(d);
    l.ln3_b = c.take(d);
    l.fc1_w = c.take(4 * dd);
    l.fc1_b = c.take(4 * d);
    l.fc2_w = c.take(4 * dd);
    l.fc2_b = c.take(d);
  }
  w.ln_f_w = c.take(d);
  w.ln_f_b = c.take(d);
  w.total = c.position();
  return w;
}

Weights::Weights(ModelConfig cfg, WeightLayout layout, std::vector<float> data)
    : config_(cfg), layout_(std::move(layout)), data_(std::move(data)) {}

Weights Weights::fromBuffer(const ModelConfig& cfg, std::vector<float> data) {
  WeightLayout layout = computeLayout(cfg);
  if (data.size() != layout.total) {
    throw std::invalid_argument("el buffer tiene " + std::to_string(data.size()) +
                                " floats y la configuración pide " + std::to_string(layout.total));
  }
  return Weights(cfg, std::move(layout), std::move(data));
}

Weights Weights::load(const std::string& path) {
  // El archivo es little-endian y se lee tal cual a memoria.
  if (!hostIsLittleEndian()) throw std::runtime_error("weights.bin requiere un host little-endian");

  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) throw std::runtime_error("no se pudo abrir " + path);
  const std::streamoff fileSize = in.tellg();
  in.seekg(0);

  if (fileSize < static_cast<std::streamoff>(kHeaderBytes)) {
    throw std::runtime_error(path + ": demasiado corto para tener encabezado");
  }
  char header[kHeaderBytes];
  in.read(header, kHeaderBytes);
  if (std::memcmp(header, kMagic, sizeof kMagic) != 0) {
    throw std::runtime_error(path + ": no empieza con 'TLLM'");
  }
  std::uint32_t version = 0;
  std::memcpy(&version, header + 4, sizeof version);
  if (version != kWeightsVersion) {
    throw std::runtime_error(path + ": versión " + std::to_string(version) + ", se esperaba " +
                             std::to_string(kWeightsVersion));
  }
  std::int32_t fields[7];
  std::memcpy(fields, header + 8, sizeof fields);
  const ModelConfig cfg{fields[0], fields[1], fields[2], fields[3],
                        fields[4], fields[5], fields[6]};

  WeightLayout layout;
  try {
    layout = computeLayout(cfg);
  } catch (const std::invalid_argument& e) {
    throw std::runtime_error(path + ": encabezado inválido: " + e.what());
  }

  const std::size_t payload = static_cast<std::size_t>(fileSize) - kHeaderBytes;
  if (payload / sizeof(float) != layout.total || payload % sizeof(float) != 0) {
    throw std::runtime_error(path + ": tiene " + std::to_string(payload) +
                             " bytes de pesos y la configuración pide " +
                             std::to_string(layout.total) + " floats");
  }

  std::vector<float> data(layout.total);
  in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(payload));
  if (!in) throw std::runtime_error(path + ": falló la lectura de los pesos");
  return Weights(cfg, std::move(layout), std::move(data));
}

}  // namespace tinyllm::engine
