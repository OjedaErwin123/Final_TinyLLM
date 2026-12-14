// Tests del cargador de weights.bin (issue #14, ADR-0008).
//
// Los archivos de prueba se escriben aquí con el mismo formato que write_weights de export.py:
// 'TLLM', versión uint32, 7 x int32 de configuración y los floats en el orden del layout.
// Con TINYLLM_MODELS_DIR (carpeta export/ de Drive) también se cargan exports reales.

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "engine/weights.h"

namespace tinyllm::engine {
namespace {

const ModelConfig kTrained{1024, 256, 6, 4, 256, 4, 0};
const ModelConfig kTiny{8, 4, 2, 2, 5, 3, 2};  // chico, pero con todos los campos distintos de 1

std::string tempPath(const std::string& name) {
  return ::testing::TempDir() + "tinyllm_" + name + ".bin";
}

std::vector<char> header(const ModelConfig& c, std::uint32_t version = kWeightsVersion,
                         const char* magic = "TLLM") {
  std::vector<char> h(kHeaderBytes);
  std::memcpy(h.data(), magic, 4);
  std::memcpy(h.data() + 4, &version, 4);
  const std::int32_t f[7] = {c.vocab_size, c.d_model,    c.n_layers, c.n_heads,
                             c.context,    c.conv_width, c.window};
  std::memcpy(h.data() + 8, f, sizeof f);
  return h;
}

// Escribe el encabezado y `count` floats con valor = su índice (permite comprobar cada vista).
std::string writeFile(const std::string& name, const std::vector<char>& head, std::size_t count,
                      std::size_t extraBytes = 0) {
  const std::string path = tempPath(name);
  std::ofstream out(path, std::ios::binary);
  out.write(head.data(), static_cast<std::streamsize>(head.size()));
  for (std::size_t i = 0; i < count; ++i) {
    const float v = static_cast<float>(i);
    out.write(reinterpret_cast<const char*>(&v), sizeof v);
  }
  for (std::size_t i = 0; i < extraBytes; ++i) out.put('\0');
  return path;
}

// Todos los tensores en el orden del archivo (WEIGHT_ORDER_DOC de model.py).
std::vector<TensorRef> inFileOrder(const WeightLayout& w) {
  std::vector<TensorRef> all = {w.tok_emb, w.pos_emb};
  for (const LayerRefs& l : w.layers) {
    for (TensorRef t : {l.ln1_w, l.ln1_b, l.conv_w, l.conv_b, l.ln2_w, l.ln2_b, l.qkv_w, l.qkv_b,
                        l.proj_w, l.proj_b, l.ln3_w, l.ln3_b, l.fc1_w, l.fc1_b, l.fc2_w, l.fc2_b}) {
      all.push_back(t);
    }
  }
  all.push_back(w.ln_f_w);
  all.push_back(w.ln_f_b);
  return all;
}

// --- Layout ---------------------------------------------------------------------------------

// Tamaños medidos en Colab (docs/journal.md, configs/models.json): 36 + 4·total bytes.
TEST(WeightLayout, TotalesCoincidenConLosExportsReales) {
  EXPECT_EQ(kHeaderBytes + 4 * computeLayout(kTrained).total, 20310052u);
  EXPECT_EQ(kHeaderBytes + 4 * computeLayout({1024, 1024, 12, 16, 2048, 4, 0}).total, 617553956u);
  EXPECT_EQ(kHeaderBytes + 4 * computeLayout({1024, 256, 2, 4, 512, 4, 100}).total, 7907364u);
}

TEST(WeightLayout, TensoresConsecutivosSinHuecos) {
  const WeightLayout w = computeLayout(kTrained);
  std::size_t next = 0;
  for (TensorRef t : inFileOrder(w)) {
    EXPECT_EQ(t.offset, next);
    next += t.count;
  }
  EXPECT_EQ(next, w.total);
}

TEST(WeightLayout, FormasDeCadaTensor) {
  const WeightLayout w = computeLayout(kTiny);
  const std::size_t d = 4;
  EXPECT_EQ(w.tok_emb.count, 8 * d);
  EXPECT_EQ(w.pos_emb.count, 5 * d);
  ASSERT_EQ(w.layers.size(), 2u);
  const LayerRefs& l = w.layers[1];
  EXPECT_EQ(l.conv_w.count, d * 3);
  EXPECT_EQ(l.qkv_w.count, 3 * d * d);
  EXPECT_EQ(l.qkv_b.count, 3 * d);
  EXPECT_EQ(l.proj_w.count, d * d);
  EXPECT_EQ(l.fc1_w.count, 4 * d * d);
  EXPECT_EQ(l.fc1_b.count, 4 * d);
  EXPECT_EQ(l.fc2_w.count, 4 * d * d);
  EXPECT_EQ(l.fc2_b.count, d);
  EXPECT_EQ(w.ln_f_b.offset + w.ln_f_b.count, w.total);
}

TEST(WeightLayout, RechazaConfiguracionesInvalidas) {
  ModelConfig c = kTiny;
  c.n_heads = 3;  // 4 no es divisible por 3
  EXPECT_THROW(computeLayout(c), std::invalid_argument);
  c = kTiny;
  c.window = -1;
  EXPECT_THROW(computeLayout(c), std::invalid_argument);
  c = kTiny;
  c.n_layers = 0;
  EXPECT_THROW(computeLayout(c), std::invalid_argument);
  c = kTiny;
  c.window = 0;  // sin ventana es válido
  EXPECT_NO_THROW(computeLayout(c));
}

TEST(WeightLayout, DetectaDesbordeDeTamano) {
  const std::int32_t big = std::numeric_limits<std::int32_t>::max();
  // Cada producto cabe en 64 bits (4·d² < 2⁶⁴), pero la suma de los tensores de una capa no.
  EXPECT_THROW(computeLayout({8, big, 1, 1, 1, 1, 0}), std::invalid_argument);
}

// --- Carga ----------------------------------------------------------------------------------

TEST(Weights, CargaConfiguracionYVistas) {
  const WeightLayout layout = computeLayout(kTiny);
  const Weights w = Weights::load(writeFile("ok", header(kTiny), layout.total));
  EXPECT_EQ(w.config(), kTiny);
  EXPECT_EQ(w.config().headDim(), 2);
  ASSERT_EQ(w.size(), layout.total);
  // Cada float vale su índice: la vista de un tensor empieza en su desplazamiento y termina donde
  // empieza el siguiente.
  for (TensorRef t : inFileOrder(w.layout())) {
    EXPECT_EQ(w[t][0], static_cast<float>(t.offset));
    EXPECT_EQ(w[t][t.count - 1], static_cast<float>(t.offset + t.count - 1));
  }
}

TEST(Weights, MoverNoInvalidaLasVistas) {
  Weights a = Weights::load(writeFile("move", header(kTiny), computeLayout(kTiny).total));
  const TensorRef fc2 = a.layout().layers[1].fc2_w;
  const Weights b = std::move(a);
  EXPECT_EQ(b[fc2][0], static_cast<float>(fc2.offset));
}

TEST(Weights, ErroresDeArchivo) {
  const std::size_t n = computeLayout(kTiny).total;
  EXPECT_THROW(Weights::load(tempPath("no_existe_nunca")), std::runtime_error);
  {
    std::ofstream(tempPath("corto"), std::ios::binary) << "TLLM";
    EXPECT_THROW(Weights::load(tempPath("corto")), std::runtime_error);
  }
  EXPECT_THROW(Weights::load(writeFile("magic", header(kTiny, 1, "TLLX"), n)), std::runtime_error);
  EXPECT_THROW(Weights::load(writeFile("version", header(kTiny, 2), n)), std::runtime_error);
  ModelConfig bad = kTiny;
  bad.n_heads = 3;
  EXPECT_THROW(Weights::load(writeFile("cabecera", header(bad), n)), std::runtime_error);
}

TEST(Weights, ExigeElTamanoExacto) {
  const std::size_t n = computeLayout(kTiny).total;
  EXPECT_THROW(Weights::load(writeFile("falta_un_float", header(kTiny), n - 1)),
               std::runtime_error);
  EXPECT_THROW(Weights::load(writeFile("sobra_un_float", header(kTiny), n + 1)),
               std::runtime_error);
  EXPECT_THROW(Weights::load(writeFile("sobra_un_byte", header(kTiny), n, 1)), std::runtime_error);
  // El mismo archivo con la configuración de otro modelo: el tamaño no coincide.
  ModelConfig other = kTiny;
  other.context = 6;
  EXPECT_THROW(Weights::load(writeFile("otra_config", header(other), n)), std::runtime_error);
}

// --- Exports reales (solo si TINYLLM_MODELS_DIR apunta a la carpeta export/ de Drive) ---------

TEST(Weights, ExportsReales) {
  const char* dir = std::getenv("TINYLLM_MODELS_DIR");
  if (dir == nullptr) GTEST_SKIP() << "TINYLLM_MODELS_DIR no está definida";
  const std::pair<const char*, ModelConfig> models[] = {
      {"trained", kTrained},
      {"test_256x2_w100", {1024, 256, 2, 4, 512, 4, 100}},
  };
  for (const auto& [name, cfg] : models) {
    const Weights w = Weights::load(std::string(dir) + "/" + name + "/weights.bin");
    EXPECT_EQ(w.config(), cfg) << name;
    EXPECT_EQ(w.size(), computeLayout(cfg).total) << name;
  }
}

}  // namespace
}  // namespace tinyllm::engine
