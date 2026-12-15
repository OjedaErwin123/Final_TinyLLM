// BPE en GPU contra la CPU (issue #29). Los criterios del issue (256, 512 y 768 merges sobre el
// corpus completo y su encode) corren con nvcc en Colab: en emulación cada hilo de GPU es un
// std::thread y el corpus de 2 MB tardaría horas. En emulación se prueban textos chicos que
// cubren los casos difíciles: rachas de pares iguales, límites, parada temprana y un scan de tres
// niveles.

#include <gtest/gtest.h>

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "gpu/bpe_gpu.h"
#include "tokenizer/bpe_train.h"
#include "tokenizer/tokenizer.h"

namespace tinyllm::gpu {
namespace {

using tokenizer::Merge;
using tokenizer::TrainResult;

std::string corpus() {
  std::ifstream in(TINYLLM_DATA_DIR "/corpus.txt", std::ios::binary);
  std::stringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

void expectSameTraining(const TrainResult& gpu, const TrainResult& cpu, const std::string& what) {
  ASSERT_EQ(gpu.merges.size(), cpu.merges.size()) << what;
  for (std::size_t r = 0; r < cpu.merges.size(); ++r) {
    ASSERT_EQ(gpu.merges[r].left, cpu.merges[r].left) << what << ", merge " << r;
    ASSERT_EQ(gpu.merges[r].right, cpu.merges[r].right) << what << ", merge " << r;
    ASSERT_EQ(gpu.steps[r].count, cpu.steps[r].count) << what << ", merge " << r;
    ASSERT_EQ(gpu.steps[r].merged, cpu.steps[r].merged) << what << ", merge " << r;
    ASSERT_EQ(gpu.steps[r].newSize, cpu.steps[r].newSize) << what << ", merge " << r;
  }
  EXPECT_EQ(gpu.tokens, cpu.tokens) << what;
}

TEST(GpuBpe, TextosChicosIgualQueLaCpu) {
  const std::string quijote = corpus().substr(0, 1500);
  const std::vector<std::pair<std::string, std::string>> cases = {
      {"quijote", quijote},
      // Rachas de pares iguales (aa)(aa)a, límites entre clases y UTF-8 de dos y tres bytes.
      {"rachas", "aaaaa aaaa aaa bbbbbb ababab ¿¡ñññ!? — «sí» aaaaaaa\n\nxyxyxy zzzz"},
      {"un byte", "a"},
      {"vacio", ""},
  };
  for (const auto& [name, text] : cases) {
    expectSameTraining(trainBpeGpu(text, 20), tokenizer::trainBpe(text, 20), name);
  }
}

// Sin pares repetidos la cuenta máxima es 1 y las dos se detienen en el primer paso.
TEST(GpuBpe, ParadaTemprana) {
  const TrainResult gpu = trainBpeGpu("abcdefg", 10);
  EXPECT_TRUE(gpu.merges.empty());
  expectSameTraining(gpu, tokenizer::trainBpe("abcdefg", 10), "sin repetidos");
  EXPECT_THROW(trainBpeGpu("ab", 769), std::invalid_argument);
}

// 70 000 bytes: el scan del merge necesita tres niveles (274 bloques de 256 → 2 → 1).
TEST(GpuBpe, ScanDeTresNiveles) {
  const std::string text = corpus().substr(0, 70000);
  expectSameTraining(trainBpeGpu(text, 2), tokenizer::trainBpe(text, 2), "70 000 bytes");
}

// El encode en GPU con los primeros 100 merges del repo da lo mismo que Tokenizer::encode (en
// emulación cada merge lanza miles de std::thread: con los 768 tarda casi un minuto).
TEST(GpuBpe, EncodeIgualQueLaCpu) {
  const auto full = tokenizer::Tokenizer::load(TINYLLM_DATA_DIR "/tokenizer.txt");
  const std::vector<Merge> merges(full.merges().begin(), full.merges().begin() + 100);
  const tokenizer::Tokenizer tok(merges);
  const std::string text = corpus().substr(5000, 600) + " ¿Qué tal, señor? — dijo.";
  EXPECT_EQ(encodeGpu(text, merges), tok.encode(text));
}

// --- Criterios del issue: solo con la GPU real -------------------------------------------------

#ifdef __CUDACC__
TEST(GpuBpe, CorpusCompletoMergesIdenticos) {
  const std::string text = corpus();
  const TrainResult cpu = tokenizer::trainBpe(text, 768);
  for (const std::size_t merges : {256u, 512u, 768u}) {
    TrainResult prefix;
    prefix.merges.assign(cpu.merges.begin(), cpu.merges.begin() + static_cast<long>(merges));
    prefix.steps.assign(cpu.steps.begin(), cpu.steps.begin() + static_cast<long>(merges));
    const TrainResult gpu = trainBpeGpu(text, merges);
    ASSERT_EQ(gpu.merges.size(), merges);
    for (std::size_t r = 0; r < merges; ++r) {
      ASSERT_EQ(gpu.merges[r].left, prefix.merges[r].left) << merges << " merges, merge " << r;
      ASSERT_EQ(gpu.merges[r].right, prefix.merges[r].right) << merges << " merges, merge " << r;
      ASSERT_EQ(gpu.steps[r].count, prefix.steps[r].count) << merges << " merges, merge " << r;
    }
    if (merges == 768) EXPECT_EQ(gpu.tokens, cpu.tokens);
  }
}

TEST(GpuBpe, EncodeDelCorpusCompletoIdentico) {
  const auto tok = tokenizer::Tokenizer::load(TINYLLM_DATA_DIR "/tokenizer.txt");
  const std::string text = corpus();
  EXPECT_EQ(encodeGpu(text, tok.merges()), tok.encode(text));
}
#endif

}  // namespace
}  // namespace tinyllm::gpu
