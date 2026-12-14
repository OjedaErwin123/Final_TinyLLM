// tinyllm_bpe: entrena el tokenizer BPE en CPU y escribe el archivo de merges.
//
//   tinyllm_bpe train <corpus.txt> [--merges N] -o <tokenizer.txt>
//
// Imprime el tiempo total y por merge (base de S6), la compresión lograda y los primeros merges.

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>

#include "tokenizer/bpe_train.h"

namespace tk = tinyllm::tokenizer;

namespace {

int usage() {
  std::cerr << "uso: tinyllm_bpe train <corpus.txt> [--merges N] -o <tokenizer.txt>\n";
  return 2;
}

int train(const std::string& corpusPath, std::size_t numMerges, const std::string& outPath) {
  std::ifstream in(corpusPath, std::ios::binary);
  if (!in) {
    std::cerr << "no se pudo abrir " << corpusPath << '\n';
    return 1;
  }
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());

  const auto t0 = std::chrono::steady_clock::now();
  const tk::TrainResult result = tk::trainBpe(text, numMerges);
  const auto t1 = std::chrono::steady_clock::now();
  const double seconds = std::chrono::duration<double>(t1 - t0).count();

  std::ofstream out(outPath);
  tk::writeMerges(out, result.merges);
  if (!out) {
    std::cerr << "no se pudo escribir " << outPath << '\n';
    return 1;
  }

  const std::size_t merges = result.merges.size();
  std::printf("corpus      %zu bytes\n", text.size());
  std::printf("merges      %zu (pedidos %zu)\n", merges, numMerges);
  std::printf("tokens      %zu  -> %.3f bytes/token\n", result.tokens.size(),
              static_cast<double>(text.size()) / static_cast<double>(result.tokens.size()));
  std::printf("tiempo      %.3f s total, %.2f ms por merge\n", seconds,
              merges ? 1000.0 * seconds / static_cast<double>(merges) : 0.0);

  const std::vector<std::string> vocab = tk::buildVocab(result.merges);
  std::printf("primeros merges:\n");
  for (std::size_t r = 0; r < merges && r < 10; ++r) {
    const tk::MergeStep& s = result.steps[r];
    std::printf("  %4zu  %4u + %4u  cuenta %7u  fusionados %7zu  \"%s\"\n", 256 + r, s.merge.left,
                s.merge.right, s.count, s.merged, tk::escapeBytes(vocab[256 + r]).c_str());
  }
  std::printf("escrito     %s\n", outPath.c_str());
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3 || std::string(argv[1]) != "train") return usage();
  const std::string corpus = argv[2];
  std::size_t numMerges = 768;
  std::string outPath;
  for (int i = 3; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--merges" && i + 1 < argc) {
      numMerges = std::strtoul(argv[++i], nullptr, 10);
    } else if (arg == "-o" && i + 1 < argc) {
      outPath = argv[++i];
    } else {
      return usage();
    }
  }
  if (outPath.empty()) return usage();
  try {
    return train(corpus, numMerges, outPath);
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
  }
}
