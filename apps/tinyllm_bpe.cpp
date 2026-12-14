// tinyllm_bpe: tokenizer BPE en CPU.
//
//   tinyllm_bpe train  <corpus.txt> [--merges N] -o <tokenizer.txt>
//   tinyllm_bpe encode <corpus.txt> -t <tokenizer.txt> --out-dir <dir> [--val-frac F]
//
// train:  entrena e imprime el tiempo total y por merge (base de S6), la compresión y los
//         primeros merges.
// encode: codifica el corpus, comprueba que decode(encode(x)) == x y escribe <dir>/train.bin y
//         <dir>/val.bin (uint16 little-endian, lo que lee train.py).

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "tokenizer/bpe_train.h"
#include "tokenizer/tokenizer.h"

namespace tk = tinyllm::tokenizer;

namespace {

int usage() {
  std::cerr << "uso: tinyllm_bpe train  <corpus.txt> [--merges N] -o <tokenizer.txt>\n"
               "     tinyllm_bpe encode <corpus.txt> -t <tokenizer.txt> --out-dir <dir>"
               " [--val-frac F]\n";
  return 2;
}

std::string readFile(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("no se pudo abrir " + path);
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

int train(const std::string& corpusPath, std::size_t numMerges, const std::string& outPath) {
  const std::string text = readFile(corpusPath);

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

int encode(const std::string& corpusPath, const std::string& tokenizerPath,
           const std::string& outDir, double valFraction) {
  const std::string text = readFile(corpusPath);
  const tk::Tokenizer tok = tk::Tokenizer::load(tokenizerPath);

  const auto t0 = std::chrono::steady_clock::now();
  const std::vector<std::uint16_t> tokens = tok.encode(text);
  const auto t1 = std::chrono::steady_clock::now();
  if (tok.decode(tokens) != text) {
    std::cerr << "error: decode(encode(corpus)) no devuelve el corpus\n";
    return 1;
  }

  const tk::Split split = tk::splitTrainVal(tokens, valFraction);
  tk::writeTokens(outDir + "/train.bin", split.train);
  tk::writeTokens(outDir + "/val.bin", split.val);

  std::printf("tokenizer   %s (vocabulario %zu)\n", tokenizerPath.c_str(), tok.vocabSize());
  std::printf("tokens      %zu  -> %.3f bytes/token\n", tokens.size(),
              static_cast<double>(text.size()) / static_cast<double>(tokens.size()));
  std::printf("encode      %.3f s, decode(encode(x)) == x\n",
              std::chrono::duration<double>(t1 - t0).count());
  std::printf("train.bin   %zu tokens\n", split.train.size());
  std::printf("val.bin     %zu tokens (%.1f %%)\n", split.val.size(), 100.0 * valFraction);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) return usage();
  const std::string command = argv[1];
  const std::string corpus = argv[2];
  std::size_t numMerges = 768;
  double valFraction = 0.1;
  std::string outPath;
  std::string tokenizerPath;
  std::string outDir;
  for (int i = 3; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--merges" && i + 1 < argc) {
      numMerges = std::strtoul(argv[++i], nullptr, 10);
    } else if (arg == "-o" && i + 1 < argc) {
      outPath = argv[++i];
    } else if (arg == "-t" && i + 1 < argc) {
      tokenizerPath = argv[++i];
    } else if (arg == "--out-dir" && i + 1 < argc) {
      outDir = argv[++i];
    } else if (arg == "--val-frac" && i + 1 < argc) {
      valFraction = std::strtod(argv[++i], nullptr);
    } else {
      return usage();
    }
  }
  try {
    if (command == "train" && !outPath.empty()) return train(corpus, numMerges, outPath);
    if (command == "encode" && !tokenizerPath.empty() && !outDir.empty()) {
      return encode(corpus, tokenizerPath, outDir, valFraction);
    }
    return usage();
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
  }
}
