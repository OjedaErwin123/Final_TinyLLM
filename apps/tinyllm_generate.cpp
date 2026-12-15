// tinyllm_generate: genera texto con el motor cpu-seq (issue #20).
//
//   tinyllm_generate --weights <weights.bin> --tokenizer <tokenizer.txt> --prompt "texto"
//                    [--max-new N] [--greedy] [--temperature T] [--top-k K] [--top-p P]
//                    [--seed S]
//
// Imprime el texto (prompt + continuación) y, aparte, cuántos tokens se generaron, por qué paró
// la generación y el tiempo. Sin --greedy, por defecto: temperatura 1, sin top-k, top-p 0,9.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

#include "engine/cpu_seq_engine.h"
#include "generation/generate.h"
#include "tokenizer/tokenizer.h"

namespace {

int usage() {
  std::cerr << "uso: tinyllm_generate --weights <weights.bin> --tokenizer <tokenizer.txt>"
               " --prompt \"texto\"\n"
               "                        [--max-new N] [--greedy] [--temperature T] [--top-k K]"
               " [--top-p P] [--seed S]\n";
  return 2;
}

}  // namespace

int main(int argc, char** argv) {
  namespace gen = tinyllm::generation;
  std::string weights, tokenizer, prompt;
  bool has_prompt = false;
  gen::Request request;
  request.params.top_p = 0.9f;
  try {
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      const auto next = [&]() -> std::string {
        if (i + 1 >= argc) throw std::invalid_argument("falta el valor de " + a);
        return argv[++i];
      };
      if (a == "--weights") {
        weights = next();
      } else if (a == "--tokenizer") {
        tokenizer = next();
      } else if (a == "--prompt") {
        prompt = next();
        has_prompt = true;
      } else if (a == "--max-new") {
        request.max_new_tokens = std::stoul(next());
      } else if (a == "--greedy") {
        request.params.greedy = true;
      } else if (a == "--temperature") {
        request.params.temperature = std::stof(next());
      } else if (a == "--top-k") {
        request.params.top_k = std::stoi(next());
      } else if (a == "--top-p") {
        request.params.top_p = std::stof(next());
      } else if (a == "--seed") {
        request.seed = std::stoull(next());
      } else {
        std::cerr << "opción desconocida: " << a << '\n';
        return usage();
      }
    }
    if (weights.empty() || tokenizer.empty() || !has_prompt) return usage();

    const auto tok = tinyllm::tokenizer::Tokenizer::load(tokenizer);
    const std::vector<std::uint16_t> ids = tok.encode(prompt);
    request.prompt.assign(ids.begin(), ids.end());
    tinyllm::engine::CpuSeqEngine engine(tinyllm::engine::Weights::load(weights), 1);

    const auto t0 = std::chrono::steady_clock::now();
    const gen::Result result = gen::generate(engine, 0, request);
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::vector<std::uint16_t> all(ids);
    all.insert(all.end(), result.tokens.begin(), result.tokens.end());
    std::cout << tok.decode(all) << '\n';
    std::fprintf(
        stderr,
        "\nprompt %zu tokens, generados %zu, terminó por: %s\n"
        "tiempo %.3f s (prefill + decode), %.2f ms por token generado\n",
        ids.size(), result.tokens.size(), gen::toString(result.reason), seconds,
        result.tokens.empty() ? 0.0 : 1000.0 * seconds / static_cast<double>(result.tokens.size()));
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
  }
}
