#include "generation/generate.h"

#include "common/trace.h"
#include "sampling/rng.h"

namespace tinyllm::generation {

const char* toString(StopReason reason) {
  return reason == StopReason::kMaxNewTokens ? "max_new_tokens" : "contexto lleno";
}

Result generate(engine::Engine& engine, std::size_t slot, const Request& request) {
  sampling::validate(request.params);
  Result result;
  if (request.max_new_tokens == 0) return result;

  const std::size_t vocab = static_cast<std::size_t>(engine.config().vocab_size);
  const std::size_t context = static_cast<std::size_t>(engine.config().context);
  std::vector<float> logits = engine.prefill(slot, request.prompt);
  for (std::uint64_t step = 0;; ++step) {
    std::int32_t token = 0;
    {
      trace::Range range("sample");
      const float u = sampling::uniform01(request.seed, request.request_id, step);
      token = sampling::sample(logits.data(), vocab, request.params, u);
    }
    result.tokens.push_back(token);
    if (result.tokens.size() == request.max_new_tokens) {
      result.reason = StopReason::kMaxNewTokens;
      return result;
    }
    if (engine.position(slot) == context) {
      result.reason = StopReason::kContextFull;
      return result;
    }
    logits = engine.decode({slot}, {token});
  }
}

}  // namespace tinyllm::generation
