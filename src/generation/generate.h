#pragma once

// Bucle de generación de un request sobre un slot del motor (issue #20).
//
//   logits = prefill(prompt)
//   repetir: token = sample(logits, u(semilla, request, paso)); agregarlo;
//            parar si ya hay max_new_tokens, o si el contexto del slot se llenó;
//            si no, logits = decode(token).
//
// No hay token de fin de texto (ADR-0004): la generación termina por max_new_tokens o porque el
// contexto se llenó, y el resultado dice cuál de las dos. Si se cumplen las dos en el mismo paso,
// gana max_new_tokens. Con un prompt de L tokens y contexto C se pueden generar a lo sumo
// C − L + 1 tokens: el último se sortea de los logits de la posición C − 1 y ya no entra al caché.
// Es la misma cuenta que generate_greedy de model.py.

#include <cstddef>
#include <cstdint>
#include <vector>

#include "engine/engine.h"
#include "sampling/sampler.h"

namespace tinyllm::generation {

enum class StopReason { kMaxNewTokens, kContextFull };

const char* toString(StopReason reason);

struct Request {
  std::vector<std::int32_t> prompt;
  std::size_t max_new_tokens = 50;
  sampling::SamplingParams params;
  std::uint64_t seed = 0;
  std::uint64_t request_id = 0;
};

struct Result {
  std::vector<std::int32_t> tokens;  // solo los generados
  StopReason reason = StopReason::kMaxNewTokens;
};

// Usa (y reinicia) el slot. Lanza las excepciones del motor si el prompt no es válido, y
// std::invalid_argument si los parámetros de sampling no lo son.
Result generate(engine::Engine& engine, std::size_t slot, const Request& request);

}  // namespace tinyllm::generation
