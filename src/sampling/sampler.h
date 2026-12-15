#pragma once

// Elegir el siguiente token a partir de los logits (issue #19, ADR-0009).
//
// Cadena: temperatura → top-k → top-p → sorteo por CDF inversa. Cada etapa es opcional.
//   - Temperatura T > 0: logits / T.
//   - top-k (k > 0): quedan los k logits mayores.
//   - top-p (0 < P < 1): sobre las probabilidades de los que quedan, ordenadas de mayor a menor, se
//     conserva el token i si acumulada(i) − p(i) < P. Es la regla de bench_torch.sample_top_p:
//     incluye el token que cruza P, y siempre queda al menos uno. P ≥ 1 la desactiva.
// El orden es siempre "logit mayor primero, y ante empate el menor ID": así el resultado es
// determinista y la CPU y la GPU recorren la CDF en el mismo orden.

#include <cstddef>
#include <cstdint>
#include <vector>

namespace tinyllm::sampling {

struct SamplingParams {
  bool greedy = false;  // argmax directo; ignora lo demás
  float temperature = 1.0f;
  std::int32_t top_k = 0;  // 0 = sin top-k
  float top_p = 1.0f;      // ≥ 1 = sin top-p
};

// Lanza std::invalid_argument si temperature ≤ 0, top_k < 0 o top_p ≤ 0.
void validate(const SamplingParams& params);

// El token de mayor logit; ante empate, el menor ID.
std::int32_t argmax(const float* logits, std::size_t n);

// Los tokens que sobreviven a los filtros, en el orden de la CDF, con sus probabilidades
// renormalizadas (suman 1).
struct Distribution {
  std::vector<std::int32_t> ids;
  std::vector<float> probs;
};
Distribution filteredDistribution(const float* logits, std::size_t n, const SamplingParams& params);

// Sortea con u en [0, 1): el primer token cuya probabilidad acumulada supera u.
std::int32_t sampleFrom(const Distribution& dist, float u);

// Todo junto: greedy, o filtrar y sortear con u.
std::int32_t sample(const float* logits, std::size_t n, const SamplingParams& params, float u);

}  // namespace tinyllm::sampling
