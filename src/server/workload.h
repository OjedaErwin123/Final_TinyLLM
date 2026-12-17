#pragma once

// Carga de prueba para el servidor (issue #38): prompts de texto sacados de un corpus y el resumen
// de latencias de un lote de requests. La usan tinyllm_serve (líneas de tiempo de nsys, demo del
// #41) y bench_sweeps.

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include "server/server.h"

namespace tinyllm::server {

// n prompts de a lo sumo `chars` bytes, que empiezan en posiciones repartidas parejo a lo largo de
// `text`. Cada prompt empieza después de un espacio o salto de línea y termina antes de uno, así no
// corta palabras ni caracteres UTF-8 de varios bytes. Lanza std::invalid_argument si n o chars es
// 0, o si el texto no tiene al menos una palabra completa de a lo sumo `chars` bytes.
std::vector<std::string> promptsFromText(std::string_view text, std::size_t n, std::size_t chars);

// Percentil p ∈ [0, 1] con interpolación lineal entre los dos valores vecinos. Lanza
// std::invalid_argument si no hay valores o p está fuera de [0, 1].
double percentile(std::vector<double> values, double p);

struct LoadSummary {
  std::size_t requests = 0;
  std::size_t prompt_tokens = 0;
  std::size_t generated_tokens = 0;
  double wall_ms = 0;
  double tokens_per_s = 0;  // generados / tiempo de pared
  double queue_p50 = 0, queue_p95 = 0;
  double first_token_p50 = 0, first_token_p95 = 0;
  double total_p50 = 0, total_p95 = 0;
};

// Resume un lote ya completado; wall_ms va del primer submit a la última respuesta.
LoadSummary summarize(const std::vector<Completion>& done, double wall_ms);

}  // namespace tinyllm::server
