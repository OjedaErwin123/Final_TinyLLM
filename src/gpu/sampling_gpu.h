#pragma once

// Sampling en la GPU (issue #28): el mismo contrato que sampling::sample, sobre un batch de filas
// de logits, con un bloque por fila.
//
// Header de C++ común (pimpl, como gpu_engine.h): se puede usar desde archivos .cpp.
//
// Cada bloque hace la cadena de sampler.h sobre su fila:
//   1. ordena (logit, id) de mayor a menor, ante empate el menor id, con un bitonic sort en memoria
//      compartida (la fila se rellena hasta la potencia de 2 siguiente con −∞);
//   2. greedy: el primero del orden; si no, top-k recorta, softmax con temperatura (suma por
//      reducción en el bloque), top-p con un scan de las probabilidades, renormaliza y busca el
//      primer token cuya acumulada supera u (otro scan y una reducción de mínimo).
//
// Mismo orden que la CPU, así que greedy, top-k = 1 y u = 0 dan exactamente el mismo token. Con
// sorteo, las sumas en árbol y expf de la GPU redondean distinto que el bucle de la CPU: si u cae a
// menos de ~1e-6 de un borde de la CDF (o la masa acumulada a menos de ~1e-6 de top_p), el token
// puede ser el vecino en el orden. Los tests acotan exactamente eso.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "sampling/sampler.h"

namespace tinyllm::gpu {

class GpuSampler {
 public:
  // Vocabularios de hasta kMaxVocab tokens (la fila ordenada cabe en memoria compartida).
  static constexpr std::size_t kMaxVocab = 2048;

  GpuSampler();
  ~GpuSampler();
  GpuSampler(const GpuSampler&) = delete;
  GpuSampler& operator=(const GpuSampler&) = delete;

  // De punta a punta desde el host: copia logits[rows × n] y u[rows] a la GPU, sortea y trae los
  // tokens. Es lo que paga quien tiene los logits en el host.
  std::vector<std::int32_t> sample(const float* logits, std::size_t rows, std::size_t n,
                                   const sampling::SamplingParams& params, const float* u);

  // Por partes, para medir el kernel sin las copias: upload() deja logits y u en la GPU; run()
  // lanza el kernel y espera a que termine (los tokens quedan en la GPU); runMs() hace lo mismo y
  // devuelve el tiempo del kernel medido con eventos CUDA; tokens() trae el resultado.
  void upload(const float* logits, std::size_t rows, std::size_t n, const float* u);
  void run(const sampling::SamplingParams& params);
  double runMs(const sampling::SamplingParams& params);
  std::vector<std::int32_t> tokens() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace tinyllm::gpu
