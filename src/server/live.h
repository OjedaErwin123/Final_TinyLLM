#pragma once

// Piezas de la demo del #41 (tinyllm_demo): las fases de carga, la ventana de latencias que llenan
// los clientes y vacía el impresor, y la línea de métricas en vivo.
//
//   clientes ──record──► LatencyWindow ──drain──┐
//   Server::metrics() (atómicos) ──sample───────┼──► formatLiveLine ──► una línea por período
//   Server::queued()                            ┘

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "server/metrics.h"
#include "server/server.h"

namespace tinyllm::server {

struct Phase {
  std::size_t clients = 0;
  double seconds = 0;
};

// "1:30,4:30,16:30,64:30" → cuatro fases de 30 s con 1, 4, 16 y 64 clientes. Los segundos pueden
// tener decimales. Lanza std::invalid_argument si la lista está vacía, una fase no tiene la forma
// clientes:segundos, tiene 0 clientes o dura 0 s o menos.
std::vector<Phase> parsePhases(std::string_view spec);

// "75:En un lugar" → {75, "En un lugar"}: un prompt programado a los 75 s del inicio de la primera
// fase. Lanza std::invalid_argument si falta el ':', el tiempo no es un número ≥ 0 o el texto está
// vacío.
struct ScheduledPrompt {
  double at_s = 0;
  std::string text;
};
ScheduledPrompt parseScheduledPrompt(std::string_view spec);

// Latencias de las respuestas que van llegando. record() lo llaman los hilos clientes; drain() el
// impresor, que se lleva lo recibido desde el drain anterior. Protegida por un mutex: se toca una
// vez por respuesta y una vez por período, lejos del camino del motor.
class LatencyWindow {
 public:
  struct Snapshot {
    std::size_t responses = 0;
    double first_p50 = 0, first_p95 = 0;  // primer token, ms
    double total_p50 = 0, total_p95 = 0;  // respuesta completa, ms
    std::uint64_t sample_id = 0;          // la última respuesta con texto de muestra
    std::string sample_text;
  };

  // `sample_text`: lo que se mostraría de esta respuesta (puede ir vacío).
  void record(const Completion& c, std::string sample_text);
  Snapshot drain();

 private:
  std::mutex mutex_;
  std::vector<double> first_, total_;
  std::uint64_t sample_id_ = 0;
  std::string sample_text_;
};

// Una lectura de los contadores del servidor en el instante t_s (segundos desde el inicio).
struct CounterSample {
  double t_s = 0;
  std::int64_t tokens = 0, completed = 0, decode_steps = 0, batch_rows = 0, in_flight = 0;
  std::size_t queued = 0;
};
CounterSample sample(const Metrics& m, double t_s, std::size_t queued);

// La línea en vivo entre dos lecturas: tokens/s del intervalo, totales, estado del scheduler (en
// vuelo, en cola, batch medio de decode) y percentiles de las respuestas del intervalo (un aviso si
// no llegó ninguna; el batch es "-" si no hubo pasos de decode).
std::string formatLiveLine(const CounterSample& prev, const CounterSample& cur,
                           const LatencyWindow::Snapshot& window, std::string_view label);

// Las primeras palabras de `text` que entran en `max_bytes` (con "…" si se cortó) y las últimas,
// con los saltos de línea cambiados por espacios. No parten palabras ni caracteres UTF-8.
std::string headWords(std::string_view text, std::size_t max_bytes);
std::string tailWords(std::string_view text, std::size_t max_bytes);

}  // namespace tinyllm::server
