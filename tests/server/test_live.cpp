// Tests de las piezas de la demo (issue #41): fases, prompts programados, ventana de latencias,
// línea en vivo y recorte de texto.

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "server/live.h"

namespace tinyllm::server {
namespace {

TEST(ParsePhases, LeeClientesYSegundos) {
  const auto phases = parsePhases("1:30, 4:30,16:2.5");
  ASSERT_EQ(phases.size(), 3u);
  EXPECT_EQ(phases[0].clients, 1u);
  EXPECT_DOUBLE_EQ(phases[0].seconds, 30.0);
  EXPECT_EQ(phases[1].clients, 4u);
  EXPECT_EQ(phases[2].clients, 16u);
  EXPECT_DOUBLE_EQ(phases[2].seconds, 2.5);
}

TEST(ParsePhases, RechazaFasesMalEscritas) {
  for (const char* bad : {"", "4", "0:30", "4:0", "4:-1", "2.5:30", "a:30", "4:30s", "4:30,,"}) {
    EXPECT_THROW(parsePhases(bad), std::invalid_argument) << bad;
  }
}

TEST(ParseScheduledPrompt, SeparaElTiempoDelTexto) {
  const ScheduledPrompt p = parseScheduledPrompt("75: En un lugar: la Mancha ");
  EXPECT_DOUBLE_EQ(p.at_s, 75.0);
  EXPECT_EQ(p.text, "En un lugar: la Mancha");  // solo el primer ':' separa
  for (const char* bad : {"sin tiempo", "x:hola", "-1:hola", "10:", "10:   "}) {
    EXPECT_THROW(parseScheduledPrompt(bad), std::invalid_argument) << bad;
  }
}

Completion completion(std::uint64_t id, double first, double total) {
  Completion c;
  c.id = id;
  c.first_token_ms = first;
  c.total_ms = total;
  return c;
}

TEST(LatencyWindow, DrainDevuelveLoDelIntervaloYLoVacia) {
  LatencyWindow w;
  for (int i = 1; i <= 5; ++i) w.record(completion(i, i, 10.0 * i), i == 3 ? "tres" : "");
  LatencyWindow::Snapshot s = w.drain();
  EXPECT_EQ(s.responses, 5u);
  EXPECT_DOUBLE_EQ(s.first_p50, 3.0);
  EXPECT_DOUBLE_EQ(s.total_p50, 30.0);
  EXPECT_DOUBLE_EQ(s.total_p95, 48.0);  // entre 40 y 50, al 80 %
  EXPECT_EQ(s.sample_id, 3u);
  EXPECT_EQ(s.sample_text, "tres");

  s = w.drain();
  EXPECT_EQ(s.responses, 0u);
  EXPECT_TRUE(s.sample_text.empty());  // la muestra se muestra una sola vez
}

TEST(LatencyWindow, ToleraVariosClientesALaVez) {
  LatencyWindow w;
  std::vector<std::thread> clients;
  for (int c = 0; c < 8; ++c) {
    clients.emplace_back([&] {
      for (int i = 0; i < 1000; ++i) w.record(completion(i, 1, 2), "x");
    });
  }
  std::size_t seen = 0;
  for (int i = 0; i < 100; ++i) seen += w.drain().responses;
  for (std::thread& t : clients) t.join();
  seen += w.drain().responses;
  EXPECT_EQ(seen, 8000u);  // ninguna respuesta se pierde ni se cuenta dos veces
}

TEST(FormatLiveLine, CalculaTasasYBatchDelIntervalo) {
  CounterSample prev, cur;
  prev.t_s = 1.0;
  prev.tokens = 1000;
  prev.decode_steps = 100;
  prev.batch_rows = 200;
  cur.t_s = 1.5;
  cur.tokens = 1600;  // 600 tokens en 0,5 s
  cur.completed = 42;
  cur.decode_steps = 140;
  cur.batch_rows = 360;  // 160 filas en 40 pasos: batch 4
  cur.in_flight = 4;
  cur.queued = 2;
  LatencyWindow::Snapshot w;
  w.responses = 3;
  w.first_p50 = 2.0;
  w.first_p95 = 3.5;
  w.total_p50 = 40.0;
  w.total_p95 = 45.0;
  const std::string line = formatLiveLine(prev, cur, w, "4 clientes");
  EXPECT_NE(line.find("4 clientes"), std::string::npos) << line;
  EXPECT_NE(line.find("1200 tok/s"), std::string::npos) << line;
  EXPECT_NE(line.find("1600 tokens"), std::string::npos) << line;
  EXPECT_NE(line.find("42 resp"), std::string::npos) << line;
  EXPECT_NE(line.find("cola   2"), std::string::npos) << line;
  EXPECT_NE(line.find("batch   4.0"), std::string::npos) << line;
  EXPECT_NE(line.find("p50 2.0 p95 3.5 ms"), std::string::npos) << line;
  EXPECT_NE(line.find("total p50 40.0 p95 45.0 ms"), std::string::npos) << line;
}

TEST(FormatLiveLine, SinPasosNiRespuestasNoInventaValores) {
  CounterSample prev, cur;
  cur.t_s = 1.0;
  const std::string line = formatLiveLine(prev, cur, {}, "1 clientes");
  EXPECT_NE(line.find("batch     -"), std::string::npos) << line;
  EXPECT_NE(line.find("sin respuestas en el intervalo"), std::string::npos) << line;
  EXPECT_NE(line.find("      0 tok/s"), std::string::npos) << line;
}

TEST(Words, RecortanSinPartirPalabrasNiUtf8) {
  const std::string text = "  vivía un hidalgo\nde los de lanza en astillero  ";
  EXPECT_EQ(headWords(text, 100), "vivía un hidalgo de los de lanza en astillero");
  EXPECT_EQ(headWords(text, 17), "vivía un hidalgo…");  // "vivía" ocupa 6 bytes
  EXPECT_EQ(headWords(text, 15), "vivía un…");
  EXPECT_EQ(tailWords(text, 13), "…en astillero");
  EXPECT_EQ(tailWords(text, 12), "…en astillero");  // entra justo
  EXPECT_EQ(tailWords(text, 11), "…astillero");
  EXPECT_EQ(tailWords("señoría", 3), "…");  // una sola palabra que no entra
}

}  // namespace
}  // namespace tinyllm::server
