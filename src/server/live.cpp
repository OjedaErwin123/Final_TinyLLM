#include "server/live.h"

#include <cstdio>
#include <stdexcept>
#include <utility>

#include "server/workload.h"

namespace tinyllm::server {
namespace {

std::string_view trim(std::string_view s) {
  while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
  while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.remove_suffix(1);
  return s;
}

// Número decimal completo (sin espacios ni basura al final).
double number(std::string_view s, const char* what) {
  const std::string str(trim(s));
  std::size_t used = 0;
  double value = 0;
  try {
    value = std::stod(str, &used);
  } catch (const std::exception&) {
    used = 0;
  }
  if (str.empty() || used != str.size()) {
    throw std::invalid_argument(std::string(what) + " no es un número: '" + str + "'");
  }
  return value;
}

bool isSpace(char c) {
  return c == ' ' || c == '\n' || c == '\r' || c == '\t';
}

std::string oneLine(std::string_view s) {
  std::string out(s);
  for (char& c : out) {
    if (c == '\n' || c == '\r' || c == '\t') c = ' ';
  }
  return out;
}

}  // namespace

std::vector<Phase> parsePhases(std::string_view spec) {
  std::vector<Phase> phases;
  while (!spec.empty()) {
    const std::size_t comma = spec.find(',');
    const std::string_view item = trim(spec.substr(0, comma));
    spec = comma == std::string_view::npos ? std::string_view{} : spec.substr(comma + 1);
    const std::size_t colon = item.find(':');
    if (colon == std::string_view::npos) {
      throw std::invalid_argument("fase sin la forma clientes:segundos: '" + std::string(item) +
                                  "'");
    }
    const double clients = number(item.substr(0, colon), "los clientes");
    const double seconds = number(item.substr(colon + 1), "los segundos");
    if (clients < 1 || clients != static_cast<double>(static_cast<std::size_t>(clients))) {
      throw std::invalid_argument("los clientes deben ser un entero ≥ 1: '" + std::string(item) +
                                  "'");
    }
    if (!(seconds > 0)) {
      throw std::invalid_argument("la fase debe durar más de 0 s: '" + std::string(item) + "'");
    }
    phases.push_back({static_cast<std::size_t>(clients), seconds});
  }
  if (phases.empty()) throw std::invalid_argument("no hay fases");
  return phases;
}

ScheduledPrompt parseScheduledPrompt(std::string_view spec) {
  const std::size_t colon = spec.find(':');
  if (colon == std::string_view::npos) {
    throw std::invalid_argument("prompt programado sin la forma segundos:texto");
  }
  const double at = number(spec.substr(0, colon), "el tiempo del prompt");
  if (!(at >= 0)) throw std::invalid_argument("el tiempo del prompt debe ser ≥ 0");
  const std::string_view text = trim(spec.substr(colon + 1));
  if (text.empty()) throw std::invalid_argument("el prompt programado está vacío");
  return {at, std::string(text)};
}

void LatencyWindow::record(const Completion& c, std::string sample_text) {
  std::lock_guard<std::mutex> lock(mutex_);
  first_.push_back(c.first_token_ms);
  total_.push_back(c.total_ms);
  if (!sample_text.empty()) {
    sample_id_ = c.id;
    sample_text_ = std::move(sample_text);
  }
}

LatencyWindow::Snapshot LatencyWindow::drain() {
  std::vector<double> first, total;
  Snapshot s;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    first.swap(first_);
    total.swap(total_);
    s.sample_id = sample_id_;
    s.sample_text = std::move(sample_text_);
    sample_text_.clear();
  }
  s.responses = first.size();
  if (s.responses > 0) {  // los percentiles se calculan fuera del lock
    s.first_p50 = percentile(first, 0.5);
    s.first_p95 = percentile(first, 0.95);
    s.total_p50 = percentile(total, 0.5);
    s.total_p95 = percentile(std::move(total), 0.95);
  }
  return s;
}

CounterSample sample(const Metrics& m, double t_s, std::size_t queued) {
  CounterSample s;
  s.t_s = t_s;
  s.tokens = m.tokens_generated.load();
  s.completed = m.completed.load();
  s.decode_steps = m.decode_steps.load();
  s.batch_rows = m.batch_rows.load();
  s.in_flight = m.in_flight.load();
  s.queued = queued;
  return s;
}

std::string formatLiveLine(const CounterSample& prev, const CounterSample& cur,
                           const LatencyWindow::Snapshot& window, std::string_view label) {
  const double dt = cur.t_s - prev.t_s;
  const double tok_s = dt > 0 ? static_cast<double>(cur.tokens - prev.tokens) / dt : 0.0;
  const std::int64_t steps = cur.decode_steps - prev.decode_steps;
  char batch[16] = "-";
  if (steps > 0) {
    std::snprintf(
        batch, sizeof batch, "%.1f",
        static_cast<double>(cur.batch_rows - prev.batch_rows) / static_cast<double>(steps));
  }
  char latency[96] = "sin respuestas en el intervalo";
  if (window.responses > 0) {
    std::snprintf(latency, sizeof latency,
                  "1.er token p50 %.1f p95 %.1f ms · total p50 %.1f p95 %.1f ms", window.first_p50,
                  window.first_p95, window.total_p50, window.total_p95);
  }
  char line[320];
  std::snprintf(line, sizeof line,
                "[%6.1f s] %-12.*s| %7.0f tok/s · %8lld tokens · %6lld resp | en vuelo %3lld · "
                "cola %3zu · batch %5s | %s",
                cur.t_s, static_cast<int>(label.size()), label.data(), tok_s,
                static_cast<long long>(cur.tokens), static_cast<long long>(cur.completed),
                static_cast<long long>(cur.in_flight), cur.queued, batch, latency);
  return line;
}

std::string headWords(std::string_view text, std::size_t max_bytes) {
  while (!text.empty() && isSpace(text.front())) text.remove_prefix(1);
  while (!text.empty() && isSpace(text.back())) text.remove_suffix(1);
  if (text.size() <= max_bytes) return oneLine(text);
  std::size_t end = max_bytes;
  while (end > 0 && !isSpace(text[end])) --end;  // text[end] es el primer byte que no entra
  while (end > 0 && isSpace(text[end - 1])) --end;
  return oneLine(text.substr(0, end)) + "…";
}

std::string tailWords(std::string_view text, std::size_t max_bytes) {
  while (!text.empty() && isSpace(text.front())) text.remove_prefix(1);
  while (!text.empty() && isSpace(text.back())) text.remove_suffix(1);
  if (text.size() <= max_bytes) return oneLine(text);
  std::size_t start = text.size() - max_bytes;
  while (start < text.size() && !isSpace(text[start - 1])) ++start;  // empezar en una palabra
  while (start < text.size() && isSpace(text[start])) ++start;
  return "…" + oneLine(text.substr(start));
}

}  // namespace tinyllm::server
