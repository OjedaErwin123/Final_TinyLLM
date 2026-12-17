#include "server/workload.h"

#include <algorithm>
#include <stdexcept>

namespace tinyllm::server {
namespace {

bool isSpace(char c) {
  return c == ' ' || c == '\n' || c == '\r' || c == '\t';
}

// Prompt que empieza en la primera palabra desde `from`: las palabras completas que entran en
// `chars` bytes. Vacío si la primera palabra ya no entra o no quedan palabras.
std::string_view promptAt(std::string_view text, std::size_t from, std::size_t chars) {
  std::size_t start = from;
  while (start > 0 && start < text.size() && !isSpace(text[start - 1])) ++start;  // fin de palabra
  while (start < text.size() && isSpace(text[start])) ++start;
  if (start >= text.size()) return {};
  std::size_t end = std::min(start + chars, text.size());
  if (end < text.size() && !isSpace(text[end])) {
    while (end > start && !isSpace(text[end - 1])) --end;  // no cortar la última palabra
  }
  while (end > start && isSpace(text[end - 1])) --end;
  return text.substr(start, end - start);
}

}  // namespace

std::vector<std::string> promptsFromText(std::string_view text, std::size_t n, std::size_t chars) {
  if (n == 0 || chars == 0) throw std::invalid_argument("n y chars deben ser > 0");
  std::vector<std::string> prompts;
  prompts.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t from = i * text.size() / n;
    std::string_view p = promptAt(text, from, chars);
    // Si la palabra de ese punto es más larga que chars, se prueba con las siguientes; al llegar
    // al final se sigue desde el principio, hasta volver a `from`.
    std::size_t pos = from;
    bool wrapped = false;
    while (p.empty()) {
      while (pos < text.size() && !isSpace(text[pos])) ++pos;
      while (pos < text.size() && isSpace(text[pos])) ++pos;
      if (pos >= text.size()) {
        if (wrapped) break;
        wrapped = true;
        pos = 0;
      }
      if (wrapped && pos >= from) break;
      p = promptAt(text, pos, chars);
    }
    if (p.empty()) throw std::invalid_argument("el texto no tiene palabras que entren en chars");
    prompts.emplace_back(p);
  }
  return prompts;
}

double percentile(std::vector<double> values, double p) {
  if (values.empty()) throw std::invalid_argument("percentil de una lista vacía");
  if (p < 0.0 || p > 1.0) throw std::invalid_argument("el percentil debe estar en [0, 1]");
  std::sort(values.begin(), values.end());
  const double pos = p * static_cast<double>(values.size() - 1);
  const std::size_t lo = static_cast<std::size_t>(pos);
  const std::size_t hi = std::min(lo + 1, values.size() - 1);
  return values[lo] + (pos - static_cast<double>(lo)) * (values[hi] - values[lo]);
}

LoadSummary summarize(const std::vector<Completion>& done, double wall_ms) {
  LoadSummary s;
  s.requests = done.size();
  s.wall_ms = wall_ms;
  if (done.empty()) return s;
  std::vector<double> queue, first, total;
  for (const Completion& c : done) {
    s.prompt_tokens += c.prompt_tokens.size();
    s.generated_tokens += c.tokens.size();
    queue.push_back(c.queue_ms);
    first.push_back(c.first_token_ms);
    total.push_back(c.total_ms);
  }
  if (wall_ms > 0) s.tokens_per_s = 1000.0 * static_cast<double>(s.generated_tokens) / wall_ms;
  s.queue_p50 = percentile(queue, 0.5);
  s.queue_p95 = percentile(queue, 0.95);
  s.first_token_p50 = percentile(first, 0.5);
  s.first_token_p95 = percentile(first, 0.95);
  s.total_p50 = percentile(total, 0.5);
  s.total_p95 = percentile(total, 0.95);
  return s;
}

}  // namespace tinyllm::server
