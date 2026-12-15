// Tests del pool de hilos (ADR-0010, issue #34). Corren también con ThreadSanitizer.

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "common/thread_pool.h"

namespace tinyllm::common {
namespace {

// Cada índice de [0, n) se procesa exactamente una vez, en bloques contiguos que no se solapan.
TEST(ThreadPool, CubreElRangoUnaVezEnBloquesContiguos) {
  for (const std::size_t threads : {1u, 2u, 3u, 4u, 7u}) {
    ThreadPool pool(threads);
    EXPECT_EQ(pool.threads(), threads);
    for (const std::size_t n : {0u, 1u, 2u, 5u, 64u, 1000u}) {
      std::vector<std::atomic<int>> hits(n);
      std::mutex mu;
      std::vector<std::pair<std::size_t, std::size_t>> blocks;
      pool.parallelFor(n, [&](std::size_t lo, std::size_t hi) {
        for (std::size_t i = lo; i < hi; ++i) hits[i].fetch_add(1);
        std::lock_guard<std::mutex> lock(mu);
        blocks.emplace_back(lo, hi);
      });
      for (std::size_t i = 0; i < n; ++i) ASSERT_EQ(hits[i].load(), 1) << n << " " << i;
      std::sort(blocks.begin(), blocks.end());
      EXPECT_EQ(blocks.size(), std::min(threads, n));
      std::size_t next = 0;
      for (const auto& [lo, hi] : blocks) {
        EXPECT_EQ(lo, next);
        EXPECT_LT(lo, hi);
        next = hi;
      }
      EXPECT_EQ(next, n);
    }
  }
}

TEST(ThreadPool, UsaVariosHilos) {
  ThreadPool pool(4);
  std::mutex mu;
  std::vector<std::thread::id> ids;
  pool.parallelFor(4, [&](std::size_t, std::size_t) {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));  // que no lo haga todo uno
    std::lock_guard<std::mutex> lock(mu);
    ids.push_back(std::this_thread::get_id());
  });
  std::sort(ids.begin(), ids.end());
  EXPECT_EQ(std::unique(ids.begin(), ids.end()) - ids.begin(), 4);
}

TEST(ThreadPool, RelanzaLaExcepcionYSigueFuncionando) {
  ThreadPool pool(3);
  for (std::size_t bad = 0; bad < 3; ++bad) {  // en un trabajador y en el hilo que llama
    EXPECT_THROW(pool.parallelFor(3,
                                  [&](std::size_t lo, std::size_t) {
                                    if (lo == bad) throw std::runtime_error("falla");
                                  }),
                 std::runtime_error);
  }
  std::atomic<int> sum{0};
  pool.parallelFor(
      10, [&](std::size_t lo, std::size_t hi) { sum.fetch_add(static_cast<int>(hi - lo)); });
  EXPECT_EQ(sum.load(), 10);
  EXPECT_THROW(ThreadPool(0), std::invalid_argument);
}

// Muchas llamadas seguidas y cortas: es donde un error en la espera (un aviso perdido, o el que
// llama destruyendo el estado de la llamada mientras un trabajador todavía lo usa) se manifiesta.
TEST(ThreadPool, MilesDeLlamadasSeguidas) {
  ThreadPool pool(3);
  std::int64_t total = 0;
  for (int k = 0; k < 5000; ++k) {
    std::vector<std::int64_t> part(3, 0);
    pool.parallelFor(3, [&](std::size_t lo, std::size_t hi) {
      for (std::size_t i = lo; i < hi; ++i) part[i] += static_cast<std::int64_t>(k);
    });
    total += part[0] + part[1] + part[2];
  }
  EXPECT_EQ(total, 3LL * 5000 * 4999 / 2);
}

}  // namespace
}  // namespace tinyllm::common
