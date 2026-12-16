// Formato de texto de GpuOptions (issue #30): lo que se escribe en --gpu-opts y en el CSV.

#include <gtest/gtest.h>

#include <stdexcept>

#include "gpu/gpu_options.h"

namespace tinyllm::gpu {
namespace {

TEST(GpuOptions, PorDefectoTodoApagado) {
  for (const char* spec : {"", "none", "-"}) {
    const GpuOptions o = GpuOptions::parse(spec);
    EXPECT_FALSE(o.any()) << spec;
    EXPECT_EQ(o.describe(), "-") << spec;
  }
}

TEST(GpuOptions, GemmTilesConValoresPorDefecto) {
  const GpuOptions o = GpuOptions::parse("gemm_tiles");
  EXPECT_TRUE(o.gemm_tiles);
  EXPECT_EQ(o.gemm_tile, 16);
  EXPECT_EQ(o.gemm_min_rows, 2);
  EXPECT_EQ(o.describe(), "gemm_tiles,tile=16,min_rows=2");
}

TEST(GpuOptions, DescribeEsLaFormaNormalYVuelveAParsearse) {
  const GpuOptions o = GpuOptions::parse("min_rows=1,gemm_tiles,tile=32");
  EXPECT_EQ(o.describe(), "gemm_tiles,tile=32,min_rows=1");
  const GpuOptions again = GpuOptions::parse(o.describe());
  EXPECT_EQ(again.gemm_tile, 32);
  EXPECT_EQ(again.gemm_min_rows, 1);
}

TEST(GpuOptions, RechazaLoInvalido) {
  for (const char* spec : {"gemm", "gemm_tiles,tile=12", "gemm_tiles,tile=16x",
                           "gemm_tiles,min_rows=0", "tile=16", "gemm_tiles,tile", "gemm_tiles=1"}) {
    EXPECT_THROW(GpuOptions::parse(spec), std::invalid_argument) << spec;
  }
}

}  // namespace
}  // namespace tinyllm::gpu
