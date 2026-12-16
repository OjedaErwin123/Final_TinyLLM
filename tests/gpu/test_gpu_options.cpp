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

TEST(GpuOptions, TileAutoSegunLasFilas) {
  const GpuOptions o = GpuOptions::parse("gemm_tiles,tile=auto,min_rows=1");
  EXPECT_EQ(o.describe(), "gemm_tiles,tile=auto,min_rows=1");
  EXPECT_EQ(GpuOptions::parse(o.describe()).gemm_tile, GpuOptions::kAutoTile);
  EXPECT_EQ(o.tileFor(1), 16);
  EXPECT_EQ(o.tileFor(31), 16);
  EXPECT_EQ(o.tileFor(32), 32);
  EXPECT_EQ(o.tileFor(2048), 32);
  EXPECT_EQ(GpuOptions::parse("gemm_tiles,tile=8").tileFor(2048), 8);  // fijo: no depende de n
}

TEST(GpuOptions, GemvYReduccionesPorWarp) {
  const GpuOptions o = GpuOptions::parse("warp_reductions,gemv,gemv_rows=16,gemm_tiles,tile=auto");
  EXPECT_TRUE(o.gemv && o.warp_reductions && o.gemm_tiles);
  EXPECT_EQ(o.gemv_max_rows, 16);
  EXPECT_EQ(o.describe(), "gemm_tiles,tile=auto,min_rows=2,gemv,gemv_rows=16,warp_reductions");
  const GpuOptions again = GpuOptions::parse(o.describe());
  EXPECT_EQ(again.describe(), o.describe());
  EXPECT_EQ(GpuOptions::parse("gemv").gemv_max_rows, 1);
  EXPECT_EQ(GpuOptions::parse("warp_reductions").describe(), "warp_reductions");
}

TEST(GpuOptions, OptEsLaMejorCombinacionMedida) {
  EXPECT_EQ(GpuOptions::parse("opt").describe(),
            "gemm_tiles,tile=auto,min_rows=1,gemv,gemv_rows=4,warp_reductions,"
            "fused_attention,attn_br=16,attn_bc=32,attn_min_rows=2");
  EXPECT_THROW(GpuOptions::parse("opt,gemv"), std::invalid_argument);  // "opt" va solo
}

TEST(GpuOptions, AtencionFusionada) {
  EXPECT_EQ(GpuOptions::parse("fused_attention").describe(),
            "fused_attention,attn_br=16,attn_bc=32,attn_min_rows=2");
  const GpuOptions o = GpuOptions::parse("attn_bc=64,fused_attention,attn_min_rows=1,attn_br=8");
  EXPECT_TRUE(o.any());
  EXPECT_EQ(o.attn_min_rows, 1);
  EXPECT_EQ(o.describe(), "fused_attention,attn_br=8,attn_bc=64,attn_min_rows=1");
  EXPECT_EQ(GpuOptions::parse(o.describe()).describe(), o.describe());
}

TEST(GpuOptions, FusionadaSoloDesdeAttnMinRows) {
  const GpuOptions hibrida = GpuOptions::parse("fused_attention");  // attn_min_rows = 2
  EXPECT_FALSE(hibrida.fusedAttentionFor(1));                       // decode: naive
  EXPECT_TRUE(hibrida.fusedAttentionFor(2));
  EXPECT_TRUE(hibrida.fusedAttentionFor(2048));
  EXPECT_TRUE(GpuOptions::parse("fused_attention,attn_min_rows=1").fusedAttentionFor(1));
  const GpuOptions umbral = GpuOptions::parse("fused_attention,attn_min_rows=64");
  EXPECT_FALSE(umbral.fusedAttentionFor(63));
  EXPECT_TRUE(umbral.fusedAttentionFor(64));
  EXPECT_FALSE(GpuOptions::parse("gemm_tiles,gemv,warp_reductions").fusedAttentionFor(2048));
  EXPECT_FALSE(GpuOptions::parse("opt").fusedAttentionFor(1));  // opt: el decode va por la naive
  EXPECT_TRUE(GpuOptions::parse("opt").fusedAttentionFor(2048));
}

TEST(GpuOptions, RechazaLoInvalido) {
  for (const char* spec :
       {"gemm", "gemm_tiles,tile=12", "gemm_tiles,tile=16x", "gemm_tiles,tile=automatico",
        "gemv,gemv_rows=0", "gemv,gemv_rows=17", "gemv_rows=4", "warp_reductions=1",
        "fused_attention,attn_br=4", "fused_attention,attn_bc=16", "attn_br=8",
        "fused_attention,attn_min_rows=0", "attn_min_rows=2", "gemm_tiles,min_rows=0", "tile=16",
        "gemm_tiles,tile", "gemm_tiles=1"}) {
    EXPECT_THROW(GpuOptions::parse(spec), std::invalid_argument) << spec;
  }
}

}  // namespace
}  // namespace tinyllm::gpu
