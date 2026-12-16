#pragma once

// Interruptores de las optimizaciones del M7 (ADR 0011 cuando esté). Cada una se prende sola, para
// medir su efecto por separado; con todo apagado el motor es exactamente gpu-naive.
//
// Header de C++ común (sin CUDA): lo usan las apps, el benchmark y los tests.
//
// Formato de texto, para la línea de comandos y la columna "options" del CSV:
//   ""  o  "none"                           -> todo apagado
//   "gemm_tiles"                            -> GEMM con tiles, tile 16, solo con 2 o más filas
//   "gemm_tiles,tile=32,min_rows=1"         -> tile 32 y también el decode de una fila
//   "gemm_tiles,tile=auto,min_rows=1"       -> tile según las filas de cada lineal (EXP-006 v2)
//   "gemv,gemv_rows=16"                     -> GEMV por warp para lineales de hasta 16 filas
//   "warp_reductions"                       -> layer norm y softmax con un warp por fila
//   "fused_attention,attn_br=16,attn_bc=64" -> atención fusionada con softmax online (EXP-008)
//   "fused_attention,attn_min_rows=1"       -> fusionada también en el decode (EXP-008 v1)
// Se combinan separando con comas; el GEMV tiene prioridad sobre los tiles cuando aplica.

#include <cstddef>
#include <string>

namespace tinyllm::gpu {

struct GpuOptions {
  // #30: lineales (GEMM) con tiles en memoria compartida y corner turning para W.
  bool gemm_tiles = false;
  // 8, 16 o 32 (hilos por lado del bloque), o kAutoTile: 32 con kAutoRows filas o más, si no 16.
  // EXP-006 v1: tile 32 gana con 512 y 2048 filas; tile 16 gana con 16 (la mitad del bloque de 32
  // queda ociosa).
  static constexpr int kAutoTile = 0;
  static constexpr int kAutoRows = 32;
  int gemm_tile = 16;
  int gemm_min_rows = 2;  // filas desde las que se usan tiles; 1 = también el decode de una fila

  // #31: GEMV con un warp por salida para los lineales de hasta gemv_max_rows filas (el decode).
  static constexpr int kMaxGemvRows = 16;  // igual que warp::kMaxGemvRows
  bool gemv = false;
  int gemv_max_rows = 1;  // 1..kMaxGemvRows

  // #33: layer norm y softmax de la atención con un warp por fila en vez de un hilo por fila.
  bool warp_reductions = false;

  // #32: atención fusionada con softmax online, en tiles de attn_br filas por attn_bc claves.
  bool fused_attention = false;
  int attn_br = 16;  // 8 o 16; EXP-008: 16 gana en S3 2048 (1 138 contra 1 163 ms)
  int attn_bc = 32;  // 32 o 64 (con head_dim > 64 se usa 32)
  // Filas del grupo más grande de una llamada desde las que se usa la fusionada; con menos va la
  // naive (con warp_reductions si está prendido). EXP-008 v1: en el decode (grupos de 1 fila) la
  // fusionada usa 1 de las BR filas de cada tile y pierde 2,2×. Con 1 se usa siempre.
  int attn_min_rows = 2;

  bool any() const { return gemm_tiles || gemv || warp_reductions || fused_attention; }

  // Si una llamada cuyo grupo más grande tiene `rows` filas usa la atención fusionada.
  bool fusedAttentionFor(std::size_t rows) const {
    return fused_attention && rows >= static_cast<std::size_t>(attn_min_rows);
  }

  // Tile que usa un lineal de n filas.
  int tileFor(std::size_t n) const {
    if (gemm_tile != kAutoTile) return gemm_tile;
    return n >= static_cast<std::size_t>(kAutoRows) ? 32 : 16;
  }

  // "-" si todo está apagado; si no, el texto normalizado, p. ej. "gemm_tiles,tile=16,min_rows=2"
  // o "gemm_tiles,tile=auto,min_rows=1,gemv,gemv_rows=16,warp_reductions".
  std::string describe() const;

  // "opt": la mejor combinación medida hasta ahora (EXP-007 v2 más la atención fusionada de
  // EXP-008 v2). Se expande al parsear, así el CSV siempre dice las opciones concretas.
  static constexpr const char* kOptPreset =
      "gemm_tiles,tile=auto,min_rows=1,gemv,gemv_rows=4,warp_reductions,"
      "fused_attention,attn_br=16,attn_bc=32,attn_min_rows=2";

  // Lanza std::invalid_argument ante una opción desconocida o un valor fuera de rango.
  static GpuOptions parse(const std::string& spec);
};

}  // namespace tinyllm::gpu
