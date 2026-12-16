#pragma once

// Atención fusionada con softmax online (issue #32, EXP-008), adaptada de
// ec2/13_attention/05_flash_attention.cu.
//
// La atención naive escribe la matriz de scores (filas × cabezas × contexto) en memoria global, la
// recorre tres veces para el softmax y otra para multiplicar por V. Aquí un bloque toma un tile de
// hasta BR filas consecutivas de una misma secuencia y una cabeza, recorre las claves visibles en
// tiles de BC, carga Kᵀ y V del tile en memoria compartida y mantiene por fila el máximo corrido m,
// la suma corrida l y el acumulador o (softmax online): cuando aparece un máximo nuevo, l y o se
// reescalan por exp(m_viejo − m_nuevo). La matriz de scores no existe en memoria global.
//
// - Cada bloque tiene 2 warps; cada warp lleva BR/2 filas. Cada lane calcula los scores de BC/32
//   claves y lleva hd/32 componentes de o.
// - Q del tile se guarda en memoria compartida (todas las lanes leen la misma dirección: difusión).
// - Kᵀ se guarda con el relleno de ec2/13_attention (una posición extra cada 32) contra conflictos
// de
//   bancos en la escritura transpuesta.
// - Ventana deslizante: el bloque empieza en el tile de claves que contiene firstKey de su primera
//   fila, así que los tiles enteros fuera de la ventana no se leen. Cada fila además enmascara las
//   claves fuera de [firstKey(pos), pos].
//
// El orden de las cuentas cambia respecto del naive (softmax por tiles, reescalado): el resultado
// no es idéntico bit a bit. Solo se incluye desde archivos .cu.

#include <cstddef>
#include <cstdint>
#include <vector>

#include "gpu/attention_naive.cuh"

namespace tinyllm::gpu::fused {

// Filas [first_row, first_row + rows) de un mismo grupo: posiciones consecutivas de un slot.
struct TileInfo {
  std::int32_t first_row;
  std::int32_t rows;
};

// Parte cada grupo en tiles de a lo sumo br filas, sin cruzar grupos.
std::vector<TileInfo> makeTiles(const std::vector<naive::GroupInfo>& groups, int br);

// Escribe K y V de las n filas en el caché (como la atención naive) y calcula la atención de cada
// tile. br ∈ {8, 16}; bc ∈ {32, 64}; head_dim ≤ 128 (con head_dim > 64, bc = 64 no cabe en la
// memoria compartida y se usa 32). Lanza std::invalid_argument con valores no soportados.
void attention(const float* qkv, const naive::RowInfo* rows, const TileInfo* tiles,
               std::size_t num_tiles, std::size_t n, const engine::ModelConfig& cfg, float* keys,
               float* values, float* out, int br, int bc);

}  // namespace tinyllm::gpu::fused
