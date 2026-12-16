#include "gpu/gpu_options.h"

#include <sstream>
#include <stdexcept>

namespace tinyllm::gpu {
namespace {

int parseInt(const std::string& key, const std::string& value) {
  std::size_t used = 0;
  int v = 0;
  try {
    v = std::stoi(value, &used);
  } catch (const std::exception&) {
    used = 0;
  }
  if (used == 0 || used != value.size()) {
    throw std::invalid_argument("valor no entero para " + key + ": '" + value + "'");
  }
  return v;
}

}  // namespace

std::string GpuOptions::describe() const {
  if (!any()) return "-";
  const std::string tile = gemm_tile == kAutoTile ? "auto" : std::to_string(gemm_tile);
  return "gemm_tiles,tile=" + tile + ",min_rows=" + std::to_string(gemm_min_rows);
}

GpuOptions GpuOptions::parse(const std::string& spec) {
  GpuOptions o;
  if (spec.empty() || spec == "none" || spec == "-") return o;
  std::stringstream ss(spec);
  bool tile_params = false;
  for (std::string item; std::getline(ss, item, ',');) {
    const std::size_t eq = item.find('=');
    const std::string key = item.substr(0, eq);
    const std::string value = eq == std::string::npos ? "" : item.substr(eq + 1);
    if (key == "gemm_tiles" && eq == std::string::npos) {
      o.gemm_tiles = true;
    } else if (key == "tile" && eq != std::string::npos) {
      o.gemm_tile = value == "auto" ? kAutoTile : parseInt(key, value);
      if (o.gemm_tile != kAutoTile && o.gemm_tile != 8 && o.gemm_tile != 16 && o.gemm_tile != 32) {
        throw std::invalid_argument("tile debe ser 8, 16, 32 o auto: " + value);
      }
      tile_params = true;
    } else if (key == "min_rows" && eq != std::string::npos) {
      o.gemm_min_rows = parseInt(key, value);
      if (o.gemm_min_rows < 1) throw std::invalid_argument("min_rows debe ser >= 1: " + value);
      tile_params = true;
    } else {
      throw std::invalid_argument("opción de GPU desconocida: '" + item + "'");
    }
  }
  if (tile_params && !o.gemm_tiles) {
    throw std::invalid_argument("tile y min_rows solo valen junto con gemm_tiles: '" + spec + "'");
  }
  return o;
}

}  // namespace tinyllm::gpu
