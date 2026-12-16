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
  std::string out;
  const auto add = [&out](const std::string& part) { out += (out.empty() ? "" : ",") + part; };
  if (gemm_tiles) {
    const std::string tile = gemm_tile == kAutoTile ? "auto" : std::to_string(gemm_tile);
    add("gemm_tiles,tile=" + tile + ",min_rows=" + std::to_string(gemm_min_rows));
  }
  if (gemv) add("gemv,gemv_rows=" + std::to_string(gemv_max_rows));
  if (warp_reductions) add("warp_reductions");
  if (fused_attention) {
    add("fused_attention,attn_br=" + std::to_string(attn_br) + ",attn_bc=" +
        std::to_string(attn_bc) + ",attn_min_rows=" + std::to_string(attn_min_rows));
  }
  return out;
}

GpuOptions GpuOptions::parse(const std::string& spec) {
  GpuOptions o;
  if (spec.empty() || spec == "none" || spec == "-") return o;
  if (spec == "opt") return parse(kOptPreset);
  std::stringstream ss(spec);
  bool tile_params = false, gemv_params = false, attn_params = false;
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
    } else if (key == "gemv" && eq == std::string::npos) {
      o.gemv = true;
    } else if (key == "gemv_rows" && eq != std::string::npos) {
      o.gemv_max_rows = parseInt(key, value);
      if (o.gemv_max_rows < 1 || o.gemv_max_rows > kMaxGemvRows) {
        throw std::invalid_argument("gemv_rows debe estar entre 1 y " +
                                    std::to_string(kMaxGemvRows) + ": " + value);
      }
      gemv_params = true;
    } else if (key == "warp_reductions" && eq == std::string::npos) {
      o.warp_reductions = true;
    } else if (key == "fused_attention" && eq == std::string::npos) {
      o.fused_attention = true;
    } else if (key == "attn_br" && eq != std::string::npos) {
      o.attn_br = parseInt(key, value);
      if (o.attn_br != 8 && o.attn_br != 16) {
        throw std::invalid_argument("attn_br debe ser 8 o 16: " + value);
      }
      attn_params = true;
    } else if (key == "attn_bc" && eq != std::string::npos) {
      o.attn_bc = parseInt(key, value);
      if (o.attn_bc != 32 && o.attn_bc != 64) {
        throw std::invalid_argument("attn_bc debe ser 32 o 64: " + value);
      }
      attn_params = true;
    } else if (key == "attn_min_rows" && eq != std::string::npos) {
      o.attn_min_rows = parseInt(key, value);
      if (o.attn_min_rows < 1) throw std::invalid_argument("attn_min_rows debe ser >= 1: " + value);
      attn_params = true;
    } else {
      throw std::invalid_argument("opción de GPU desconocida: '" + item + "'");
    }
  }
  if (tile_params && !o.gemm_tiles) {
    throw std::invalid_argument("tile y min_rows solo valen junto con gemm_tiles: '" + spec + "'");
  }
  if (attn_params && !o.fused_attention) {
    throw std::invalid_argument("attn_br, attn_bc y attn_min_rows solo valen junto con fused_attention: '" + spec +
                                "'");
  }
  if (gemv_params && !o.gemv) {
    throw std::invalid_argument("gemv_rows solo vale junto con gemv: '" + spec + "'");
  }
  return o;
}

}  // namespace tinyllm::gpu
