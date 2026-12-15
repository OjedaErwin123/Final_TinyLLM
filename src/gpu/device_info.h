#pragma once

// Datos de la máquina para los metadatos de cada medición (issue #35). Header de C++ común.

#include <string>

namespace tinyllm::gpu {

struct DeviceInfo {
  std::string name;     // "Tesla T4", o "CPU emulation (threads)" sin GPU
  std::string driver;   // versión del driver de CUDA, p. ej. "13.0"; vacío en emulación
  std::string runtime;  // versión del runtime de CUDA; vacío en emulación
  int sm_count = 0;
  double memory_gb = 0;
};

DeviceInfo deviceInfo();

}  // namespace tinyllm::gpu
