# ADR-0007 — Capa `gpu/runtime.h` sobre `cuda_compat.h`

- **Estado:** Aceptado (2026-12-12)

## Contexto

El emulador de `cuda_compat.h` no implementa eventos CUDA, streams, `cudaMemcpyAsync`, memoria
*pinned* ni `extern __shared__`. Pero el enunciado exige medir la GPU con eventos CUDA (§6.2), poner
rangos NVTX (§6.6) y que todo compile sin GPU.

## Decisión

Una capa propia, `src/gpu/runtime.h`, con la **misma interfaz en los dos backends**:

| Pieza | Con nvcc | En emulación |
|---|---|---|
| `DeviceBuffer<T>` (RAII) | `cudaMalloc` / `cudaFree` | `cudaMalloc` del header (malloc) |
| `copyToDevice` / `copyToHost` | `cudaMemcpy` (luego `Async` sobre un stream) | `memcpy` |
| `GpuTimer` | `cudaEvent_t` + `cudaEventElapsedTime` | `std::chrono::steady_clock` |
| `NvtxRange` (RAII) | `nvtxRangePushA` / `nvtxRangePop` | no hace nada |
| `checkLast()` | `cudaGetLastError` + mensaje con archivo y línea | igual, con el header |

`cuda_compat.h` no se modifica (ADR-0003).

## Por qué

- Un solo punto donde vive la diferencia entre backends; los kernels y el motor no tienen `#ifdef`.
- RAII evita fugas de memoria del dispositivo en los caminos de error de los tests.

## Consecuencias

- Los tiempos en emulación no significan nada (ADR-0003); el arnés de benchmarks marca el backend en
  cada fila del CSV.
- Lo que el emulador no tiene (streams, pinned) solo se usa detrás de esta interfaz.
