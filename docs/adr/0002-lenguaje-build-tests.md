# ADR-0002 — C++17, CMake y GoogleTest

- **Estado:** Aceptado (2026-12-12)

## Decisión

- **C++17** en host y dispositivo.
- **CMake ≥ 3.24** con `USE_CUDA` (OFF por defecto) y `TINYLLM_TSAN`.
- **GoogleTest v1.15.2** por `FetchContent`, fijado al commit `b514bdc`.
- **Benchmarks con arnés propio**, no Google Benchmark.

## Por qué

- `tiny_server.cpp`, `cuda_compat.h` y los ejemplos del curso son C++17. Lo que aportaría C++20
  (`std::jthread`, `std::stop_token`, `std::span`) se reemplaza fácil. Además, `stop_token`
  cambiaría el diseño de apagado del servidor que enseña el curso (cola cerrada + variable de
  condición). Y C++20 en código de dispositivo con nvcc todavía tiene asperezas.
- GoogleTest se integra con CTest. Sus tests parametrizados (`TEST_P`) cubren "cada kernel, del
  tamaño mínimo al máximo, con tolerancia declarada" sin duplicar código. Compila dentro de `.cu`.
- Los benchmarks necesitan eventos CUDA, medianas con dispersión y CSV con los metadatos del entorno
  (§6.2, §7). Es más simple controlar eso con un arnés propio que adaptar Google Benchmark.

## Alternativas

- *Catch2 / doctest:* igual de válidos; GoogleTest gana por `TEST_P` y la integración con CTest.
- *Framework propio:* menos dependencias, pero más código que no es el proyecto.
