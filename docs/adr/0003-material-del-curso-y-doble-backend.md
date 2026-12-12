# ADR-0003 — Material del curso como submódulo; un `.cu`, dos backends

- **Estado:** Aceptado (2026-12-12)

## Contexto

El proyecto usa `ec2/common/cuda_compat.h` (los kernels deben compilar y pasar sus tests sin GPU) y
`final_project/reference/*.py` (la especificación en PyTorch, el entrenamiento, el export y los
tiempos de PyTorch). No se quiere copiar material del curso al repo, pero el notebook de Colab tiene
que reproducir todo desde un clon.

## Decisión

1. **Submódulo** `third_party/lia-221-2026`, fijado en el commit `1e1b5a4` de la rama
   `concurrency-parallelism`. Si el docente actualiza la rama, este repo no cambia hasta que se
   mueva el puntero a propósito.
2. **`cuda_compat.h` no se modifica.** Lo que le falta va en una capa propia (ADR-0007).
3. **Un mismo `.cu`, dos compilaciones:** con `USE_CUDA=ON` lo compila nvcc; con OFF, CMake lo pasa
   a g++ como C++ (`-x c++`) y el header emula los kernels. Ver `cmake/TinyLLMKernels.cmake`.

## Consecuencias

- Clonar con `--recurse-submodules` (o `git submodule update --init`).
- **La emulación no es thread-safe entre lanzamientos:** guarda `blockDim`, `gridDim` y la barrera
  del bloque en variables globales, y crea un `std::thread` por hilo del bloque. Dos hilos lanzando
  kernels a la vez se pisarían. La regla del enunciado "un solo hilo usa la GPU" también protege
  al emulador.
- **En emulación los tests usan tamaños chicos** (`BY_BACKEND(gpu, cpu)`): sus tiempos miden la
  creación de hilos, no la GPU. Solo el PASS tiene sentido.
- **La emulación no soporta `extern __shared__`:** la memoria compartida es de tamaño estático
  (constantes o parámetros de plantilla).
