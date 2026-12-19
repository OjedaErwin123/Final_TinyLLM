# TinyLLM — motor de inferencia y servidor en C++/CUDA

Proyecto final de *Computación concurrente, paralela y distribuida* (LIA-221), Universidad Católica
Boliviana «San Pablo», Santa Cruz. Erwin Alejandro Ojeda Justiniano; docente: Ing. Jose Jesus Cabrera
Pantoja.

TinyLLM es un motor de inferencia y un servidor para un transformer decoder-only chico, escritos en
C++17 y CUDA sin bibliotecas de terceros en las partes implementadas:

- **Tokenizer BPE** a nivel de byte, con entrenamiento y encode en CPU y en GPU.
- **Motor** con tres backends: cpu-seq, cpu-mt (pool de hilos propio) y GPU (kernels propios).
- **Sampling**: temperatura, top-k y top-p, en CPU y en GPU.
- **Servidor concurrente** con batching continuo.

Todo se compara contra la referencia de PyTorch del curso, con los mismos pesos, en FP32 y en la
misma Tesla T4 de Colab. El enunciado está en el submódulo del curso,
`third_party/lia-221-2026/final_project/README.md`.

**El informe es [`docs/report/report.pdf`](docs/report/report.pdf)**. Tiene el diseño, la
correctitud, las mediciones de §6.2, el scoreboard de §6.3, el análisis de §6.7 y, en los anexos, el
log de experimentos, el registro de problemas y decisiones, los datos completos, los ADR y los
comandos.

## Demo

[`demo.mp4`](https://github.com/OjedaErwin123/Final_TinyLLM/releases/download/v1.0/demo.mp4), en el
release `v1.0`: 3 minutos del servidor sirviendo el modelo entrenado en una T4, con
`notebooks/08_demo.ipynb`.

- **Fases:** 1, 4, 16 y 64 clientes en bucle cerrado, 30 s cada una.
- **Métricas en vivo** cada segundo: tokens/s, requests en vuelo, cola, batch medio y latencias p50
  y p95.
- **Prompts propios** escritos en vivo, que entran al batch en medio de la carga.
- **Resultado:** con 64 clientes, el servidor saca 9,3× más tokens/s que con uno (14 398 contra
  1 554). A cambio, la latencia de cada respuesta pasa de 40 a 284 ms.

## Resultados

Corrida completa del notebook 07 sobre el commit `521551f`: una sola sesión de Colab con una Tesla
T4. El cociente es tiempo de PyTorch / nuestro tiempo, y mayor que 1 significa que gana nuestro
motor. Entre paréntesis, el rango de dos sesiones medidas con el mismo código (sección 1.4 del
informe).

| Escenario | Nuestro mejor | Torch-GPU | Cociente |
|---|---:|---:|---:|
| S1: decode del modelo entrenado, contexto 32 | 0,540 ms/token | 4,82 | **8,9×** (8,9–12,1×) |
| S2: decode 1024×12, contexto 2 048, batch 16 | 35,98 ms/token | 44,31 | **1,23×** |
| S3: prefill 1024×12, 2 048 tokens | 1 093 ms | 262,5 | 0,24× (0,24–0,28×) |
| S4: atención con N = 2 048, ventana 128 | 3,72 ms | 8,74 | **2,35×** |
| S4: atención con N = 2 048, causal | 21,52 ms | 4,81 | 0,22× (0,15–0,22×) |
| S5: top-p, batch 1 | 0,052 ms | 0,368 | **7,1×** |
| S6: entrenar 768 merges BPE (contra Hugging Face) | 253,8 ms | 1 087 | **4,3×** (4,3–6,6×) |
| S7: servidor, 16 clientes | 10 086 tokens/s | 2 337 | **4,3×** |

**Ganamos donde el costo es lanzar kernels o donde el algoritmo hace menos trabajo:**
- en S1, PyTorch pasa el 89 % del paso con la GPU vacía, despachando desde Python;
- en S4 con ventana, nuestra atención fusionada salta los bloques fuera de la ventana.

**Perdemos donde manda el cómputo puro:**
- en el prefill y la atención causal, PyTorch usa cuBLAS y flash attention;
- nuestra GEMM llega al 10 % del pico de la T4, limitada por la memoria compartida según ncu.

Todos los backends pasan los golden tests contra PyTorch, con un error máximo de 9,5·10⁻⁶ en los
logits y los 50 tokens greedy iguales.

## Estructura del repositorio

| Carpeta | Contenido |
|---|---|
| `src/tokenizer/` | BPE: pre-tokenización, conteo de pares, merge, entrenamiento, encode y decode |
| `src/engine/` | Interfaz `Engine` (patrón Strategy), pesos, operaciones de CPU, atención, convolución causal, KV cache, cpu-seq y cpu-mt |
| `src/gpu/` | Capa `runtime.h` (RAII, eventos, NVTX), kernels naive, GEMM con tiles, GEMV por warp, atención fusionada, BPE y sampling en GPU, motor GPU |
| `src/sampling/` | Cadena de sampling, generador por contador y `BatchSampler` |
| `src/generation/` | Bucle de generación |
| `src/server/` | Servidor (Active Object), cola de requests, métricas atómicas y generador de carga |
| `src/common/` | Pool de hilos, rangos NVTX, macros de host y dispositivo |
| `apps/` | `tinyllm_bpe`, `tinyllm_generate`, `tinyllm_serve` y `tinyllm_demo` |
| `bench/` | `bench_engine` (S1–S3, S5–S7), `bench_attention` (S4), `bench_kernels` (§6.2.1), `bench_sweeps` (§6.2.2–6.2.6), `bench_metrics` |
| `python/` | Análisis: scoreboard, cruces, tablas, roofline, reparto de nsys, líneas de tiempo, figuras y armado del informe |
| `tests/` | GoogleTest por módulo, golden contra PyTorch, concurrencia con ThreadSanitizer y tests de Python |
| `notebooks/` | Notebooks de Colab (abajo) |
| `docs/` | Informe (`report/`), decisiones (`adr/`), experimentos (`experiments/`), registro de problemas (`journal.md`) y modelos (`models.md`) |
| `configs/models.json` | Catálogo de modelos con sus hashes |
| `data/` | Corpus limpio y tokenizer entrenado (`tokenizer.txt`) |

## Compilar y probar

Sin GPU, los kernels compilan como C++ con el emulador `cuda_compat.h` del curso, así que todo el
proyecto se compila y se testea en cualquier máquina con g++ y CMake:

```bash
git clone --recurse-submodules https://github.com/OjedaErwin123/Final_TinyLLM.git
cd Final_TinyLLM
scripts/run_all_tests.sh --no-cuda   # build de CPU, build con ThreadSanitizer y tests de Python
```

Con una GPU NVIDIA (en Colab, una T4):

```bash
scripts/run_all_tests.sh --cuda      # además compila con nvcc y corre compute-sanitizer
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=ON
cmake --build build -j
./build/apps/tinyllm_generate --weights <weights.bin> --tokenizer data/tokenizer.txt \
    --prompt "En un lugar de la Mancha" --max-new 64 --top-p 0.9 --backend gpu --gpu-opts opt
```

El CI de GitHub corre el build de CPU, el de ThreadSanitizer y `clang-format` en cada PR.

## Notebooks de Colab

| Notebook | Qué hace |
|---|---|
| `00_verificar_cuda` | Compila con nvcc en la T4 y corre la verificación del entorno |
| `01_entrenar_modelo` | Entrena el modelo con `train.py` de la referencia (EXP-001 a 003) y lo exporta |
| `02_exportar_escala` | Exporta los modelos de escala con pesos aleatorios y sus hashes |
| `03_benchmarks` | Golden en la sesión y scoreboard S1–S7 contra PyTorch |
| `04_experimento` | Un experimento con su línea base en la misma sesión |
| `05_mediciones` | Mediciones de §6.2 |
| `06_perfil` | nsys y ncu |
| **`07_reproducir_todo`** | **Todo en una sesión: compila, tests, mismas salidas, scoreboard, §6.2, perfil, tablas, figuras y `report.pdf`** |
| `08_demo` | La demo de 3 minutos: varios clientes a la vez con las métricas en vivo |

## Datos y pesos

- **En el repositorio:** el corpus (*Don Quijote*, Gutenberg #2000, limpiado con
  `python/clean_corpus.py`) y el tokenizer entrenado (`data/tokenizer.txt`, 768 merges).
- **En el release [`v1.0`](https://github.com/OjedaErwin123/Final_TinyLLM/releases/tag/v1.0):** dos
  zip con `weights.bin`, `model.pt` y `reference.json`. `trained.zip` trae el modelo entrenado
  (5,08 M parámetros, EXP-002) y `test_256x2_w100.zip` el modelo de prueba de la ventana deslizante.
- **Los modelos de escala** (`scale_*`, de 158 a 618 MB cada uno) tienen pesos aleatorios y no se
  adjuntan: se regeneran con el notebook 02 (`export.py --random --seed 0`).
- **Verificación:** `configs/models.json` guarda el hash de `weights.bin` y de `reference.json` de
  cada modelo, y cada notebook los compara antes de correr. Si una versión distinta de PyTorch
  cambiara los pesos aleatorios, el notebook lo avisa.
- **Qué es cada modelo y para qué sirve:** [`docs/models.md`](docs/models.md).

**Para reproducir el informe desde cero en Colab:**
1. Descomprimir los dos zip del release en `MyDrive/TinyLLM/export/`, para que queden
   `export/trained/` y `export/test_256x2_w100/`.
2. Correr el notebook 02 para generar los modelos de escala.
3. Correr el notebook 07. Clona el repositorio, compila, corre los tests, recalcula la referencia de
   PyTorch, mide todo, regenera las tablas y figuras y arma `report.pdf`.

El modelo entrenado también se puede volver a entrenar con el notebook 01, pero el resultado no
tiene por qué ser idéntico bit a bit, y sus hashes no coincidirían con los registrados.

## Cómo se trabajó

- **Un PR por tema**, con squash merge a `main`, Conventional Commits, milestones e issues: el
  historial de `main` se lee como la lista de PRs.
- **Cada decisión de diseño** tiene su ADR en `docs/adr/`.
- **Cada optimización es un experimento** con su expectativa escrita antes de medir, su línea base en
  la misma sesión y un tag por intento (`exp-NNN-vK`), en `docs/experiments/`.
- **Los problemas** quedan en `docs/journal.md`, con el síntoma, la causa, el arreglo y cómo se evitó
  que se repitan.
