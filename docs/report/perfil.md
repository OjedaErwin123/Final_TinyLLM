# Perfil con Nsight Systems (#38)

Qué fracción del tiempo de GPU es cada kernel, por escenario y por fase (prefill o decode), para
decidir qué optimizar y en qué orden. El orden del M7 sale de estas tablas.

## Cómo se tomó

- Commit `7b13406` (`main` después del #69; mismo código de GPU que la línea base `ec97f37`).
- Colab, Tesla T4, CUDA 13.0, Nsight Systems 2025.3.1.
- `nsys profile --trace cuda,nvtx ./build/bench/bench_engine --backends gpu --only Sx --runs 2 --warmup 1`
  y después `nsys stats --report cuda_gpu_kern_sum,cuda_api_sum,nvtx_sum` y `nvtx_kern_sum`
  (kernels agrupados por rango NVTX: `prefill` y `decode`, que marca `GpuEngine`).
- Los reportes `.nsys-rep` quedan en `MyDrive/TinyLLM/results/7b13406/nsys/`.
- Los tiempos que imprime `bench_engine` bajo el perfilador (2 corridas, con nsys activo) **no** son
  mediciones; las mediciones son los CSV de los EXP.

## Línea base gpu-naive

### S3: prefill del modelo de escala (512 y 2048 tokens)

| Kernel | % del tiempo de GPU |
|---|---:|
| `linearKernel` | 92,6 |
| `scoresKernel` | 5,9 |
| `weightedValuesKernel` | 0,7 |
| `softmaxKernel` | 0,5 |
| `layerNormKernel` | 0,2 |
| resto (GELU, sumas, convolución, caché, embedding) | < 0,1 |

Por Amdahl, aunque el lineal costara cero el prefill mejoraría a lo sumo 1/(1 − 0,926) ≈ 13,5×.
PyTorch está 57× adelante (EXP-005): después de la GEMM, el límite es la atención.

### S1: decode del modelo entrenado (d = 256, 6 capas), 6 pasos

| Kernel | Por paso | % del decode | Llamadas por paso | Mediana por llamada |
|---|---:|---:|---:|---:|
| `linearKernel` | 2,06 ms | 61 | 25 | 59 µs |
| `layerNormKernel` | 0,86 ms | 25 | 19 | 45 µs |
| `weightedValues` + `softmax` + `scores` | 0,34 ms | 10 | 18 | 11–23 µs |
| resto | 0,11 ms | 3 | 43 | 2–4 µs |
| **total de kernels** | **3,38 ms** | | | |

El rango NVTX del decode mide 3,58 ms: la GPU está ocupada el 94 % del paso.

### S2: decode del modelo de escala (contexto 2048), 3 pasos con batch 1 y 3 con batch 16

| Kernel | Total | % del decode | Mediana por llamada |
|---|---:|---:|---:|
| `linearKernel` | 327,3 ms | 66,6 | 623 µs |
| `softmaxKernel` | 54,3 ms | 11,0 | 758 µs |
| `scoresKernel` | 48,3 ms | 9,8 | 658 µs |
| `layerNormKernel` | 31,4 ms | 6,4 | 146 µs |
| `weightedValuesKernel` | 28,5 ms | 5,8 | 407 µs |
| resto | 1,2 ms | 0,3 | 2–3 µs |

Suman 491 ms contra 494 ms del rango NVTX.

### API de CUDA (S1)

| Llamada | Mediana | Comentario |
|---|---:|---|
| `cudaMalloc` | 4,1 µs | ~5 por paso: ≈ 1 % del decode. La de 215 ms es la creación del contexto |
| `cudaFree` | 2,9 µs | ~5 por paso |
| `cudaLaunchKernel` | 4,1 µs | ~87 por paso ≈ 0,36 ms de CPU, ocultos porque los kernels tardan más |
| `cudaMemcpy` | — | los de milisegundos esperan a que terminen los kernels (la copia de logits sincroniza) |

## Lectura

- **La hipótesis de que las asignaciones por paso pesaban queda descartada** (≈ 1 % del paso).
- Los tres kernels que dominan tienen el mismo defecto de fondo:
  - `linearKernel`: un hilo por salida, accesos a W no coalescentes y sin reuso entre filas.
  - `layerNormKernel` y `softmaxKernel`: **un hilo por fila**. En decode hay 1 fila (layer norm) o
    `cabezas × batch` filas (softmax), así que la reducción la hace un solo hilo en serie.
- Orden del M7 que sale de aquí:
  1. GEMM con tiles (#30): 92,6 % del prefill.
  2. GEMV coalescente + reducciones por warp (#31 + #33): decode; S1 61 % + 25 %, S2 67 % + 6 % y
     parte del 11 % del softmax.
  3. Atención fusionada con online softmax (#32): S4 y el 27 % de atención del decode de S2.
