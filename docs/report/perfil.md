# Perfil con Nsight Systems (#38)

Qué fracción del tiempo de GPU es cada kernel, por escenario y por fase (prefill o decode), para
decidir qué optimizar y en qué orden. El orden del M7 sale de estas tablas.

## Corrida final: notebook 07, commit `521551f`

### Cómo se tomó

- La misma sesión que el scoreboard final y §6.2, después de ellos, con las mismas herramientas que
  la corrida `141d376` (abajo): `nsys` sobre `tinyllm_serve` con 1 y con 16 clientes, sobre
  `bench_engine --only S3` y sobre `python/profile_torch.py`, y `ncu --set basic` sobre la GEMM con
  tiles, la atención fusionada y el GEMV.
- `tinyllm_serve` corrió con `--sampler cpu`, como en la corrida `141d376`. Así la línea de tiempo del
  batch de 16 es la de antes de EXP-009 y se puede comparar con ella.
- **Datos:** `data/final/breakdown.md` (las tablas de abajo, de `python/nsys_breakdown.py`),
  `data/final/ncu_prefill.txt`, `ncu_decode.txt` y las ventanas de las líneas de tiempo en
  `data/final/timelines/`.

### Resumen

| Ventana | GPU ocupada | Kernels por paso | Lo que más pesa |
|---|---:|---:|---|
| 1 request, `decode` | 78 % | 105 | GEMV 24 %, layer norm 21 %, atención naive 37 % |
| batch de 16, `batch` | 45 % | — | `decode` 42 %, `sample` 39 % y `prefill` 18 % del tiempo de CPU |
| S3, `prefill` | 99,7 % | — | GEMM con tiles 75 %, atención fusionada 24 % |
| PyTorch eager, S1 | 11 % | 188 | elementwise 19 %, flash 18 % |
| PyTorch compilado, S1 | 17 % | 109 | flash 27 %, GEMV de cuBLAS 9 % |

**ncu (a 585 MHz, el reloj que fija ncu):**

| Kernel | L1/memoria compartida | DRAM | Ocupación lograda | Memoria compartida por bloque | Registros |
|---|---:|---:|---:|---:|---:|
| `linearTiledKernel<32>` (prefill) | 85 % | 10–12 % | 100 % | 8,3 KB | 44 |
| `flashKernel<16, 32, 64>` (prefill) | 36 % | 1 % | 12 % (12,5 % teórica) | 22,8 KB | 59 |
| `gemvKernel<1>` (decode) | 17–41 % | 17–44 % | 20–77 % | 0 | 26 |

**Comparado con la corrida `141d376`:** el diagnóstico es el mismo.
- La GEMM está limitada por la memoria compartida (L1 al 85 %, DRAM al 12 %, ocupación del 100 %).
- La atención fusionada, por la ocupación: la memoria compartida deja entrar 2 bloques por SM.
- El GEMV del decode lanza menos de una ola por SM (0,2–0,8).
- Cambian un poco las proporciones: con 1 request la GPU está ocupada el 78 % del `decode` (antes
  63–69 %), y en el batch de 16 el sampling en CPU es el 39 % de la ventana (antes 36 %).

#### `serve_1.sqlite` — rango `batch` (1 apariciones, 73.56 ms)

| GPU | ms | % de la ventana |
|---|---:|---:|
| kernels | 52.87 | 71.9 |
| copias (sin kernel) | 0.30 | 0.4 |
| huecos | 20.39 | 27.7 |

6708 kernels, 328 copias o memset (0.29 MB).

| Rango NVTX (CPU) | apariciones | total ms | mediana ms |
|---|---:|---:|---:|
| `request` | 1 | 73.13 | 73.126 |
| `decode` | 63 | 62.45 | 0.990 |
| `sample` | 64 | 5.77 | 0.084 |
| `prefill` | 1 | 4.27 | 4.265 |
| `tokenize` | 1 | 0.04 | 0.036 |

| Kernel | llamadas | ms | % de los kernels |
|---|---:|---:|---:|
| `gemvKernel` | 1576 | 11.69 | 22.1 |
| `layerNormKernel` | 1216 | 10.57 | 20.0 |
| `weightedValuesKernel` | 378 | 10.09 | 19.1 |
| `scoresKernel` | 378 | 6.28 | 11.9 |
| `addKernel` | 1152 | 2.78 | 5.3 |
| `linearTiledKernel` | 24 | 2.75 | 5.2 |
| `softmaxKernel` | 378 | 2.05 | 3.9 |
| `convKernel` | 384 | 1.72 | 3.2 |
| `updateHistoryKernel` | 384 | 1.57 | 3.0 |
| `kvWriteKernel` | 384 | 1.32 | 2.5 |


#### `serve_1.sqlite` — rango `decode` dentro de `batch` (63 apariciones, 62.45 ms)

| GPU | ms | % de la ventana |
|---|---:|---:|
| kernels | 48.91 | 78.3 |
| copias (sin kernel) | 0.29 | 0.5 |
| huecos | 13.26 | 21.2 |

6615 kernels, 315 copias o memset (0.26 MB).

| Kernel | llamadas | ms | % de los kernels |
|---|---:|---:|---:|
| `gemvKernel` | 1575 | 11.68 | 23.9 |
| `layerNormKernel` | 1197 | 10.41 | 21.3 |
| `weightedValuesKernel` | 378 | 10.09 | 20.6 |
| `scoresKernel` | 378 | 6.28 | 12.8 |
| `addKernel` | 1134 | 2.73 | 5.6 |
| `softmaxKernel` | 378 | 2.05 | 4.2 |
| `convKernel` | 378 | 1.68 | 3.4 |
| `updateHistoryKernel` | 378 | 1.55 | 3.2 |
| `kvWriteKernel` | 378 | 1.30 | 2.7 |
| `geluKernel` | 378 | 0.93 | 1.9 |


#### `serve_16.sqlite` — rango `batch` (1 apariciones, 334.21 ms)

| GPU | ms | % de la ventana |
|---|---:|---:|
| kernels | 149.68 | 44.8 |
| copias (sin kernel) | 0.79 | 0.2 |
| huecos | 183.75 | 55.0 |

8313 kernels, 533 copias o memset (4.56 MB).

| Rango NVTX (CPU) | apariciones | total ms | mediana ms |
|---|---:|---:|---:|
| `request` | 16 | 5229.68 | 325.935 |
| `decode` | 65 | 139.72 | 1.899 |
| `sample` | 81 | 130.78 | 1.516 |
| `prefill` | 16 | 61.12 | 3.593 |
| `tokenize` | 16 | 0.39 | 0.024 |

| Kernel | llamadas | ms | % de los kernels |
|---|---:|---:|---:|
| `linearTiledKernel` | 1984 | 92.79 | 62.0 |
| `scoresKernel` | 390 | 13.45 | 9.0 |
| `layerNormKernel` | 1539 | 11.47 | 7.7 |
| `flashKernel` | 96 | 10.62 | 7.1 |
| `weightedValuesKernel` | 390 | 9.22 | 6.2 |
| `addKernel` | 1458 | 3.23 | 2.2 |
| `convKernel` | 486 | 2.06 | 1.4 |
| `updateHistoryKernel` | 486 | 1.75 | 1.2 |
| `softmaxKernel` | 390 | 1.73 | 1.2 |
| `kvWriteKernel` | 486 | 1.49 | 1.0 |


#### `serve_16.sqlite` — rango `decode` dentro de `batch` (65 apariciones, 139.72 ms)

| GPU | ms | % de la ventana |
|---|---:|---:|
| kernels | 95.91 | 68.6 |
| copias (sin kernel) | 0.56 | 0.4 |
| huecos | 43.25 | 31.0 |

6825 kernels, 325 copias o memset (4.16 MB).

| Rango NVTX (CPU) | apariciones | total ms | mediana ms |
|---|---:|---:|---:|
| `tokenize` | 4 | 0.09 | 0.022 |

| Kernel | llamadas | ms | % de los kernels |
|---|---:|---:|---:|
| `linearTiledKernel` | 1600 | 54.65 | 57.0 |
| `scoresKernel` | 390 | 13.45 | 14.0 |
| `weightedValuesKernel` | 390 | 9.22 | 9.6 |
| `layerNormKernel` | 1235 | 9.03 | 9.4 |
| `addKernel` | 1170 | 2.47 | 2.6 |
| `softmaxKernel` | 390 | 1.73 | 1.8 |
| `convKernel` | 390 | 1.56 | 1.6 |
| `updateHistoryKernel` | 390 | 1.38 | 1.4 |
| `kvWriteKernel` | 390 | 1.14 | 1.2 |
| `geluKernel` | 390 | 0.92 | 1.0 |


#### `s3_prefill.sqlite` — rango `prefill` (2 apariciones, 1305.37 ms)

| GPU | ms | % de la ventana |
|---|---:|---:|
| kernels | 1301.60 | 99.7 |
| copias (sin kernel) | 0.08 | 0.0 |
| huecos | 3.69 | 0.3 |

366 kernels, 38 copias o memset (0.36 MB).

| Kernel | llamadas | ms | % de los kernels |
|---|---:|---:|---:|
| `linearTiledKernel` | 96 | 969.39 | 74.5 |
| `flashKernel` | 24 | 313.57 | 24.1 |
| `layerNormKernel` | 74 | 6.11 | 0.5 |
| `geluKernel` | 24 | 4.10 | 0.3 |
| `addKernel` | 72 | 4.07 | 0.3 |
| `kvWriteKernel` | 24 | 2.07 | 0.2 |
| `convKernel` | 24 | 2.02 | 0.2 |
| `embeddingKernel` | 2 | 0.14 | 0.0 |
| `updateHistoryKernel` | 24 | 0.08 | 0.0 |
| `gemvKernel` | 2 | 0.05 | 0.0 |


#### `torch_s1.sqlite` — rango `torch_eager` (1 apariciones, 328.96 ms)

| GPU | ms | % de la ventana |
|---|---:|---:|
| kernels | 34.84 | 10.6 |
| copias (sin kernel) | 0.32 | 0.1 |
| huecos | 293.79 | 89.3 |

5640 kernels, 120 copias o memset (0.49 MB).

| Rango NVTX (CPU) | apariciones | total ms | mediana ms |
|---|---:|---:|---:|
| `step` | 30 | 328.58 | 10.723 |
| `decode` | 30 | 296.49 | 9.689 |
| `sample` | 30 | 29.06 | 0.940 |
| `cub::DeviceScan::InclusiveScan` | 30 | 1.22 | 0.041 |

| Kernel | llamadas | ms | % de los kernels |
|---|---:|---:|---:|
| `vectorized_elementwise_kernel` | 2130 | 6.60 | 18.9 |
| `fmha_cutlassF_f32_aligned_64x64_rf_sm75` | 180 | 6.35 | 18.2 |
| `kernel` | 720 | 6.24 | 17.9 |
| `vectorized_layer_norm_kernel` | 570 | 4.51 | 13.0 |
| `elementwise_kernel` | 900 | 3.71 | 10.7 |
| `reduce_kernel` | 270 | 2.33 | 6.7 |
| `radixSortKVInPlace` | 30 | 1.69 | 4.9 |
| `elementwise_kernel_with_index` | 390 | 0.96 | 2.8 |
| `CatArrayBatchedCopy_vectorized` | 180 | 0.78 | 2.2 |
| `_assert_async_cuda_kernel` | 60 | 0.41 | 1.2 |


#### `torch_s1.sqlite` — rango `torch_compiled` (1 apariciones, 137.50 ms)

| GPU | ms | % de la ventana |
|---|---:|---:|
| kernels | 23.68 | 17.2 |
| copias (sin kernel) | 0.32 | 0.2 |
| huecos | 113.50 | 82.5 |

3270 kernels, 120 copias o memset (0.49 MB).

| Rango NVTX (CPU) | apariciones | total ms | mediana ms |
|---|---:|---:|---:|
| `step` | 30 | 136.99 | 4.378 |

| Kernel | llamadas | ms | % de los kernels |
|---|---:|---:|---:|
| `fmha_cutlassF_f32_aligned_64x64_rf_sm75` | 180 | 6.41 | 27.1 |
| `kernel` | 540 | 4.28 | 18.1 |
| `gemv2T_kernel_val` | 210 | 2.05 | 8.7 |
| `radixSortKVInPlace` | 30 | 1.80 | 7.6 |
| `vectorized_elementwise_kernel` | 540 | 1.63 | 6.9 |
| `triton_red_fused_add_addmm_mul_native_layer_norm_sum_t_unsqueeze_view_9` | 150 | 1.23 | 5.2 |
| `reduce_kernel` | 90 | 0.95 | 4.0 |
| `triton_per_fused_add_addmm_native_layer_norm_view_10` | 150 | 0.62 | 2.6 |
| `triton_per_fused_add_addmm_native_layer_norm_view_8` | 150 | 0.61 | 2.6 |
| `triton_poi_fused_addmm_gelu_view_7` | 180 | 0.57 | 2.4 |

## Corrida anterior: código `opt` (commit `141d376`)

### Cómo se tomó

- `notebooks/06_perfil.ipynb` en la T4, el 2026-12-17. `nsys profile --trace cuda,nvtx,osrt
  --stats=true` sobre:
  - `tinyllm_serve` con 1 y con 16 clientes (modelo entrenado, prompts de 200 bytes del corpus,
    ~95 tokens, 64 tokens nuevos, un request de calentamiento antes);
  - `bench_engine --only S3` (prefill de 512 y 2048 tokens de `scale_1024x12`);
  - `python/profile_torch.py`: 30 pasos de S1 de PyTorch en eager y 30 compilado.
- El reparto en kernels, copias y huecos lo calcula `python/nsys_breakdown.py` dentro de un rango
  NVTX (las tablas completas están en `data/perfil_141d376/breakdown.md`). `ncu --set basic` sobre
  la GEMM con tiles, la atención fusionada y el GEMV: `data/perfil_141d376/ncu_*.txt`.
- Los `.nsys-rep` y `.ncu-rep` están en `MyDrive/TinyLLM/results/141d376/perfil/`.

**Advertencia: bajo nsys todo va más lento.** Con la traza de CUDA, cada `cudaLaunchKernel` tarda
6,7 µs de mediana (4,1 µs en el perfil de la línea base), y un paso de decode lanza 105 kernels. El
token del modelo entrenado cuesta 1,22 ms bajo nsys contra 0,54 ms en el scoreboard. Por eso los
**huecos** de estas tablas son una cota superior de los reales. Las proporciones entre kernels, la
cantidad de lanzamientos y el tiempo del sampling en CPU sí se pueden usar: el último coincide con
lo medido sin perfilador en S5.

**ncu fija el reloj en el base de la T4 (585 MHz)**, así que sus duraciones no se comparan con las
de nsys. Sus porcentajes (ocupación, uso de la memoria compartida, de la DRAM) sí valen.

### Una request (modelo entrenado, 64 tokens)

| Ventana | ms | kernels | copias | huecos |
|---|---:|---:|---:|---:|
| `batch` (de submit a get) | 78,1 | 63,0 % | 0,4 % | 36,6 % |
| los 63 `decode` dentro de `batch` | 66,0 | 69,2 % | 0,4 % | 30,3 % |

Dónde pasa la request su tiempo (rangos NVTX, CPU): `tokenize` 0,03 ms, `prefill` 3,9 ms, 63 pasos
de `decode` de 1,04 ms de mediana (66 ms) y 64 `sample` de 0,11 ms (7,3 ms). Las copias son
despreciables: 0,29 MB en todo el request (sobre todo los logits de cada paso). Los huecos dentro de cada
decode son el lanzamiento: 105 kernels por paso, con 0,72 ms de kernels.

Los kernels que más pesan en el decode son `gemvKernel` (24 %), `layerNormKernel` (21 %) y la
atención naive (`weightedValues` + `scores` + `softmax`, 37 %): en decode hay una fila por cabeza y
la fusionada solo se usa desde 2 filas (`attn_min_rows=2`, EXP-008).

### Un batch de 16 (modelo entrenado, 16 clientes)

| Ventana | ms | kernels | copias | huecos |
|---|---:|---:|---:|---:|
| `batch` | 219,7 | 53,9 % | 0,3 % | **45,7 %** |
| los 65 `decode` dentro de `batch` | 88,6 | 82,7 % | 0,6 % | 16,8 % |

El hilo scheduler hace todo en serie, y la línea de tiempo lo muestra:

| Rango (CPU) | veces | total ms | mediana ms | % de la ventana |
|---|---:|---:|---:|---:|
| `decode` | 65 | 88,6 | 1,22 | 40 |
| `sample` | 81 | 79,2 | 1,20 | **36** |
| `prefill` | 16 | 49,6 | 3,16 | 23 |
| `tokenize` (en los clientes) | 16 | 0,4 | 0,02 | — |

**El sampling en la CPU se come un tercio del batch, con la GPU parada.** Con 16 filas, el top-p de
cada paso tarda 1,2 ms (≈ 75 µs por fila: ordenar 1 024 probabilidades). No es un efecto del
perfilador: S5 sin perfilador da 4,7 ms para 64 filas, los mismos 74 µs por fila. Con batch 16 el
paso de decode ya usa bien la GPU (83 % de kernels), así que el siguiente cuello es este.
**Lo que sigue (propuesta):** usar el `GpuSampler` del #28 en el servidor. En S5, 64 filas con las
copias PCIe incluidas tardan 0,27 ms en la GPU.

En el batch, la GEMM con tiles pasa a ser el 62 % de los kernels: con 16 filas el lineal ya no es
GEMV (`gemv_rows=4`) y además están los 16 prefill.

### S3: prefill del modelo de escala (512 y 2048 tokens)

| Ventana | ms | kernels | copias | huecos |
|---|---:|---:|---:|---:|
| los 2 `prefill` | 1 252 | 99,7 % | 0,0 % | 0,3 % |

| Kernel | ms | % de los kernels |
|---|---:|---:|
| `linearTiledKernel` | 920,0 | 73,7 |
| `flashKernel` | 310,1 | 24,8 |
| resto | 18,3 | 1,5 |

El prefill no tiene huecos: es cómputo puro. La estimación del scoreboard (atención ≈ 23 % del
prefill de 2048) queda confirmada: 24,8 % entre los dos prompts.

### ncu: por qué la GEMM y la atención no llegan más lejos

| | `linearTiledKernel<32>` (prefill 512) | `flashKernel<16,32,64>` (prefill 512) | `gemvKernel<1>` (decode) |
|---|---:|---:|---:|
| Bloque × grilla | 1 024 × 1 536 | 64 × 512 | 128 × 256 |
| Registros por hilo | 44 | 59 | 26 |
| Memoria compartida por bloque | 8,3 KB | **22,8 KB** | 0 |
| Bloques por SM (límite) | 1 (registros y warps) | **2 (memoria compartida)** | 8 (warps) |
| Ocupación teórica / lograda | 100 / 100 % | **12,5 / 12,0 %** | 100 / 78 % |
| Uso de cómputo (SM) | 72 % | 31 % | 30 % |
| Uso de L1 / memoria compartida | **85 %** | 36 % | 41 % |
| Uso de la DRAM | 12 % | 1 % | 44 % |
| Olas por SM | 38,4 | 6,4 | **0,8** |

- **GEMM con tiles: limitada por la memoria compartida, no por la DRAM.** La DRAM está al 12 % y
  la L1/memoria compartida al 85 %. Cada hilo calcula un solo elemento de la salida: por cada FMA
  lee dos valores de la memoria compartida. Da ~0,39 TFLOP/s a 585 MHz, el 13 % del pico a ese
  reloj (40 SM × 64 FMA × 2 × 0,585 GHz = 3,0 TFLOP/s), igual en las cuatro GEMM medidas. Lo que
  falta es que cada hilo calcule un bloque de salidas en registros (por ejemplo 4×4 u 8×8): cada
  valor leído de la memoria compartida se usa 4 u 8 veces. Es lo que hace cuBLAS, y explica casi
  todo el 0,28× de S3.
- **Atención fusionada: confirmada la hipótesis de EXP-008.** Cada bloque de 64 hilos reserva
  22,8 KB de memoria compartida (los tiles de Q, K y V), así que entran 2 bloques por SM: 4 warps
  de 32 posibles, 12,5 % de ocupación. Con tan pocos warps no hay con qué tapar la latencia: el SM
  trabaja al 31 % y la DRAM al 1 %. El arreglo es repartir el mismo tile de K y V entre más filas de
  Q por bloque (más hilos por bloque con la misma memoria compartida), o tiles más chicos.
- **GEMV del modelo entrenado: la grilla no llena la GPU.** Con d = 256 hay 256 bloques: 0,8 olas
  en 40 SM. La DRAM llega al 44 %. En el decode de un modelo de 5 M parámetros cada kernel es tan
  chico que mandan el lanzamiento y la latencia, no el ancho de banda.

### Contra PyTorch: S1 en la línea de tiempo (pregunta 5 de §6.7)

Por paso de decode más sampling, bajo nsys (ventanas `torch_eager`, `torch_compiled` y los decode
de 1 request):

| | kernels por paso | kernels (ms GPU) por paso | paso (ms) | GPU ocupada |
|---|---:|---:|---:|---:|
| PyTorch eager | 188 | 1,16 | 7,75 | 15 % |
| PyTorch compilado | 109 | 0,78 | 3,18 | 24 % |
| Nuestro motor (`opt`) | 105 | 0,72 | 1,22 | 63–69 % |

- **El trabajo de la GPU es parecido; la diferencia está en la CPU.** PyTorch eager pasa el 85 % del
  paso con la GPU vacía: es el dispatch de Python por cada operación. Los kernels de los dos lados
  suman entre 0,7 y 1,2 ms por paso.
- **`torch.compile` funde operaciones** (aparecen kernels de Triton como
  `triton_red_fused_add_addmm_mul_native_layer_norm…`): baja de 188 a 109 kernels por paso y de
  1,16 a 0,78 ms de GPU. Pero sin CUDA graphs (el KV cache se modifica en su lugar, ver el
  scoreboard) cada kernel se sigue lanzando desde Python, y la GPU sigue vacía el 76 % del paso.
- **La atención de PyTorch en decode** es `fmha_cutlassF_f32_aligned_64x64_rf_sm75` (memory
  efficient de CUTLASS, por la máscara explícita): 35 µs por capa. La nuestra (naive, una fila por
  cabeza) cuesta ~45 µs por capa.

## Línea base gpu-naive (commit `7b13406`)

### Cómo se tomó

- Commit `7b13406` (`main` después del #69; mismo código de GPU que la línea base `ec97f37`).
- Colab, Tesla T4, CUDA 13.0, Nsight Systems 2025.3.1.
- `nsys profile --trace cuda,nvtx ./build/bench/bench_engine --backends gpu --only Sx --runs 2 --warmup 1`
  y después `nsys stats --report cuda_gpu_kern_sum,cuda_api_sum,nvtx_sum` y `nvtx_kern_sum`
  (kernels agrupados por rango NVTX: `prefill` y `decode`, que marca `GpuEngine`).
- Los reportes `.nsys-rep` quedan en `MyDrive/TinyLLM/results/7b13406/nsys/`.
- Los tiempos que imprime `bench_engine` bajo el perfilador (2 corridas, con nsys activo) **no** son
  mediciones; las mediciones son los CSV de los EXP.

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
