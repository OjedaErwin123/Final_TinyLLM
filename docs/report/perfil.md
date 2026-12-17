# Perfil con Nsight Systems (#38)

Qué fracción del tiempo de GPU es cada kernel, por escenario y por fase (prefill o decode), para
decidir qué optimizar y en qué orden. El orden del M7 sale de estas tablas.

## Código `opt` (commit `141d376`)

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
