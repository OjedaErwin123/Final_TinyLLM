# Scoreboard (§6.3)

Tabla de los escenarios S1–S7 de nuestros backends contra PyTorch. La genera
`python/scoreboard.py` a partir de los CSV del benchmark. La corrida final, la del notebook 07, está en
`docs/report/data/final/`; la anterior, en `docs/report/data/s63_*`; la línea base, en
`docs/experiments/data/exp005_*`.

## Cómo se mide

| Escenario | Qué se cronometra | Nuestro programa | Igual que `bench_torch.py` |
|---|---|---|---|
| S1 | Un paso de decode más sampling top-p 0,9, con el caché en la posición `context − 1` (modelo entrenado, batch 1, contexto 32 y 256) | `bench_engine` | Sí: se usa `Engine::rewind` para repetir el mismo paso, como `reset()` en PyTorch |
| S2 | Lo mismo con el modelo de escala `scale_1024x12`, batch 1 y 16, contexto 2048 | `bench_engine` | Sí |
| S3 | Prefill de 512 y 2048 tokens (tiempo hasta el primer token) | `bench_engine` | Sí |
| S4 | Atención de una capa, 16 cabezas de 64, N = 512, 1024 y 2048, causal completa y con ventana 128 | `bench_attention` (eventos CUDA) | Casi: además escribimos K y V en el caché (una copia de 2·N·d floats) |
| S5 | Top-p 0,9 sobre filas de 1024 logits, batch 1 y 64 | `bench_engine` (CPU) | Sí; el sampling en GPU es el issue #28 |
| S6 | Entrenar BPE con 768 merges sobre el corpus completo | `bench_engine` | PyTorch usa HF tokenizers con vocabulario 1024, en CPU |
| S7 | 16 clientes concurrentes, prompt 64, 64 tokens nuevos (tokens/s) | `bench_engine` con el servidor | Sí |

- Mediana de 10 corridas después de 3 de calentamiento, con mínimo y máximo (S6: 3 corridas; S7: 5).
- Cada fila del CSV lleva la GPU, el driver, la versión de CUDA, la CPU y el commit.
- S2 y S3 en CPU solo con `--slow`: PyTorch en CPU tampoco los corre.

## Resultados

### Final: corrida completa del notebook 07, commit `521551f`, Tesla T4

- **Sesión:** 2026-12-18, de 23:42 a 23:58 UTC, una sola sesión de Colab para los dos lados. Antes
  del scoreboard, en la misma sesión, se compiló todo con nvcc, pasaron los 428 tests en la GPU y
  `compute-sanitizer` sobre los tests de kernels, sin errores.
- **Datos:** `data/final/engine.csv`, `attention.csv`, `torch_cuda.csv` y `torch_cpu.csv`; reloj en
  `data/final/gpu.txt`. Las tablas de abajo las genera `python/scoreboard.py` sobre esos CSV.
- **Las mismas salidas, en la misma corrida:** `export.py` recalculó con PyTorch la referencia del
  modelo entrenado, del de ventana y de `scale_1024x12` a partir de `model.pt`. Los tres `weights.bin`
  fueron idénticos byte a byte a los de Drive, y los golden de todos los backends pasaron contra esa
  referencia (error máximo 9,5·10⁻⁶).
- **Reloj:** 1 575 de 1 590 MHz antes y después de nuestras corridas, sin throttling por temperatura.
- **S7 incluye el sampling en GPU** (EXP-009). Con el sampling en CPU, en la misma corrida, son
  5 652 tokens/s: el sampling en GPU vale 1,78×.

**Qué cambió respecto de la corrida `5f2335a`, y por qué:**
- **Nuestros tiempos casi no cambiaron.** S1 da exactamente lo mismo (0,540 y 0,703 ms); S2 y S3
  bajaron entre 2 y 6 % (S3 2 048: de 1 126 a 1 093 ms).
- **PyTorch sí cambió, y en los dos sentidos:**
  - S1 eager pasó de 6,52 a 4,82 ms;
  - S3 2 048, de 314 a 263 ms;
  - Hugging Face, de 1 712 a 1 087 ms;
  - el S7 de PyTorch, de 3 012 a 2 337 tokens/s;
  - la atención causal con N = 2 048, en cambio, subió de 3,27 a 4,81 ms.
- **Por eso cambian los cocientes:** S1 pasa de 12,1× a 8,9×, S6 de 6,6× a 4,3× y S3 de 0,28× a
  0,24×. Es la variación entre VMs de Colab que motivó comparar solo dentro de una sesión.
- **PyTorch en CPU fue estable esta vez** (S1: 4,7–5,3 ms), salvo S7 (254–888 tokens/s).

#### Resumen

| Escenario | Caso | Unidad | Nuestro mejor | Implementación | Torch-GPU | Torch compilado | **Torch-GPU / nuestro** | Compilado / nuestro |
|---|---|---|---:|---|---:|---:|---:|---:|
| S1 | batch 1, contexto 32 | ms/token | 0,540 | GPU `opt` | 4,82 | 2,02 | **8,93×** | 3,74× |
| S1 | batch 1, contexto 256 | ms/token | 0,703 | GPU `opt` | 4,79 | 1,96 | **6,81×** | 2,78× |
| S2 | batch 1, contexto 2048 | ms/token | 7,48 | GPU `opt` | 9,27 | 15,12 | **1,24×** | 2,02× |
| S2 | batch 16, contexto 2048 | ms/token | 35,98 | GPU `opt` | 44,31 | 43,05 | **1,23×** | 1,20× |
| S3 | prompt 512 | ms al 1.er token | 224,1 | GPU `opt` | 53,48 | 53,11 | **0,24×** | 0,24× |
| S3 | prompt 2048 | ms al 1.er token | 1 093,2 | GPU `opt` | 262,5 | 255,1 | **0,24×** | 0,23× |
| S4 | N 512, causal completa | ms | 1,84 | GPU fusionada | 0,381 | 0,481 | **0,21×** | 0,26× |
| S4 | N 512, ventana 128 | ms | 0,884 | GPU fusionada | 0,489 | 0,652 | **0,55×** | 0,74× |
| S4 | N 1024, causal completa | ms | 5,91 | GPU fusionada | 0,759 | 1,03 | **0,13×** | 0,18× |
| S4 | N 1024, ventana 128 | ms | 1,80 | GPU fusionada | 1,45 | 3,91 | **0,81×** | 2,17× |
| S4 | N 2048, causal completa | ms | 21,52 | GPU fusionada | 4,81 | 4,86 | **0,22×** | 0,23× |
| S4 | N 2048, ventana 128 | ms | 3,72 | GPU fusionada | 8,74 | 6,35 | **2,35×** | 1,71× |
| S5 | top-p 0,9, batch 1 | ms | 0,052 | cpu-seq | 0,368 | 0,244 | **7,07×** | 4,69× |
| S5 | top-p 0,9, batch 64 | ms | 0,183 | GPU | 0,355 | 0,393 | **1,94×** | 2,15× |
| S6 | 768 merges, corpus completo | ms | 253,8 | GPU | 1 086,7 (HF, CPU) | — | **4,28×** | — |
| S7 | 16 clientes, prompt 64, 64 tokens | tokens/s | 10 086,4 | GPU `opt`, sampling en GPU | 2 337,4 | — | **4,32×** | — |

En S7 el cociente es nuestro / Torch, porque son tokens/s. S5 con las copias PCIe incluidas en la GPU:
0,139 ms (batch 1) y 0,268 ms (batch 64).

#### Rango de cada mediana (mínimo–máximo de las corridas)

| Escenario | Caso | Nuestro mejor | Torch-GPU | Torch compilado |
|---|---|---:|---:|---:|
| S1 | batch 1, contexto 32 | [0,534–0,576] | [4,64–5,11] | [1,94–2,44] |
| S1 | batch 1, contexto 256 | [0,694–0,720] | [4,62–5,44] | [1,91–2,16] |
| S2 | batch 1, contexto 2048 | [7,33–8,05] | [8,81–9,98] | [15,08–16,72] |
| S2 | batch 16, contexto 2048 | [35,15–36,40] | [43,37–45,01] | [42,11–77,97] |
| S3 | prompt 512 | [223,3–224,8] | [53,18–54,13] | [52,73–54,44] |
| S3 | prompt 2048 | [1 091,2–1 094,3] | [261,3–263,2] | [246,0–258,3] |
| S4 | N 512, causal completa | [1,81–1,86] | [0,370–0,401] | [0,463–0,576] |
| S4 | N 512, ventana 128 | [0,872–0,893] | [0,474–0,494] | [0,626–0,721] |
| S4 | N 1024, causal completa | [5,81–6,27] | [0,732–0,780] | [1,02–1,06] |
| S4 | N 1024, ventana 128 | [1,80–1,81] | [1,45–1,47] | [3,90–3,97] |
| S4 | N 2048, causal completa | [21,25–22,55] | [4,43–7,66] | [4,74–5,01] |
| S4 | N 2048, ventana 128 | [3,69–3,79] | [6,45–8,76] | [5,25–7,60] |
| S5 | top-p 0,9, batch 1 | [0,048–0,069] | [0,342–0,409] | [0,231–0,328] |
| S5 | top-p 0,9, batch 64 | [0,181–0,185] | [0,328–0,434] | [0,380–0,456] |
| S6 | 768 merges, corpus completo | [252,3–255,0] | [1 079,8–1 088,7] | — |
| S7 | 16 clientes, prompt 64, 64 tokens | [9 881,4–10 170,9] | [2 174,8–3 114,7] | — |

La tabla con todas las implementaciones (cpu-seq, cpu-mt, GPU naive, cada combinación de opciones y
PyTorch en CPU) la imprime `python/scoreboard.py` sobre `data/final/`. Las filas que importan
están en la tabla principal del cuerpo del informe.

### Corrida anterior (`opt` de EXP-008), commit `5f2335a`, Tesla T4

- **Sesión:** 2026-12-17, 01:45–02:02 UTC, una sola sesión de Colab para los dos lados.
- **Datos:** `data/s63_engine.csv`, `data/s63_attention.csv`, `data/s63_torch_cuda.csv`,
  `data/s63_torch_cpu.csv`; reloj en `data/s63_gpu.txt`. Tabla completa (todas las implementaciones)
  generada con `python/scoreboard.py` sobre esos CSV.
- **Las mismas salidas, en la misma corrida:** en esa sesión, `export.py` recalculó con PyTorch la
  referencia del modelo entrenado, del de ventana y de `scale_1024x12` a partir de `model.pt`. El
  `weights.bin` que escribió es idéntico byte a byte al que carga nuestro motor, y los golden de
  todos los backends pasaron contra esa referencia (`fuera=0`, 50/50 tokens greedy).
- **Reloj:** 1 575 de 1 590 MHz antes y después de nuestras corridas. Al final de nuestras corridas
  estaba activo el límite de potencia por software (`0x4`, 48 W a 75 °C) sin bajar el reloj.
- **Precisión:** FP32 en los dos lados. La T4 (Turing) no tiene TF32: sus tensor cores son solo
  FP16 e INT8, así que cuBLAS en FP32 tampoco los usa.

| Escenario | Caso | Unidad | Nuestro mejor | Implementación | Torch-GPU | Torch compilado | **Torch-GPU / nuestro** | Compilado / nuestro |
|---|---|---|---:|---|---:|---:|---:|---:|
| S1 | batch 1, contexto 32 | ms/token | 0,540 | GPU `opt` | 6,52 | 2,89 | **12,1×** | 5,3× |
| S1 | batch 1, contexto 256 | ms/token | 0,703 | GPU `opt` | 6,22 | 2,11 | **8,8×** | 3,0× |
| S2 | batch 1, contexto 2048 | ms/token | 7,67 | GPU `opt` | 9,47 | 15,02 | **1,23×** | 1,96× |
| S2 | batch 16, contexto 2048 | ms/token | 38,05 | GPU `opt` | 47,30 | 47,17 | **1,24×** | 1,24× |
| S3 | prompt 512 | ms al 1.er token | 231,3 | GPU `opt` | 64,34 | 67,24 | **0,28×** | 0,29× |
| S3 | prompt 2048 | ms al 1.er token | 1 126,1 | GPU `opt` | 314,2 | 308,3 | **0,28×** | 0,27× |
| S4 | N 512, causal completa | ms | 1,71 | GPU fusionada | 0,514 | 0,444 | **0,30×** | 0,26× |
| S4 | N 512, ventana 128 | ms | 0,929 | GPU fusionada | 0,458 | 0,602 | **0,49×** | 0,65× |
| S4 | N 1024, causal completa | ms | 5,94 | GPU fusionada | 0,735 | 0,989 | **0,12×** | 0,17× |
| S4 | N 1024, ventana 128 | ms | 1,80 | GPU fusionada | 1,54 | 1,68 | **0,86×** | 0,93× |
| S4 | N 2048, causal completa | ms | 21,60 | GPU fusionada | 3,27 | 3,91 | **0,15×** | 0,18× |
| S4 | N 2048, ventana 128 | ms | 3,72 | GPU fusionada | 7,15 | 6,50 | **1,92×** | 1,75× |
| S5 | top-p 0,9, batch 1 | ms | 0,063 | cpu-seq | 0,368 | 0,253 | **5,9×** | 4,0× |
| S5 | top-p 0,9, batch 64 | ms | 0,183 | GPU | 0,383 | 0,407 | **2,1×** | 2,2× |
| S6 | 768 merges, corpus completo | ms | 258,3 | GPU | 1 711,6 (HF, CPU) | — | **6,6×** | — |
| S7 | 16 clientes, prompt 64, 64 tokens | tokens/s | 5 955,6 | GPU `opt` | 3 012,4 | — | **1,98×** | — |

En S7 el cociente es nuestro / Torch, porque son tokens/s: mayor que 1 sigue siendo ganar.
S5 con las copias PCIe incluidas en la GPU: 0,140 ms (batch 1) y 0,268 ms (batch 64).

#### Dónde ganamos y por qué

- **S1 (decode del modelo entrenado), 8,8–12×.** El modelo de 5 M parámetros hace muy poco trabajo
  por token: leer los 20 MB de pesos a 320 GB/s cuesta ~0,06 ms. Lo que pesa es lanzar kernels. En
  PyTorch eager cada operación pasa por el dispatch de Python (6 capas × ~15 operaciones). Nuestro
  motor lanza los kernels desde C++ y el GEMV junta filas.
- **Torch compilado no usó CUDA graphs.** `bench_torch.py` usa `mode="reduce-overhead"`, que debería
  grabar el paso en un CUDA graph. El log de Inductor dice `skipping cudagraphs due to mutated
  inputs`: el KV cache se escribe en su lugar (`copy_`). Por eso el compilado queda en 2,1–2,9 ms y
  no en el piso de ancho de banda. Es una limitación del script de referencia, no algo que
  hayamos elegido; en el informe se dice así.
- **S2 (decode de escala), 1,23×.** Con 154 M parámetros (618 MB) el decode sí es de ancho de banda:
  el piso es ~1,9 ms por token. Nuestros 7,67 ms (batch 1) contra 9,47 ms: los dos lejos del piso,
  ganamos por menos lanzamientos. El compilado es peor que el eager (15 ms): sin CUDA graphs, los
  kernels que genera Inductor para la atención con máscara no ayudan.
- **S4 con ventana 128 y N = 2048, 1,92×.** `bench_torch.py` arma la ventana con un `attn_mask`
  explícito. Con una máscara arbitraria, `scaled_dot_product_attention` no puede usar el kernel
  flash y calcula los N² puntajes. Nuestra fusionada salta los bloques fuera de la ventana: hace
  ~N·W en lugar de N². A N = 2048 eso es 16× menos trabajo, y alcanza para ganar aunque nuestro
  kernel sea más lento por operación (a N = 512 y 1024 todavía no alcanza).
- **S5, 2,1–5,9×.** Con batch 1 gana la CPU: 1 024 logits caben en caché y no hay lanzamiento. Con
  batch 64 gana nuestro kernel en GPU (un bloque por fila). PyTorch hace `sort` + `cumsum` + máscara,
  varias pasadas y varios kernels.
- **S6, 6,6×.** Es el resultado de §6.2.5: el histograma en GPU contra el entrenamiento de Hugging
  Face en CPU. No es el mismo trabajo (pre-tokenización distinta): es un punto de referencia.
- **S7 (servidor), 1,98×.** Batching continuo con 16 slots contra el bucle de generación de
  `bench_torch.py`. Es la suma de S1 más el batching.
  Con el sampling del servidor en la GPU (EXP-009), S7 sube 1,67× más: 9 378 contra 5 613 tokens/s
  en esa sesión. Esa fila entra al scoreboard cuando se vuelva a correr el notebook 03, que ya mide
  los dos samplers (PyTorch se midió en otra sesión).

#### Dónde perdemos y por qué

- **S3 (prefill), 0,28×.** El prefill de 2048 tokens son ~0,72 TFLOP (0,62 en los lineales y 0,10
  en la atención causal). Eso da 0,64 TFLOP/s nuestros contra 2,30 de PyTorch, de un pico FP32 de
  8,1: 8 % contra 28 %. El prefill es de cómputo, y ahí cuBLAS le saca ~4× a nuestra GEMM con
  tiles en memoria compartida (sin doble buffer, sin registros por hilo en bloques de 8×8, sin
  cargas vectoriales). Si se usa S4 para descontar la atención (12 capas × 21,6 ms ≈ 260 ms), a
  nuestros lineales les quedan ~870 ms: ~0,7 TFLOP/s. Es una estimación; el reparto real lo da nsys
  en el #38.
- **S4 con causal completa, 0,12–0,30×.** Aquí PyTorch usa el kernel flash de
  `scaled_dot_product_attention` (`is_causal=True`, sin máscara). A N = 2048 hace ~8,6 GFLOP en
  3,27 ms (2,6 TFLOP/s); la nuestra, 0,40 TFLOP/s. La hipótesis de EXP-008 sigue: la memoria
  compartida limita la ocupación y cada hilo calcula un solo puntaje por paso. Falta confirmarlo con
  ncu.

#### Ruido de PyTorch en CPU

Las corridas de PyTorch en CPU de esta sesión tienen rangos muy grandes: S1 con contexto 32 da
72 ms de mediana con mínimo 11,5 y máximo 148, y S5 con batch 64 va de 8,9 a 60 ms. La línea base
también los tenía, más chicos. Nuestras CPU, en la misma sesión, fueron estables (S1: 6,52–7,22 ms).
Esos números de PyTorch en CPU no entran en el resumen ni en las conclusiones: el resumen compara
contra Torch-GPU, como pide §6.3.

### Línea base (gpu-naive), commit `ec97f37`, Tesla T4

Análisis en `docs/experiments/EXP-005.md`; CSV en `docs/experiments/data/exp005_*.csv`.

| Escenario | Caso | Unidad | cpu-seq (seq) | cpu-mt (mt) | gpu (naive) | HF tokenizers (cpu) | torch cpu (eager) | torch gpu (compiled) | torch gpu (eager) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| S1 | batch 1, context 32 | ms/token | 6.52 [6.34–7.04] | 4.07 [3.92–4.26] | 3.80 [3.78–4.70] | — | 7.75 [4.74–14.56] | 2.80 [2.63–3.17] | 4.53 [4.42–4.93] |
| S1 | batch 1, context 256 | ms/token | 7.82 [7.58–8.09] | 4.42 [4.29–4.84] | 4.33 [4.31–4.35] | — | 5.59 [5.21–5.95] | 1.99 [1.90–2.15] | 4.95 [4.79–6.61] |
| S2 | batch 1, context 2048 | ms/token | — | — | 23.24 [23.05–23.75] | — | — | 15.36 [15.16–15.77] | 9.17 [8.67–10.31] |
| S2 | batch 16, context 2048 | ms/token | — | — | 140.0 [138.9–141.4] | — | — | 47.82 [46.47–85.32] | 47.99 [47.07–48.78] |
| S3 | prompt 512 | ms to first token | — | — | 3309.2 [3240.1–3392.8] | — | — | 60.09 [58.92–61.46] | 59.14 [57.65–61.52] |
| S3 | prompt 2048 | ms to first token | — | — | 16232.7 [16023.7–16512.9] | — | — | 281.0 [277.2–281.8] | 290.5 [288.4–293.4] |
| S4 | N 512, full causal | ms | — | — | 7.68 [7.47–7.69] | — | — | 0.428 [0.409–0.539] | 0.466 [0.459–0.503] |
| S4 | N 512, window 128 | ms | — | — | 3.30 [3.29–3.31] | — | — | 0.593 [0.552–0.662] | 0.465 [0.455–0.487] |
| S4 | N 1024, full causal | ms | — | — | 24.29 [23.46–25.74] | — | — | 0.988 [0.945–1.063] | 0.725 [0.696–0.748] |
| S4 | N 1024, window 128 | ms | — | — | 5.60 [5.37–5.77] | — | — | 1.65 [1.60–1.76] | 1.39 [1.38–1.64] |
| S4 | N 2048, full causal | ms | — | — | 112.0 [106.6–114.0] | — | — | 3.92 [3.81–4.08] | 3.43 [2.74–3.70] |
| S4 | N 2048, window 128 | ms | — | — | 13.16 [12.23–13.59] | — | — | 7.47 [7.22–7.75] | 7.20 [7.03–7.34] |
| S5 | top-p 0.9, vocab 1024, batch 1 | ms | 0.055 [0.052–0.101] | — | — | — | 0.186 [0.180–0.208] | 0.239 [0.223–0.317] | 0.372 [0.359–0.388] |
| S5 | top-p 0.9, vocab 1024, batch 64 | ms | 4.78 [4.71–5.10] | — | — | — | 5.68 [5.55–6.27] | 0.271 [0.255–0.305] | 0.360 [0.335–0.389] |
| S6 | 768 merges, corpus completo | ms | 8356.0 [7677.1–8967.1] | — | 255.0 [252.8–256.2] | 1080.2 [1061.9–1256.4] | — | — | — |
| S7 | 16 clients, prompt 64, 64 new tokens | tokens/s | 79.86 [79.07–80.33] | 121.5 [111.9–142.4] | 1890.8 [1885.5–1895.0] | — | 845.9 [247.0–914.2] | — | 3181.7 [2804.6–3301.2] |

S7 compilado no aparece: `bench_torch.py` solo lo corre en eager.
