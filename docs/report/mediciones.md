# Mediciones de §6.2

Todas en la T4 de Colab con el código de `opt` (EXP-008). La primera sección es la corrida final del
notebook 07, de la que salen las tablas y figuras del cuerpo. Las siguientes son las corridas
anteriores, una por parte de §6.2, que se conservan como registro: cada una dice su commit, su sesión
y dónde están sus datos.

## Corrida final: notebook 07, commit `521551f`

- **Sesión:** 2026-12-18, de 23:58 a 01:06 UTC, en la misma sesión que el scoreboard final y después
  de él. La GPU estuvo a 1 590 MHz al terminar los kernels y a 585 MHz al terminar los barridos, sin
  ningún motivo de throttling registrado.
- **Datos:** `data/final/kernels.csv`, `sweeps.csv` (prefill, decode, batching, memoria del KV
  cache, tokenizer, concurrencia e hilos, con los dos samplers del servidor), `tokenizer_hf.csv`,
  `metrics.csv` y `lscpu.txt`. Las tablas salen de `python/crossover.py` y `python/sweeps_table.py`
  sobre esos CSV. Cada celda da la mediana y, entre corchetes, el mínimo y el máximo; "(3)" y "(5)" marcan
  las mediciones con menos de 10 corridas: las de más de 1 s y las del servidor.
- **Qué se midió:** GPU con `opt`; CPU solo en `trained` y `scale_512x12`, hasta 512 tokens; CPU-mt
  con 2 hilos salvo en el barrido de hilos (1, 2, 4 y 8).

**Lo que cambió respecto de las corridas anteriores** (las secciones de abajo):
- **Los cruces CPU/GPU son los mismos con d_model 1024.** Con d_model 256, donde todo tarda
  microsegundos, cinco se corren un paso de la grilla:
  - atención, solo kernel: de 4 a 16 filas;
  - convolución con PCIe: de 64 a 16;
  - GELU con PCIe: de 1 a 4;
  - layer norm con PCIe: de 64 a 256;
  - sampling, solo kernel: de 4 a 1 fila.
- **CPU-mt acelera algo menos:** con 2 hilos, el prefill 1,74× en el entrenado y 1,58× en
  `scale_512x12` (antes 1,79× y 1,90×), y el decode 1,41× (antes 1,52×). Con 4 y 8 hilos el decode ya no queda por debajo de cpu-seq (1,11× y
  1,04×, antes 0,86× y 0,79×), pero pierde casi todo lo ganado. Las bandas de la figura de hilos
  muestran por qué no hay que leer mucho en eso: el prefill con 2 hilos va de 836 a 1 618 ms.
- **El servidor con los dos samplers, en la misma sesión:** 16 clientes, 6 038 contra 10 125
  tokens/s y latencia p50 de 169 contra 100 ms; con 64 slots, 7 528 contra 15 750 tokens/s.
- **Tokenizer:** entrenar 768 merges, 8 387 ms en cpu-seq y 245 ms en GPU (34×); Hugging Face,
  1 095 ms. La GPU sigue ganando, pero a Hugging Face 4,5× (antes 7×).
- **Métricas:** el atómico da ~9 ns sin lectores y 18–21 ns con lectores sin pausa; el mutex, de 10
  a 103 ns. Es la misma conclusión: el costo del atómico casi no depende de los lectores.
- **La anomalía del decode del entrenado sigue:** con KV cache, el contexto 256 (0,906 ms) es más
  rápido que el 128 (1,077 ms).

### Kernel por kernel (§6.2.1): cruces

| Kernel | d_model | CPU | Cruce, solo kernel | Cruce, con PCIe | Más grande: CPU / GPU (ms) |
|---|---:|---|---|---|---|
| attention | 256 | cpu-mt | 16 filas | 64 filas | 256 filas: 6.957 / 0.4756 |
| attention | 1024 | cpu-mt | 16 filas | 16 filas | 2048 filas: 1927 / 20.53 |
| bpe_encode | — | cpu-seq | — | no hay (CPU gana en 2162547 bytes) | 2162547 bytes: 82.88 / 242.5 |
| causal_conv | 256 | cpu-seq | 16 filas | 16 filas | 256 filas: 0.4956 / 0.01538 |
| causal_conv | 1024 | cpu-seq | 4 filas | 16 filas | 2048 filas: 11.93 / 0.1084 |
| embedding | 256 | cpu-seq | 256 filas | no hay (CPU gana en 256 filas) | 256 filas: 0.02233 / 0.01066 |
| embedding | 1024 | cpu-seq | 64 filas | no hay (CPU gana en 2048 filas) | 2048 filas: 1.079 / 0.09939 |
| gelu | 256 | cpu-mt | desde el primero (1 filas) | 4 filas | 256 filas: 1.837 / 0.01266 |
| gelu | 1024 | cpu-mt | desde el primero (1 filas) | desde el primero (1 filas) | 2048 filas: 108.5 / 0.3189 |
| layernorm | 256 | cpu-seq | 16 filas | 256 filas | 256 filas: 0.2054 / 0.01373 |
| layernorm | 1024 | cpu-seq | 16 filas | 64 filas | 2048 filas: 6.351 / 0.1449 |
| linear_fc1 | 256 | cpu-mt | desde el primero (1 filas) | desde el primero (1 filas) | 256 filas: 42.22 / 0.3789 |
| linear_fc1 | 1024 | cpu-mt | desde el primero (1 filas) | desde el primero (1 filas) | 2048 filas: 5712 / 20.75 |
| linear_fc2 | 256 | cpu-mt | desde el primero (1 filas) | desde el primero (1 filas) | 256 filas: 44.21 / 0.3785 |
| linear_fc2 | 1024 | cpu-mt | desde el primero (1 filas) | desde el primero (1 filas) | 2048 filas: 7779 / 20.42 |
| linear_logits | 256 | cpu-mt | desde el primero (1 filas) | desde el primero (1 filas) | 256 filas: 43.49 / 0.3298 |
| linear_logits | 1024 | cpu-mt | desde el primero (1 filas) | desde el primero (1 filas) | 2048 filas: 1467 / 4.833 |
| linear_proj | 256 | cpu-mt | desde el primero (1 filas) | desde el primero (1 filas) | 256 filas: 10.27 / 0.1145 |
| linear_proj | 1024 | cpu-mt | desde el primero (1 filas) | desde el primero (1 filas) | 2048 filas: 1441 / 4.886 |
| linear_qkv | 256 | cpu-mt | desde el primero (1 filas) | desde el primero (1 filas) | 256 filas: 32.4 / 0.2748 |
| linear_qkv | 1024 | cpu-mt | desde el primero (1 filas) | desde el primero (1 filas) | 2048 filas: 5211 / 15.67 |
| residual_add | 256 | cpu-seq | 256 filas | no hay (CPU gana en 256 filas) | 256 filas: 0.01806 / 0.008928 |
| residual_add | 1024 | cpu-seq | 64 filas | no hay (CPU gana en 2048 filas) | 2048 filas: 0.8907 / 0.1041 |
| sampling | — | cpu-seq | desde el primero (1 filas) | 4 filas | 2048 filas: 197.6 / 3.846 |

### Barridos (§6.2.2–6.2.6)

Los modelos de escala se nombran por su tamaño: `1024×12, w128` es `scale_1024x12_w128`.

#### prefill

| Modelo | Caso | Unidad | cpu-seq (seq) | cpu-mt (mt) | gpu (opt) |
|---|---|---|---:|---:|---:|
| entrenado | prompt 32 | ms to first token | 184.7 [181.2–201.1] | 197.9 [100.4–208.7] | 2.365 [2.358–2.432] |
| entrenado | prompt 128 | ms to first token | 755.8 [746.7–841.4] | 411.7 [406.7–440.9] | 4.405 [4.392–4.418] |
| entrenado | prompt 256 | ms to first token | 1572 [1544–1706] (3) | 867.1 [838.1–1624] | 7.916 [7.907–7.954] |
| 512×12 | prompt 32 | ms to first token | 1605 [1527–1608] (3) | 824.2 [811.6–1594] | 12.73 [7.43–12.76] |
| 512×12 | prompt 128 | ms to first token | 6261 [6195–6461] (3) | 4015 [3303–4630] (3) | 17.68 [13.81–18.11] |
| 512×12 | prompt 512 | ms to first token | 26 140 [25 930–26 380] (3) | 16 240 [16 240–16 340] (3) | 56.84 [56.64–57.52] |
| 512×12 | prompt 2048 | ms to first token | — | — | 308.1 [306.8–309.1] |
| 768×12 | prompt 32 | ms to first token | — | — | 9.43 [8.884–9.594] |
| 768×12 | prompt 128 | ms to first token | — | — | 31.02 [30.73–31.53] |
| 768×12 | prompt 512 | ms to first token | — | — | 122.9 [121.8–124.4] |
| 768×12 | prompt 2048 | ms to first token | — | — | 627.1 [625.9–629.6] |
| 1024×6 | prompt 32 | ms to first token | — | — | 10.05 [9.858–16.59] |
| 1024×6 | prompt 128 | ms to first token | — | — | 26.63 [26.13–32.81] |
| 1024×6 | prompt 512 | ms to first token | — | — | 105.7 [105.4–106.7] |
| 1024×6 | prompt 2048 | ms to first token | — | — | 517 [508–518.1] |
| 1024×12 | prompt 32 | ms to first token | — | — | 15.06 [14.47–15.2] |
| 1024×12 | prompt 128 | ms to first token | — | — | 53.75 [53.07–54.3] |
| 1024×12 | prompt 512 | ms to first token | — | — | 212.9 [212.1–213.5] |
| 1024×12 | prompt 2048 | ms to first token | — | — | 1040 [1039–1042] (3) |
| 1024×12, w128 | prompt 32 | ms to first token | — | — | 15.16 [14.86–32.92] |
| 1024×12, w128 | prompt 128 | ms to first token | — | — | 53.86 [53.45–54.31] |
| 1024×12, w128 | prompt 512 | ms to first token | — | — | 203.2 [202.4–205] |
| 1024×12, w128 | prompt 2048 | ms to first token | — | — | 835 [830.1–840.5] |
| 1024×12, w512 | prompt 32 | ms to first token | — | — | 16.23 [15.85–32.88] |
| 1024×12, w512 | prompt 128 | ms to first token | — | — | 54.31 [53.98–54.93] |
| 1024×12, w512 | prompt 512 | ms to first token | — | — | 217.6 [216.7–218.6] |
| 1024×12, w512 | prompt 2048 | ms to first token | — | — | 928.9 [921.9–934.8] |

#### decode

| Modelo | Caso | Unidad | cpu-seq (seq) | cpu-mt (mt) | gpu (opt) |
|---|---|---|---:|---:|---:|
| entrenado | context 32, kv cache | ms/token | 6.841 [6.542–7.896] | 4.257 [4.162–6.05] | 0.9155 [0.8992–0.9339] |
| entrenado | context 32, no cache | ms/token | 201.4 [183.1–216.7] | 104.6 [101.7–118.9] | 3.103 [3.094–3.128] |
| entrenado | context 64, kv cache | ms/token | 6.822 [6.532–6.929] | 4.451 [4.219–4.673] | 0.9687 [0.9516–0.9798] |
| entrenado | context 64, no cache | ms/token | 379.8 [375.4–420.1] | 395.7 [208.3–432.2] | 4.043 [4.022–4.066] |
| entrenado | context 128, kv cache | ms/token | 6.954 [6.42–7.162] | 4.425 [4.204–4.696] | 1.077 [1.062–1.108] |
| entrenado | context 128, no cache | ms/token | 797 [755.9–834] | 419.5 [409.8–430.3] | 5.866 [5.847–5.932] |
| entrenado | context 256, kv cache | ms/token | 7.196 [6.969–8.11] | 4.95 [4.627–5.154] | 0.9062 [0.7467–1.249] |
| entrenado | context 256, no cache | ms/token | 1542 [1535–1544] (3) | 861.8 [838.2–1639] | 4.725 [4.71–4.761] |
| 1024×12 | context 32, kv cache | ms/token | — | — | 3.61 [3.599–3.628] |
| 1024×12 | context 32, no cache | ms/token | — | — | 15.12 [14.84–15.27] |
| 1024×12 | context 64, kv cache | ms/token | — | — | 3.695 [3.667–3.718] |
| 1024×12 | context 64, no cache | ms/token | — | — | 27.63 [27.25–27.95] |
| 1024×12 | context 128, kv cache | ms/token | — | — | 3.895 [3.854–3.923] |
| 1024×12 | context 128, no cache | ms/token | — | — | 54.21 [53.51–54.81] |
| 1024×12 | context 256, kv cache | ms/token | — | — | 4.317 [4.218–4.44] |
| 1024×12 | context 256, no cache | ms/token | — | — | 106.3 [105.2–106.9] |
| 1024×12 | context 512, kv cache | ms/token | — | — | 4.774 [4.673–4.907] |
| 1024×12 | context 512, no cache | ms/token | — | — | 215.4 [214.6–216.1] |
| 1024×12 | context 1024, kv cache | ms/token | — | — | 5.656 [5.496–5.93] |
| 1024×12 | context 1024, no cache | ms/token | — | — | 466 [465–467.9] |
| 1024×12 | context 2048, kv cache | ms/token | — | — | 7.392 [7.222–7.873] |
| 1024×12 | context 2048, no cache | ms/token | — | — | 1068 [1067–1069] (3) |
| 1024×12, w512 | context 32, kv cache | ms/token | — | — | 3.644 [3.545–3.659] |
| 1024×12, w512 | context 32, no cache | ms/token | — | — | 15.46 [15.23–15.51] |
| 1024×12, w512 | context 64, kv cache | ms/token | — | — | 3.777 [3.75–4.221] |
| 1024×12, w512 | context 64, no cache | ms/token | — | — | 28.82 [28.09–29.43] |
| 1024×12, w512 | context 128, kv cache | ms/token | — | — | 3.968 [3.936–5.611] |
| 1024×12, w512 | context 128, no cache | ms/token | — | — | 55.13 [54.54–55.59] |
| 1024×12, w512 | context 256, kv cache | ms/token | — | — | 4.387 [4.35–4.453] |
| 1024×12, w512 | context 256, no cache | ms/token | — | — | 108.3 [106.6–109.7] |
| 1024×12, w512 | context 512, kv cache | ms/token | — | — | 4.755 [4.641–4.868] |
| 1024×12, w512 | context 512, no cache | ms/token | — | — | 219.9 [218.5–220.6] |
| 1024×12, w512 | context 1024, kv cache | ms/token | — | — | 4.685 [4.571–4.838] |
| 1024×12, w512 | context 1024, no cache | ms/token | — | — | 459.7 [457.8–461.4] |
| 1024×12, w512 | context 2048, kv cache | ms/token | — | — | 4.739 [4.626–4.819] |
| 1024×12, w512 | context 2048, no cache | ms/token | — | — | 949.8 [940.1–955.3] |
| 1024×12, w128 | context 32, kv cache | ms/token | — | — | 3.661 [3.556–3.927] |
| 1024×12, w128 | context 32, no cache | ms/token | — | — | 15.68 [15.65–15.83] |
| 1024×12, w128 | context 64, kv cache | ms/token | — | — | 3.78 [3.748–3.817] |
| 1024×12, w128 | context 64, no cache | ms/token | — | — | 29.02 [28.31–29.8] |
| 1024×12, w128 | context 128, kv cache | ms/token | — | — | 3.987 [3.947–4.02] |
| 1024×12, w128 | context 128, no cache | ms/token | — | — | 56.5 [55.46–57.81] |
| 1024×12, w128 | context 256, kv cache | ms/token | — | — | 4.11 [4.018–4.16] |
| 1024×12, w128 | context 256, no cache | ms/token | — | — | 110.1 [109.8–110.6] |
| 1024×12, w128 | context 512, kv cache | ms/token | — | — | 3.978 [3.932–4.13] |
| 1024×12, w128 | context 512, no cache | ms/token | — | — | 214.8 [212.8–216.4] |
| 1024×12, w128 | context 1024, kv cache | ms/token | — | — | 4.045 [3.97–4.148] |
| 1024×12, w128 | context 1024, no cache | ms/token | — | — | 430.8 [429.2–431.8] |
| 1024×12, w128 | context 2048, kv cache | ms/token | — | — | 4.116 [4.014–4.203] |
| 1024×12, w128 | context 2048, no cache | ms/token | — | — | 862.2 [859.2–864.7] |

#### batching

| Modelo | Caso | Unidad | cpu-seq (seq) | cpu-mt (mt) | gpu (opt) | gpu (opt, sampler gpu) |
|---|---|---|---:|---:|---:|---:|
| entrenado | max batch 1, 64 clients | tokens/s | 78.34 [77.83–78.57] (5) | 115.4 [112.6–118.6] (5) | 1574 [1478–1638] (5) | 1623 [1482–1636] (5) |
| entrenado | max batch 4, 64 clients | tokens/s | 79.58 [78.51–80.36] (5) | 124.1 [117.6–124.9] (5) | 3700 [3563–4126] (5) | 5172 [5083–5490] (5) |
| entrenado | max batch 16, 64 clients | tokens/s | 79.99 [78.34–80.82] (5) | 126.9 [120.1–128.3] (5) | 5964 [5474–6017] (5) | 9868 [9380–9984] (5) |
| entrenado | max batch 64, 64 clients | tokens/s | 81.03 [80.85–81.99] (5) | 124.3 [118–129.4] (5) | 7528 [7455–7584] (5) | 15 750 [15 700–15 860] (5) |

#### kv_memory

| Modelo | Caso | Unidad | calculado |
|---|---|---|---:|
| entrenado | slots 1 | MiB | 3.018 |
| entrenado | slots 4 | MiB | 12.07 |
| entrenado | slots 16 | MiB | 48.28 |
| entrenado | slots 64 | MiB | 193.1 |
| 1024×12 | slots 1 | MiB | 192.1 |
| 1024×12 | slots 4 | MiB | 768.6 |
| 1024×12 | slots 16 | MiB | 3074 |
| 1024×12 | slots 64 | MiB | 12 300 |

#### tokenizer

| Modelo | Caso | Unidad | cpu-seq (seq) | gpu (naive) | hf-tokenizers (rust) |
|---|---|---|---:|---:|---:|
| - | train 256 merges, 2.16 MB | ms | 3533 [2977–4075] (3) | 110.3 [107.5–152.8] (3) | 1882 [1141–1885] (3) |
| - | train 512 merges, 2.16 MB | ms | 5449 [5414–6811] (3) | 176.6 [176.3–178.9] (3) | 1092 [1083–1138] (3) |
| - | train 768 merges, 2.16 MB | ms | 8387 [7895–9007] (3) | 244.7 [243.4–248] (3) | 1095 [1073–1105] (3) |
| - | encode 2.16 MB | ms | 86.51 [84.63–96.25] | 242.8 [237.1–251.8] | 1714 [1651–1781] (3) |
| - | encode 2.16 MB, batch of lines | ms | — | — | 915.3 [902.7–923.4] (3) |

#### concurrency

| Modelo | Caso | Unidad | cpu-seq (seq) | cpu-mt (mt) | gpu (opt) | gpu (opt, sampler gpu) |
|---|---|---|---:|---:|---:|---:|
| entrenado | 1 clients | tokens/s | 78.14 [73.48–79.53] (5) | 130.8 [80.49–133.7] (5) | 1606 [1447–1655] (5) | 1462 [1389–1521] (5) |
| entrenado | 1 clients, latency p50 | ms | 821.4 [806.2–868.3] (5) | 488.7 [480.5–840.6] (5) | 39.51 [38.65–44.91] (5) | 43.56 [41.49–45.73] (5) |
| entrenado | 1 clients, latency p95 | ms | 831.5 [812.8–882.4] (5) | 496.6 [484.7–860.6] (5) | 41.15 [38.75–45.15] (5) | 46.04 [43.55–50.78] (5) |
| entrenado | 1 clients, first token p50 | ms | 379.9 [372.9–419] (5) | 206.3 [201.5–389.8] (5) | 1.782 [1.772–2.182] (5) | 1.79 [1.785–1.824] (5) |
| entrenado | 1 clients, first token p95 | ms | 393.5 [377.3–424.9] (5) | 218.4 [205.4–395.7] (5) | 1.833 [1.813–2.215] (5) | 1.823 [1.804–2.331] (5) |
| entrenado | 4 clients | tokens/s | 79.67 [78.91–80.31] (5) | 111.9 [108.8–136.2] (5) | 4163 [4059–4190] (5) | 5045 [4599–5188] (5) |
| entrenado | 4 clients, latency p50 | ms | 3173 [3114–3271] (5) | 2063 [1880–2200] (5) | 61.25 [60.68–61.8] (5) | 49.64 [48.58–55.36] (5) |
| entrenado | 4 clients, latency p95 | ms | 3864 [3499–3936] (5) | 3161 [1906–3247] (5) | 62.71 [61.55–67.99] (5) | 54.29 [50.02–62.77] (5) |
| entrenado | 4 clients, first token p50 | ms | 760.9 [751.6–798.2] (5) | 536.9 [530–650.4] (5) | 4.697 [4.23–4.77] (5) | 3.803 [3.618–4.843] (5) |
| entrenado | 4 clients, first token p95 | ms | 1552 [1527–1596] (5) | 1291 [858–1346] (5) | 7.674 [7.569–7.704] (5) | 7.363 [7.132–8.07] (5) |
| entrenado | 16 clients | tokens/s | 78.81 [77.96–80.87] (5) | 126.1 [119.7–127.9] (5) | 6038 [5376–6084] (5) | 10 130 [9541–10 210] (5) |
| entrenado | 16 clients, latency p50 | ms | 13 010 [12 670–13 130] (5) | 8103 [7996–9001] (5) | 168.7 [167–188.7] (5) | 100 [99.6–106.2] (5) |
| entrenado | 16 clients, latency p95 | ms | 13 620 [12 780–16 270] (5) | 9768 [8907–10 200] (5) | 180.7 [172.6–203.4] (5) | 107.9 [99.84–113.2] (5) |
| entrenado | 16 clients, first token p50 | ms | 2884 [2352–3093] (5) | 1870 [1453–2046] (5) | 14.57 [10.8–15.89] (5) | 13.86 [10.37–14.44] (5) |
| entrenado | 16 clients, first token p95 | ms | 5726 [5567–5950] (5) | 3432 [3267–4706] (5) | 27.45 [24.17–28.26] (5) | 26.23 [25.27–26.93] (5) |

#### threads

| Modelo | Caso | Unidad | cpu-seq (seq) | cpu-mt (mt) |
|---|---|---|---:|---:|
| entrenado | prefill 256, 1 thread | ms | 1509 [1507–1520] (3) | 1634 [1529–1658] (3) |
| entrenado | decode, context 256, 1 thread | ms/token | 6.754 [6.621–7.023] | 6.931 [6.7–7.125] |
| entrenado | prefill 256, 2 threads | ms | — | 867.3 [836.8–1618] |
| entrenado | decode, context 256, 2 threads | ms/token | — | 4.8 [4.6–5.4] |
| entrenado | prefill 256, 4 threads | ms | — | 872.9 [840.8–1647] |
| entrenado | decode, context 256, 4 threads | ms/token | — | 6.079 [5.667–6.723] |
| entrenado | prefill 256, 8 threads | ms | — | 970.2 [874.9–1766] |
| entrenado | decode, context 256, 8 threads | ms/token | — | 6.521 [5.519–6.803] |
| 512×12 | prefill 128, 1 thread | ms | 6400 [6219–6577] (3) | 6487 [6270–6653] (3) |
| 512×12 | prefill 128, 2 threads | ms | — | 4044 [3327–4637] (3) |
| 512×12 | prefill 128, 4 threads | ms | — | 3845 [3345–4909] (3) |
| 512×12 | prefill 128, 8 threads | ms | — | 3947 [3383–5279] (3) |

### Métricas: atómicos contra mutex (ns por token registrado)

| Lectores del `/metrics` | atomic | atomic relaxed | mutex |
|---|---:|---:|---:|
| ninguno | 9,5 | 8,8 | 10,3 |
| 1 cada 5 ms | 9,1 | 8,7 | 30,4 |
| 1 sin pausa | 18,5 | 18,1 | 63,4 |
| 2 sin pausa | 20,8 | 19,6 | 103,3 |

## Corridas anteriores

## 6.2.1 Kernel por kernel

- **Commit:** `56012c0` (PR #75).
- **Sesión:** 2026-12-16, de 20:59 a 21:08 UTC. La GPU estuvo a 1 590 MHz al inicio y al final, sin
  throttling, entre 50 y 67 °C.
- **Datos:** `data/s62_kernels.csv` y `data/s62_gpu.txt`. La tabla sale de `python/crossover.py`.
- **Cómo se midió:** con `bench_kernels`.
  - **Tamaños:** de 1 a 2 048 filas, con d_model 256 (el modelo entrenado, hasta su contexto de 256)
    y 1 024 (el de escala).
  - **Corridas:** mediana de 10 después de 3 de calentamiento. En CPU, las corridas de más de 1 s se
    midieron 3 veces después de 1 de calentamiento (columna `runs`): lineales con 256 filas o más
    con d_model 1 024, y la atención con 2 048.
  - **CPU:** CPU-mt usa 2 hilos, que son los de la VM. Lo compara con la mejor CPU que tiene el motor
    para ese kernel. Embedding, layer norm, convolución y residual el motor CPU-mt los corre en un
    hilo, así que se comparan con cpu-seq.
  - **GPU, "solo kernel":** la mejor implementación, medida con eventos CUDA.
  - **GPU, "con PCIe":** la que usa `opt`, más la copia de las activaciones de entrada y de la
    salida, desde y hacia memoria del host paginable (`std::vector`). Los pesos y el KV cache no se
    copian, porque en el motor viven en la GPU.

**Cómo se define el cruce:** es el menor tamaño desde el cual la GPU gana en él y en todos los
mayores.

| Kernel | d_model | CPU | Cruce, solo kernel | Cruce, con PCIe | Más grande: CPU / GPU (ms) |
|---|---:|---|---|---|---|
| attention | 256 | cpu-mt | 4 filas | 64 filas | 256 filas: 7.667 / 0.4084 |
| attention | 1024 | cpu-mt | 16 filas | 16 filas | 2048 filas: 1914 / 20.79 |
| bpe_encode | — | cpu-seq | — | no hay (CPU gana en 2162547 bytes) | 2162547 bytes: 82.42 / 302.3 |
| causal_conv | 256 | cpu-seq | 16 filas | 64 filas | 256 filas: 0.3356 / 0.01459 |
| causal_conv | 1024 | cpu-seq | 4 filas | 16 filas | 2048 filas: 11.65 / 0.1088 |
| embedding | 256 | cpu-seq | 256 filas | no hay (CPU gana en 256 filas) | 256 filas: 0.01519 / 0.01013 |
| embedding | 1024 | cpu-seq | 64 filas | no hay (CPU gana en 2048 filas) | 2048 filas: 1.086 / 0.1003 |
| gelu | 256 | cpu-mt | desde el primero (1 filas) | desde el primero (1 filas) | 256 filas: 1.836 / 0.01229 |
| gelu | 1024 | cpu-mt | desde el primero (1 filas) | desde el primero (1 filas) | 2048 filas: 60.06 / 0.3205 |
| layernorm | 256 | cpu-seq | 16 filas | 64 filas | 256 filas: 0.1995 / 0.01229 |
| layernorm | 1024 | cpu-seq | 16 filas | 64 filas | 2048 filas: 6.125 / 0.1453 |
| linear_fc1 | 256 | cpu-mt | desde el primero (1 filas) | desde el primero (1 filas) | 256 filas: 88.02 / 0.3806 |
| linear_fc1 | 1024 | cpu-mt | desde el primero (1 filas) | desde el primero (1 filas) | 2048 filas: 7265 / 21.27 |
| linear_fc2 | 256 | cpu-mt | desde el primero (1 filas) | desde el primero (1 filas) | 256 filas: 43.54 / 0.3796 |
| linear_fc2 | 1024 | cpu-mt | desde el primero (1 filas) | desde el primero (1 filas) | 2048 filas: 5842 / 20.87 |
| linear_logits | 256 | cpu-mt | desde el primero (1 filas) | desde el primero (1 filas) | 256 filas: 42.78 / 0.33 |
| linear_logits | 1024 | cpu-mt | desde el primero (1 filas) | desde el primero (1 filas) | 2048 filas: 1492 / 5.015 |
| linear_proj | 256 | cpu-mt | desde el primero (1 filas) | desde el primero (1 filas) | 256 filas: 21.12 / 0.1158 |
| linear_proj | 1024 | cpu-mt | desde el primero (1 filas) | desde el primero (1 filas) | 2048 filas: 1447 / 4.894 |
| linear_qkv | 256 | cpu-mt | desde el primero (1 filas) | desde el primero (1 filas) | 256 filas: 32.15 / 0.2826 |
| linear_qkv | 1024 | cpu-mt | desde el primero (1 filas) | desde el primero (1 filas) | 2048 filas: 4916 / 15.71 |
| residual_add | 256 | cpu-seq | 256 filas | no hay (CPU gana en 256 filas) | 256 filas: 0.01063 / 0.008048 |
| residual_add | 1024 | cpu-seq | 64 filas | no hay (CPU gana en 2048 filas) | 2048 filas: 0.7319 / 0.1017 |
| sampling | — | cpu-seq | 4 filas | 4 filas | 2048 filas: 149.9 / 3.842 |

### Lo que dicen los números

**Los lineales ganan en la GPU desde una fila, incluso con PCIe.** Con una sola fila (el decode), el
lineal qkv de d_model 1 024 lee W, que ocupa 3 072 × 1 024 × 4 B = 12,6 MB, y hace muy pocas cuentas
por byte.
- cpu-mt tarda 2,03 ms, o sea 6,2 GB/s: el ancho de banda de memoria que consigue la VM.
- El GEMV por warp tarda 0,058 ms, o sea 216 GB/s, el 67 % de los 320 GB/s de la T4.

La GPU gana 35× porque tiene 50× más ancho de banda, no por cómputo. Con 2 048 filas, fc1 son
2 · 2 048 · 1 024 · 4 096 = 17,2 GFLOP:
- en la GPU, 21,3 ms (0,81 TFLOP/s, el 10 % del pico);
- en cpu-mt, 7,3 s (2,4 GFLOP/s), 340× más.

Con 2 048 filas, las copias PCIe de las activaciones agregan entre 33 % (qkv, fc1) y 68 % (proj)
y no cambian el resultado.

**Los kernels elemento a elemento ganan en la GPU solo si los datos ya están ahí.**
- El residual con 2 048 filas tarda 0,73 ms en la CPU y 0,10 ms el kernel. Pero copiar una
  matriz de 8,4 MB de ida y otra de vuelta cuesta 3,9 ms: 4,3 GB/s desde memoria paginable.
- Embedding y residual hacen una suma por cada 8 a 12 bytes movidos. Con PCIe, la GPU no gana en
  ningún tamaño.

En el motor no se copian, porque las activaciones viven en la GPU entre un kernel y el siguiente.
Por eso el motor GPU corre todo el bloque en la GPU, y no solo los kernels caros. El GELU es la
excepción: `erf` es cara en la CPU (60 ms con 2 048 filas), así que gana incluso con PCIe.

**La atención gana desde 16 filas.** Con una fila, la CPU tarda 0,003 ms y la GPU 0,025 ms. La
atención naive son 4 lanzamientos (escribir K y V, scores, softmax, suma por V), y con una fila el
tiempo es casi todo lanzamiento. Con 2 048 filas, la fusionada gana 92× (1 914 contra 20,8 ms).
Hay que tener en cuenta que esta es la atención de un prefill (n queries contra n claves): la del
decode contra un contexto largo se mide en §6.2.3.

**Layer norm: la versión naive pierde y la de warp gana desde 16 filas.**
- Con un hilo por fila, la naive con 1 fila de 1 024 tarda 0,20 ms (un hilo suma 1 024 números,
  dos veces) contra 0,003 ms de la CPU.
- Con un warp por fila baja a 0,022 ms, pero sigue siendo casi todo lanzamiento.

**El sampling gana desde 4 filas.** Con 1 fila empatan (0,049 contra 0,051 ms): un bloque ocupa 1
de las 40 SM. Con 2 048 filas, la GPU gana 39×.

**El encode BPE no gana en la GPU en ningún tamaño.** Tarda unos 54 ms fijos, aunque el texto sea
de 1 KB, y 302 ms con el corpus completo, contra 82 ms en la CPU.
- La GPU aplica los 768 merges en orden de rango **sobre todo el texto**: 768 pasadas, cada una con
  varios lanzamientos.
- La CPU (`Tokenizer::encode`) trabaja pre-token por pre-token y solo aplica los merges que
  aparecen en cada trozo.

No es la misma cantidad de trabajo: en la GPU, el costo crece con merges × texto. Esto concuerda
con el piso de 54 ms, que no depende del tamaño. Es el mismo algoritmo que el entrenamiento (que sí
necesita las 768 pasadas), y para el encode es la elección equivocada en la GPU. Queda como
limitación.

### Anomalía sin explicar: CPU-mt a veces no acelera

En los lineales, cpu-mt con 2 hilos acelera una mediana de 1,87× sobre cpu-seq. Pero en 6 de 60
casos da entre 0,94× y 1,25×, con un rango min–max muy ancho. Algunos ejemplos:
- `linear_fc1` con d_model 256 y 256 filas: 88 ms contra 83 ms;
- `linear_fc1` con d_model 1 024 y 64 filas: 319 ms (rango 252–348) contra 347 ms.

El código es el mismo en todos los tamaños. La hipótesis es que el segundo vCPU de la VM de Colab no
siempre está disponible (es compartido). **El barrido de hilos del #34 la apoya** (sección
siguiente): con 2 hilos, el máximo de algunas corridas es el tiempo de 1 hilo.

## #34 — Barrido de hilos del motor CPU-mt

- **Commit:** `df4c55f` (PR #82).
- **Sesión:** 2026-12-17, 05:02–05:04 UTC.
- **Datos:** `data/s62_threads.csv`; topología en `data/s62_threads_lscpu.txt`.
- **Corridas:** 10 después de 3; si la primera corrida pasa de 1 s, 3 después de 1.

**La CPU de Colab:** `lscpu` dice 2 vCPU, `Thread(s) per core: 2`, `Core(s) per socket: 1`. Son
**dos hyperthreads de un solo núcleo físico**: comparten las unidades de punto flotante, la L1 y la
L2.

| Caso | cpu-seq | 1 hilo | 2 hilos | 4 hilos | 8 hilos |
|---|---:|---:|---:|---:|---:|
| Prefill 256, entrenado (ms) | 1 510 | 1 633 | **843** (824–1 603) | 847 | 857 |
| Decode, contexto 256, entrenado (ms/token) | 6,78 | 6,84 | **4,46** | 7,90 | 8,55 |
| Prefill 128, `scale_512x12` (ms) | 6 248 | 6 138 | **3 281** | 3 321 | 3 345 |

| Aceleración sobre cpu-seq | 2 hilos | 4 hilos | 8 hilos |
|---|---:|---:|---:|
| Prefill del entrenado | 1,79× | 1,78× | 1,76× |
| Decode del entrenado | 1,52× | 0,86× | 0,79× |
| Prefill de `scale_512x12` | 1,90× | 1,88× | 1,87× |

### Lo que dicen los números

- **Con 2 hyperthreads el prefill casi duplica (1,79× y 1,90×).** Yo esperaba que no: dos hilos en
  el mismo núcleo comparten las unidades de FMA. Que casi dupliquen dice que un hilo solo no las
  llena. El producto escalar de `cpu::linearColumns` suma en un solo acumulador
  (`acc += x[k] * w[k]`), y sin `-ffast-math` el compilador no puede reordenar esas sumas ni
  vectorizarlas: cada suma espera a la anterior (~4 ciclos de latencia) y el núcleo tiene lugar
  para las de otro hilo. Lo que limita a cpu-seq es la latencia, no el cómputo; el hyperthreading
  la tapa. **La hipótesis de que el hyperthreading explicaba la anomalía queda descartada.**
- **El pool cuesta poco en el prefill y algo en el decode.** Con 1 hilo, cpu-mt hace lo mismo que
  cpu-seq más el reparto: +8 % en el prefill del entrenado (con mucha variación entre corridas) y
  +1 % en el decode.
- **El decode no llega a 2× (1,52×).** Cada paso es una fila: cada `parallelFor` reparte poco
  trabajo (un lineal de 256 × 256 son 65 536 FMA), y la sincronización al final de cada operación
  pesa más que en el prefill.
- **Con más hilos que vCPU, el decode empeora y el prefill no.** Con 4 y 8 hilos el decode es más
  lento que cpu-seq (0,86× y 0,79×): en cada `parallelFor` hay hilos que esperan a que el sistema
  operativo les dé un vCPU, y el paso termina con el último. En el prefill cada bloque es grande y
  esa espera casi no se nota (1,76–1,88×).
- **La anomalía de §6.2.1:** con 2 hilos, el prefill del entrenado tiene mediana 843 ms pero máximo
  1 603 ms, el tiempo de 1 hilo; en `scale_512x12`, 3 281 con máximo 3 773. En algunas corridas el
  segundo vCPU no estuvo disponible (lo usaba otro proceso de la VM o el hipervisor). Eso explica
  los casos de §6.2.1 en que CPU-mt no aceleraba, y probablemente S1 del scoreboard, donde cpu-mt
  (7,05 ms) quedó más lento que cpu-seq (6,74 ms). Es la explicación más consistente con los datos,
  pero no la medí directamente (haría falta registrar el tiempo de CPU de cada hilo).

**Conclusión:** el número de hilos correcto en Colab es 2, el de vCPU; más hilos solo empeoran el
decode. La aceleración que se puede esperar es ~1,8× en el prefill y ~1,5× en el decode, y no está
garantizada en cada corrida porque el segundo vCPU es compartido.

## 6.2.2–6.2.4 y 6.2.6 — Prefill, decode, batching y concurrencia

- **Commit:** `2be948f` (PR #76).
- **Sesión:** 2026-12-16, de 21:58 a 22:51 UTC, a 1 590 MHz sin throttling, entre 48 y 61 °C.
- **Datos:** `data/s62_sweeps.csv`, `data/s62_metrics.csv` y `data/s62_sweeps_gpu.txt`. Las tablas
  salen de `python/sweeps_table.py`.
- **Qué se midió:**
  - GPU con el atajo `opt`.
  - CPU solo en `trained` y `scale_512x12`, hasta 512 tokens. Un prefill de 2 048 en cpu-seq con
    el modelo de escala tarda minutos por corrida.
  - Las corridas de más de 1 s se midieron 3 veces.

### Prefill (tiempo al primer token)

| Modelo | 32 | 128 | 512 | 2 048 |
|---|---:|---:|---:|---:|
| trained, cpu-seq / cpu-mt / GPU | 195 / 101 / 3,0 ms | 743 / 415 / 5,8 ms | (256: 1 561 / 841 / 8,3 ms) | — |
| scale_512x12, cpu-seq / cpu-mt / GPU | 1 604 / 815 / 11,1 ms | 6 248 / 3 261 / 13,5 ms | 25 730 / 15 500 / 55,2 ms | GPU 299 ms |
| scale_768x12, GPU | 9,1 ms | 30,4 ms | 119 ms | 604 ms |
| scale_1024x6, GPU | 7,1 ms | 25,7 ms | 102 ms | 499 ms |
| scale_1024x12, GPU | 14,6 ms | 51,8 ms | 205 ms | 1 005 ms |
| scale_1024x12_w512, GPU | 14,9 ms | 52,9 ms | 211 ms | 895 ms |
| scale_1024x12_w128, GPU | 14,6 ms | 52,1 ms | 198 ms | 807 ms |

**La GPU es 100× más rápida en el entrenado y 280× en el de escala.** El entrenado con 256 tokens
tarda 8,3 ms contra 841 ms en cpu-mt. `scale_512x12` con 512 tokens tarda 55 ms contra 15,5 s.
Con más filas, la GPU se acerca a su régimen de cómputo y la CPU no, como en §6.2.1.

**El costo escala como predice el conteo de FLOP:**
- **Duplicar las capas duplica el tiempo:** `scale_1024x6` contra `scale_1024x12` con 2 048
  tokens da 2,01×.
- **Duplicar d_model casi lo cuadruplica:** de 512 a 1 024 da 3,36×. Los lineales crecen con d²,
  y la parte de la atención y de los kernels elemento a elemento solo con d.
- **Con 2 048 tokens, la ventana se nota:** 1 005 ms sin ventana, 895 ms con 512 y 807 ms con
  128. La atención fusionada no lee los tiles de claves que quedan fuera de la ventana. Lo que
  sobra (807 ms) son los lineales, que la ventana no cambia.

**Ruido:** en `scale_512x12` con 32 tokens, el rango min–max es ancho (9,9–12,8 ms) y la mediana es
mayor que la de `scale_768x12` (9,1 ms). Fue el primer modelo que corrió en GPU después de las
corridas de CPU. Con 32 tokens el tiempo es casi todo lanzamientos, así que lo tomo como ruido y no
como un efecto del modelo.

### Decode según el contexto (ms por token, batch 1)

| Contexto | trained GPU, con / sin caché | trained cpu-seq, con / sin caché | scale_1024x12, con / sin caché | w512, con caché | w128, con caché |
|---:|---:|---:|---:|---:|---:|
| 32 | 0,94 / 3,2 | 6,3 / 181 | 3,6 / 14,9 | 3,6 | 3,6 |
| 128 | 1,11 / 5,9 | 6,7 / 743 | 3,8 / 52,6 | 3,9 | 3,9 |
| 256 | 0,80 / 4,8 | 7,4 / 1 658 | 4,3 / 103 | 4,3 | 4,0 |
| 512 | — | — | 4,7 / 209 | 4,7 | 4,0 |
| 1 024 | — | — | 5,6 / 451 | 4,7 | 4,0 |
| 2 048 | — | — | 7,4 / 1 036 | 4,6 | 4,0 |

**Con KV cache, el costo por token casi no crece; sin él, crece con el contexto.**
- Con caché, cada paso calcula una fila y lee las c claves ya guardadas. En `scale_1024x12`, de 32
  a 2 048 sube de 3,6 a 7,4 ms: los 3,8 ms extra son la atención sobre 2 048 posiciones en 12
  capas.
- Sin caché, cada token repite el prefill de los c tokens: de 14,9 a 1 036 ms, 140× más que con
  caché en 2 048. Crece casi lineal y no cuadrático porque, en este rango, mandan los lineales (un
  costo por fila). La parte cuadrática de la atención es menor.

**La ventana pone techo al decode.** Con ventana W, la atención lee como mucho W claves, así que el
costo deja de crecer a partir de c = W:
- con 512, se queda en 4,7 ms desde 512;
- con 128, en 4,0 ms desde 128.

Esto es lo que justifica las configuraciones con ventana para contextos largos.

**Anomalía sin explicar:** en el modelo entrenado en GPU, el decode con contexto 256 (0,80 ms) es
más rápido que con 128 (1,11 ms). El rango de 256 llega hasta 1,33 ms. El código es el mismo, y
256 es justo el contexto máximo del modelo. No encontré una causa en el código. Queda para revisar
con nsys (#38).

### Batching (servidor, modelo entrenado, 64 clientes)

| max_batch | cpu-seq | cpu-mt | GPU | KV cache del entrenado | KV cache de scale_1024x12 |
|---:|---:|---:|---:|---:|---:|
| 1 | 80 tok/s | 114 tok/s | 1 628 tok/s | 3,0 MiB | 192 MiB |
| 4 | 81 | 125 | 4 186 | 12 MiB | 769 MiB |
| 16 | 81 | 128 | 5 374 | 48 MiB | 3 074 MiB |
| 64 | 82 | 127 | 7 669 | 193 MiB | 12 297 MiB |

**En la GPU, el batching multiplica el throughput por 4,7. En la CPU no cambia nada.**
- **En la GPU:** un paso de decode con 1 fila está limitado por leer los pesos (§6.2.1: el GEMV va
  a 216 GB/s). Con B filas, los pesos se leen una vez para las B, así que el costo por token cae
  casi como 1/B hasta que pesan otros costos: el sampling en CPU, la copia de logits y la
  planificación.
- **En la CPU:** la CPU no está limitada por leer los pesos, sino por las operaciones de cada
  fila. Su costo por token es el mismo con cualquier B.

**Memoria del KV cache:** son 2 · capas · slots · contexto · d · 4 B (más la historia de la
convolución). Es lineal en los slots.
- El entrenado usa 3 MiB por slot.
- `scale_1024x12` usa 192 MiB por slot. Con 64 slots son 12 GiB de los 15 GiB de la T4; sumando
  los pesos, eso es casi el límite.

En el modelo de escala, la memoria del caché, y no el cómputo, es lo que limita el batch.

**Después: el sampling en la GPU (EXP-009).** El "sampling en CPU" de la lista de arriba era lo
que estancaba la curva entre 16 y 64: su costo crece lineal con las filas (~75 µs cada una). Con
`GpuBatchSampler`, en otra sesión y con los dos samplers medidos juntos, 64 slots pasan de 5 923 a
**15 628 tokens/s (2,64×)** y 16 slots de 5 630 a 9 895. Datos en
`../experiments/data/exp009_v1_sweeps.csv`.

### Concurrencia (servidor de 16 slots, 4 requests por cliente)

| Clientes | GPU: tok/s | GPU: latencia p50 / p95 | GPU: primer token p50 / p95 | cpu-seq: tok/s | cpu-seq: latencia p50 |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 649 | 38,5 / 39,4 ms | 1,8 / 1,8 ms | 81 | 790 ms |
| 4 | 4 191 | 60,9 / 61,4 ms | 4,7 / 7,7 ms | 81 | 3 120 ms |
| 16 | 6 121 | 166 / 174 ms | 12,2 / 25,5 ms | 82 | 12 511 ms |

**La concurrencia cambia throughput por latencia.**
- **En la GPU:** de 1 a 16 clientes, el throughput sube 3,7× y la latencia p50 sube 4,3×. Cada
  request comparte los pasos con los demás.
- **El primer token** se mantiene bajo (p95 de 25 ms con 16 clientes): el batching continuo mete
  el prefill de un request nuevo en el siguiente paso sin esperar a que terminen los otros.
- **En cpu-seq:** el throughput no cambia (81 tok/s), así que la latencia crece casi lineal con
  los clientes (16 × 790 ms ≈ 12,5 s). Los requests solo esperan su turno.
- **En cpu-mt:** hay ruido, por ejemplo 4 clientes da menos throughput que 1 (116 contra
  133 tok/s), con rangos de 75 a 144. Es la misma variación de la VM vista en §6.2.1 (#34).

### Métricas: atómicos contra mutex (`bench_metrics`, ns por token registrado)

| Lectores del `/metrics` | atomic | atomic relaxed | mutex |
|---|---:|---:|---:|
| ninguno | 8,9 | 8,6 | 10,3 |
| 1 cada 5 ms | 9,0 | 8,7 | 25,3 |
| 1 sin pausa | 9,0 | 9,1 | 65,4 |
| 2 sin pausa | 19,8 | 20,0 | 85,3 |

**Con atómicos, el costo no depende de los lectores salvo por contención de la línea de caché.**
- **Con un lector:** el atómico cuesta lo mismo con o sin él (9 ns). El mutex pasa de 10 a 65 ns,
  porque el lector lo toma y el escritor espera.
- **Con 2 lectores sin pausa:** el atómico sube a 20 ns. Los 2 vCPU se reparten 3 hilos, y la
  línea de caché del contador rebota entre núcleos.
- **`relaxed` no gana nada medible** sobre el orden por defecto en x86.

**Segunda sesión:** se repitió en la corrida del tokenizer (commit `1e1ee21`, guardada en
`data/s62_metrics_1e1ee21.csv`). Las conclusiones se mantienen, pero los números del mutex
cambian mucho entre sesiones:
- el atómico vuelve a dar ~9 ns en todos los casos, y con 2 lectores da 9,5 ns en vez de 19,8;
- el mutex con lectores sin pausa da 207 y 253 ns, en vez de 65 y 85.

La planificación de los 3 hilos en los 2 vCPU de la VM cambia entre sesiones, y el mutex, que
bloquea, es el que lo sufre. El atómico casi no se entera.

Incluso el peor caso medido (253 ns) es un 0,04 % de los 0,6 ms por token del servidor en GPU. La
diferencia importa en el diseño (el scheduler no se bloquea esperando a un lector), pero no en el
throughput.

## 6.2.5 — Tokenizer

- **Commit:** `1e1ee21` (PR #77).
- **Sesión:** 2026-12-16, 23:26 UTC, a 1 590 MHz.
- **Datos:** `data/s62_tokenizer.csv` (propio) y `data/s62_tokenizer_hf.csv` (Hugging Face
  tokenizers 0.23.3).
- **Corpus:** el completo, de 2,16 MB.
- **Corridas:** el entrenamiento se midió con 3 corridas después de 1 de calentamiento, como el S6
  de `bench_torch`. No hay CPU-mt del tokenizer: es una limitación.

| | cpu-seq | GPU | Hugging Face (CPU, 2 hilos) |
|---|---:|---:|---:|
| Entrenar 256 merges | 2 631 ms | 114 ms | 1 044 ms |
| Entrenar 512 merges | 5 087 ms | 176 ms | 1 053 ms |
| Entrenar 768 merges | 7 905 ms | **240 ms** | 1 718 ms |
| Encode del corpus | **84 ms** (26 MB/s) | 244 ms (8,9 MB/s) | 1 600 ms un texto; 1 446 ms por líneas (904–1 723) |

### Entrenamiento: la GPU gana 33×, y también le gana 7× a Hugging Face

Lo que explica los tres números es el algoritmo, no solo el hardware.

- **El propio (CPU y GPU)** hace, en cada merge, una pasada completa sobre el texto: cuenta todos
  los pares, elige el mejor y lo fusiona en todo el texto (ADR-0004, `bpe_train.h`). El costo es
  merges × texto.
  - En CPU son unos 10 ms por merge: crece lineal, de 2,6 s a 7,9 s.
  - En GPU, cada pasada es un histograma con atómicos más un scan, en paralelo sobre los 2,16 MB.
    Hay unos 50 ms fijos y unos 0,25 ms por merge (de 114 a 240 ms).
- **Hugging Face** cuenta una vez las palabras únicas después de pre-tokenizar y después fusiona
  sobre ese diccionario, actualizando las cuentas de los pares de forma incremental. Por eso
  entrenar 256 o 512 merges le cuesta casi lo mismo (~1,05 s): domina contar las palabras, no los
  merges.

Con el mismo algoritmo de pasadas completas, la GPU es 33× más rápida que la CPU. Pero un algoritmo
mejor en CPU (el de Hugging Face) ya es 4,6× más rápido que nuestra CPU. La GPU gana igual porque
cada pasada es un "map + histograma" sobre millones de bytes, justo lo que la GPU hace bien.

**Pregunta 7 de §6.7:** sí conviene hacer en la GPU el conteo de pares y el merge del
entrenamiento, porque son pasadas masivas e independientes por byte. Lo que conviene más en la CPU
es cambiar el algoritmo al de diccionario de palabras.

### Encode: la CPU gana

- **CPU (84 ms):** trabaja pre-token por pre-token y solo aplica los merges de cada trozo.
- **GPU (244 ms):** repite el algoritmo del entrenamiento, 768 pasadas sobre todo el texto (§6.2.1:
  piso de ~54 ms aunque el texto sea de 1 KB).
- **Hugging Face (1,4 a 1,6 s):** es el más lento de los tres. Hace más trabajo por token: guarda
  offsets y alineaciones y hace la conversión ByteLevel. Con un solo texto de 2 MB no reparte entre
  hilos. Por líneas con `encode_batch` usa los 2 vCPU, pero el rango (904–1 723 ms) muestra que se
  pelea con la VM.

**El encode no conviene en la GPU** tal como está. Para ganarle a la CPU necesitaría trabajar por
pre-token (un hilo o un warp por trozo aplicando sus merges), no por pasadas globales.

### Comparación con Hugging Face: dos aclaraciones

- **La pre-tokenización es distinta:** expresión regular de GPT-2 contra los límites de palabra de
  ADR-0004. El vocabulario aprendido no es el mismo.
- **Los hilos son distintos:** Hugging Face usa los 2 hilos; el propio en CPU, uno.

Es un punto de referencia, no una carrera con el mismo trabajo.
