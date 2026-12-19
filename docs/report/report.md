# Resumen

TinyLLM es un motor de inferencia y un servidor para un transformer decoder-only chico, escritos en
C++17 y CUDA sin bibliotecas de terceros en las partes implementadas: el tokenizer BPE (entrenamiento
y encode, en CPU y en GPU), el motor (tres backends: cpu-seq, cpu-mt y GPU), el sampling (temperatura,
top-k, top-p; en CPU y en GPU) y un servidor concurrente con batching continuo. Todo se compara contra
la referencia de PyTorch del curso con los mismos pesos, en FP32 y en la misma Tesla T4 de Colab.

## El scoreboard (§6.3)

Una sola sesión de la T4: la corrida completa del notebook 07 sobre el commit `521551f`
(2026-12-18). Antes de medir, `export.py` recalculó con PyTorch las salidas de referencia de los tres
modelos a partir de `model.pt`; el `weights.bin` que escribió fue idéntico byte a byte al que carga
nuestro motor, y todos los backends pasaron los golden contra esa referencia (sección 4). El cociente es tiempo de Torch-GPU / nuestro tiempo: mayor que 1
significa que gana nuestro motor (en S7, que son tokens/s, nuestro / Torch).

![Scoreboard: Torch-GPU / nuestro en cada caso de S1–S7. Mediana de 10 corridas después de 3 (S7: 5
después de 1; S6: 3 después de 1). S6 compara con Hugging Face tokenizers en la CPU, que es lo que
pide el enunciado. La barra gruesa es el rango min–max del cociente. Datos: `data/final/`.](fig/scoreboard.png)

| Escenario | Caso | Nuestro mejor | Torch-GPU | Torch compilado | Torch-GPU / nuestro |
|---|---|---:|---:|---:|---:|
| S1 | decode, entrenado, contexto 32 (ms/token) | 0,540 (GPU) | 4,82 | 2,02 | **8,9×** |
| S1 | decode, entrenado, contexto 256 (ms/token) | 0,703 (GPU) | 4,79 | 1,96 | **6,8×** |
| S2 | decode, 1024×12, contexto 2048, batch 1 (ms/token) | 7,48 (GPU) | 9,27 | 15,12 | **1,24×** |
| S2 | ídem, batch 16 (ms/token) | 35,98 (GPU) | 44,31 | 43,05 | **1,23×** |
| S3 | prefill 1024×12, 512 tokens (ms) | 224,1 (GPU) | 53,48 | 53,11 | 0,24× |
| S3 | prefill 1024×12, 2048 tokens (ms) | 1 093 (GPU) | 262,5 | 255,1 | 0,24× |
| S4 | atención, N 2048 causal (ms) | 21,52 (fusionada) | 4,81 | 4,86 | 0,22× |
| S4 | atención, N 2048 ventana 128 (ms) | 3,72 (fusionada) | 8,74 | 6,35 | **2,35×** |
| S5 | top-p, batch 1 (ms) | 0,052 (cpu-seq) | 0,368 | 0,244 | **7,1×** |
| S5 | top-p, batch 64 (ms) | 0,183 (GPU) | 0,355 | 0,393 | **1,9×** |
| S6 | entrenar 768 merges (ms) | 253,8 (GPU) | 1 087 (HF, CPU) | — | **4,3×** |
| S7 | servidor, 16 clientes (tokens/s) | 10 086 (GPU) | 2 337 | — | **4,3×** |

S7 ya incluye el sampling en la GPU de EXP-009: en la misma corrida, el servidor con el sampling en
la CPU da 5 652 tokens/s, así que mover el sampling vale 1,78×. **Los cocientes no son los de las
corridas anteriores, y la diferencia es casi toda de PyTorch:** nuestros tiempos de S1 son los mismos
que en la corrida `5f2335a` (0,540 y 0,703 ms), pero PyTorch eager bajó de 6,52 a 4,82 ms, Hugging
Face de 1 712 a 1 087 ms y el S7 de PyTorch de 3 012 a 2 337 tokens/s. Por eso solo se comparan
números de la misma sesión.

## Tabla principal

Misma sesión que el scoreboard.

| | cpu-seq | cpu-mt (2 hilos) | GPU `opt` | Torch-CPU (2 hilos) | Torch-GPU eager / compilado |
|---|---:|---:|---:|---:|---:|
| Prefill, entrenado, 256 tokens (ms)¹ | 1 572 | 867 | 7,9 | — | — |
| Prefill, 512×12, 512 tokens (ms)¹ | 26 144 | 16 243 | 56,8 | — | — |
| Prefill, 1024×12, 2 048 tokens (ms) | — | — | 1 093 | — | 263 / 255 |
| Decode, entrenado, contexto 256 (ms/token) | 10,10² | 4,95 | 0,703 | 5,33 | 4,79 / 1,96 |
| Decode, 1024×12, contexto 2 048 (ms/token) | — | — | 7,48 | — | 9,27 / 15,12 |
| Servidor, 16 clientes (tokens/s) | 78,5 | 117 | 10 086 (5 652³) | 857⁴ | 2 337 / — |

¹ §6.2.2: PyTorch no mide esos tamaños. ² cpu-seq varió de 7,2 a 13,5 ms entre corridas; en el
barrido de §6.2.3 dio 7,2 ms. ³ Con el sampling en la CPU. ⁴ PyTorch en CPU tuvo un rango muy ancho en
S7 (254–888 tokens/s); no se usa para conclusiones.

## Veredicto

- **Ganamos donde el costo es lanzar kernels o donde el algoritmo hace menos trabajo.** En el decode
  del modelo entrenado (S1, 7–9× en esta sesión y hasta 12× en la anterior) PyTorch pasa el 89 % de cada paso con la GPU vacía, despachando
  operaciones desde Python; nuestro motor lanza ~105 kernels desde C++ y la GPU trabaja el 78 % del
  paso. Con la ventana de 128 (S4), nuestra atención fusionada salta los bloques fuera de la ventana y
  hace 16× menos trabajo que `scaled_dot_product_attention` con máscara.
- **Perdemos donde manda el cómputo puro.** En el prefill (S3, 0,24×) y la atención causal (S4,
  0,13–0,22×) PyTorch usa cuBLAS y el kernel flash. Nuestra GEMM llega al 10 % del pico de la T4
  (limitada por la memoria compartida) y la atención fusionada tiene un 12,5 % de ocupación (limitada
  también por la memoria compartida). Los dos diagnósticos salen de ncu (sección 6).
- **El servidor (S7, 4,3×)** gana por el batching continuo y por S1: su cuello de botella, el
  sampling en CPU, apareció en la línea de tiempo de nsys y se arregló con EXP-009 (1,78× en la misma
  corrida).

## Entorno de las mediciones

Todas las tablas y figuras del cuerpo salen de una sola sesión de Colab: la corrida completa del
notebook 07 (`notebooks/07_reproducir_todo.ipynb`) sobre el commit `521551f`, el 18 de diciembre. En
esa sesión se compiló todo, pasaron los 428 tests en la T4 y `compute-sanitizer` sin errores, se
recalculó la referencia de PyTorch y se midió el scoreboard, §6.2 y el perfil, en ese orden. Los
datos están en `docs/report/data/final/`; cada fila de los CSV repite la GPU, la versión de CUDA, la
CPU y el commit.

| Componente | Valor |
|---|---|
| GPU | Tesla T4, 15 360 MiB, compute capability 7.5 |
| Driver NVIDIA | 580.82.07 (`nvidia-smi`); el driver soporta CUDA 13.0 |
| CUDA | 13.0 (nvcc 13.0.88), build Release |
| Compilador | g++ 13.3.0, CMake 3.31 |
| CPU | Intel Xeon @ 2,00 GHz, 2 vCPU = 1 núcleo físico con 2 hilos (`lscpu`) |
| PyTorch | 2.14.1+cu130, Python 3.13 |
| Hugging Face tokenizers | 0.23.3 |

La columna `driver` de los CSV dice 13.0: es la versión de CUDA que soporta el driver
(`cudaDriverGetVersion`), no el número del driver NVIDIA, que es 580.82.07.

Hay dos excepciones, que citan su propia sesión: el entrenamiento (EXP-001 a 003) y la tabla de los
pasos de optimización (EXP-005 a 009), donde cada experimento se midió contra su línea base en la
misma sesión (anexo A). Los anexos C conservan también las corridas anteriores, como registro. Cada
sesión es otra VM con otro reloj de GPU (de 585 a 1 590 MHz; `data/final/gpu.txt` registra el reloj
antes y después de cada bloque), así que solo se comparan números de la misma sesión (sección 8).

**Dispersión:** cada número es la mediana de las corridas indicadas en su tabla. En las figuras, la
banda sombreada de cada curva va del mínimo al máximo de esas corridas, y en el scoreboard la barra
gruesa es el rango del cociente: el cociente mínimo combina nuestro peor tiempo con el mejor de
PyTorch, y el máximo, al revés. Las tablas de la corrida final en el anexo C (scoreboard y §6.2) dan el
mínimo y el máximo de cada mediana entre corchetes.

**Repetición entre sesiones.** Esa dispersión es la de dentro de una sesión. Para ver cuánto cambia
de una sesión a otra, el scoreboard se midió dos veces con el mismo código `opt`: en la corrida
`5f2335a` (17 de diciembre, anexo C) y en la final. S7 queda fuera porque entre las dos cambió el
código (EXP-009).

| Caso | Nuestro: `5f2335a` → final | Cambio | Torch-GPU: `5f2335a` → final | Cambio | Cociente: `5f2335a` → final |
|---|---:|---:|---:|---:|---:|
| S1, contexto 32 | 0,540 → 0,540 | 0 % | 6,52 → 4,82 | −26 % | 12,08× → 8,93× |
| S1, contexto 256 | 0,703 → 0,703 | 0 % | 6,22 → 4,79 | −23 % | 8,85× → 6,81× |
| S2, batch 1 | 7,67 → 7,48 | −3 % | 9,47 → 9,27 | −2 % | 1,23× → 1,24× |
| S2, batch 16 | 38,05 → 35,98 | −5 % | 47,30 → 44,31 | −6 % | 1,24× → 1,23× |
| S3, 512 tokens | 231,3 → 224,1 | −3 % | 64,34 → 53,48 | −17 % | 0,28× → 0,24× |
| S3, 2 048 tokens | 1 126,1 → 1 093,2 | −3 % | 314,2 → 262,5 | −16 % | 0,28× → 0,24× |
| S4, N 2 048 causal | 21,60 → 21,52 | 0 % | 3,27 → 4,81 | +47 % | 0,15× → 0,22× |
| S4, N 2 048 ventana 128 | 3,72 → 3,72 | 0 % | 7,15 → 8,74 | +22 % | 1,92× → 2,35× |
| S5, batch 1 | 0,063 → 0,052 | −17 % | 0,368 → 0,368 | 0 % | 5,88× → 7,07× |
| S5, batch 64 | 0,183 → 0,183 | 0 % | 0,383 → 0,355 | −7 % | 2,10× → 1,94× |
| S6, entrenar BPE | 258,3 → 253,8 | −2 % | 1 711,6 → 1 086,7 | −37 % | 6,63× → 4,28× |

Nuestros tiempos se repiten dentro del 6 %; la excepción es S5 con batch 1 (de 63 a 52 µs, en la
CPU). Los de PyTorch cambian hasta un 47 %, así que los cocientes valen como un rango:

- S1: entre 8,9× y 12,1× con contexto 32, y entre 6,8× y 8,9× con 256;
- S3: entre 0,24× y 0,28×;
- S4 causal con N = 2 048: entre 0,15× y 0,22×;
- S6: entre 4,3× y 6,6×.

En ningún caso cambia de lado quién gana. La corrida final tampoco se eligió por sus resultados: se
fijó como la del informe antes de correrla, y bajó los cocientes de S1 y de S6.

# Diseño

## Arquitectura

```text
  hilos cliente:  texto ─► Tokenizer::encode ─► Server::submit ─► future<Completion>
                                                     │
                       RequestQueue (mutex + variable de condición)
                                                     │
  hilo scheduler (único dueño del motor y de la GPU) ◄┘
   ┌───────────────────────────────────────────────────────────────────────┐
   │ admite requests hasta llenar los slots libres:                        │
   │   Engine::prefill(slot, prompt) → primer token                        │
   │ un paso para todo el batch: Engine::decode(slots, tokens)             │
   │ BatchSampler::sample(filas, parámetros, u) → un token por fila        │
   │ saca los terminados → promise.set_value(Completion)                   │
   └───────────────────────────────────────────────────────────────────────┘
  Engine (Strategy): CpuSeqEngine · CpuMtEngine (pool) · GpuEngine (CUDA)
  BatchSampler (Strategy): CpuBatchSampler · GpuBatchSampler (EXP-009)
```

- **Motor (ADR-0008).** Una interfaz `Engine` con `forward` (sin caché, la que comparan los golden),
  `prefill(slot, tokens)` y `decode(slots, tokens)`, y tres implementaciones (patrón Strategy). El
  despacho virtual se paga una vez por paso, no por elemento.
- **GPU.** `GpuEngine` encapsula el estado de CUDA detrás de un pimpl, así que `gpu_engine.h` se
  incluye desde C++ sin CUDA. Toda la memoria del dispositivo pasa por `DeviceBuffer<T>` (RAII). La
  capa `gpu/runtime.h` (ADR-0007) da la misma interfaz con nvcc y con el emulador `cuda_compat.h` del
  curso, así que el proyecto compila y corre los tests sin GPU. Las optimizaciones se eligen en tiempo
  de ejecución con `GpuOptions` (`--gpu-opts opt`), y cada una tiene su golden.
- **CPU-mt (ADR-0010).** Un pool de hilos propio: hilos fijos, una cola con mutex y variable de
  condición, y `parallelFor` que reparte bloques contiguos (columnas de los lineales, cabezas de la
  atención). Solo lo usa el hilo dueño del motor.

## Layouts de datos

- **Pesos:** `weights.bin` se lee en un solo bloque contiguo y cada tensor es una vista con
  desplazamiento; en GPU es una sola copia. Se conserva el layout del archivo, `W[out][in]` en
  row-major: en el decode la fila `j` de `W` es contigua y un warp por fila la lee coalescente; en el
  prefill es un `X·Wᵀ` con los dos operandos contiguos en la dimensión de reducción.
- **KV cache:** preasignado, `K, V : [capa][slot][cabeza][posición][64]`, el mismo orden que la
  referencia. Ocupa 2 · capas · d_model · 4 B por token y por slot: 3 MiB por slot con el modelo
  entrenado y 192 MiB con `scale_1024x12` (64 slots = 12 GiB, casi toda la T4). La historia de la
  convolución causal es `[capa][slot][3][d_model]`.
- **Batch:** `decode(slots, tokens)` arma una matriz de B filas (una por secuencia activa). Los
  lineales la tratan como una sola GEMM o GEMV de B filas; la atención y el KV cache se recorren por
  secuencia, cada una con su propio caché y su posición.

## Modelo de hilos del servidor

- **Patrón Active Object.** Los clientes solo tocan la cola, su `future` y los contadores atómicos de
  las métricas; un único hilo scheduler toca el motor (que no es thread-safe) y la GPU. Así no hay
  locks en el camino caliente del motor.
- **Batching continuo.** En cada ronda el scheduler admite requests hasta llenar los slots libres (con
  su prefill y su primer token), hace un paso de decode para todo el batch y saca los terminados con
  `stable_partition`, sin esperar a que termine el batch.
- **Sampling determinista.** Cada token del request `r` se sortea con `u = uniforme(semilla, r, paso)`,
  un generador por contador (ADR-0009): el texto es el mismo que daría `generate()` para ese request,
  sin importar con quién compartió el batch, y la CPU y la GPU sacan los mismos números.
- **Métricas con atómicos** (EXP-004): ~9 ns por token sin lectores y 18–21 ns con lectores sin
  pausa, contra 10–103 ns con mutex según cuántos lectores haya; el scheduler nunca se bloquea
  esperando a un lector.

# Los datos y el modelo

- **Corpus (ADR-0005):** *Don Quijote* de Project Gutenberg (#2000), limpiado con
  `python/clean_corpus.py`: sin el encabezado de Gutenberg, en NFC, con los cortes de línea duros
  unidos. Quedan 2,16 MB (`data/corpus.txt`, versionado con el hash del original). El 10 % final de los
  tokens es validación.
- **Tokenizer (ADR-0004):** BPE a nivel de byte, 768 merges sobre el corpus completo (vocabulario
  1 024). Pre-tokenización por límites calculados sobre el flujo de bytes (una función por posición:
  un *map*), para que el mismo algoritmo corra en CPU y en GPU. La GPU aprende exactamente los mismos
  merges que la CPU (test `GpuBpe`).
- **Entrenamiento** (`train.py` de la referencia, 5,08 M parámetros: d_model 256, 6 capas, 4 cabezas,
  contexto 256):
  - **EXP-001:** con los 3 000 pasos por defecto, la validación toca su mínimo en el paso 750 (3,385) y
    termina en 6,206 (perplejidad 496) mientras el entrenamiento baja a 0,31. Con 675 k tokens para
    5 M parámetros, el modelo memoriza.
  - **EXP-002:** barrido de pasos; el mejor es 1 000 (validación 3,337, perplejidad 28,1), mejor que el
    mínimo de EXP-001 porque el coseno del learning rate decae hasta el final del presupuesto.
  - **EXP-003:** weight decay 0,3 contra 0,1 con 3 semillas: −0,46 % de perplejidad, real con una
    prueba apareada pero irrelevante; queda 0,1.

![Pérdida de validación según el presupuesto de pasos (EXP-002, una corrida por presupuesto, semilla
1337).](fig/exp002_val_por_presupuesto.png)

**Muestras** (prompt de 32 tokens de la validación: *"…que pidiese lo que quisiese: que de las paj"*):

- Modelo de 3 000 pasos, greedy: *"…le desinteresó con los rigurosos. Oyendo"*, *"aquelmoo"*: frases del
  libro pegadas fuera de contexto y palabras rotas.
- Modelo final, greedy: *"…— Señor, yo soy yo, que no me ha de dar a la señora Dulcinea del Toboso,
  que no me ha de dar a la señora Dulcinea del Toboso…"*: castellano con la estructura del libro, pero
  en un bucle de repetición, lo esperable con greedy en un modelo chico.
- Modelo final, temperatura 0,8 y top-p 0,9: *"…Los cuales, cuando se les ofreció a don Fernando, por
  no embaraterna de su voluntad…"*: sin bucles, con palabras inventadas plausibles.

Los golden tests usan greedy porque es determinista; la demo del servidor usa sampling.

# Correctitud

El motor se compara con `reference/model.py` a través de `reference.json`: los logits de la última
posición de un conjunto de prompts y sus 50 primeros tokens greedy. La tolerancia (ADR-0006) es
|x − r| ≤ 10⁻³ + 10⁻³·|r| para cada logit, y los tokens greedy deben coincidir todos (como el motor
genera con su KV cache, esto valida también el decode).

| Backend | Modelos (prompts) | Error absoluto máximo | Fuera de tolerancia | Greedy |
|---|---|---:|---:|---|
| cpu-seq y cpu-mt | entrenado (5), ventana 100 (8) | 9,5·10⁻⁶ | 0 | todos iguales |
| GPU naive | entrenado, ventana 100, `scale_1024x12` (5) | 1,1·10⁻⁵ | 0 | todos iguales |
| GPU con tiles | los mismos | idéntico bit a bit al naive | 0 | todos iguales |
| GPU `opt` (tiles + GEMV + warp + fusionada) | los mismos | 9,5·10⁻⁶ | 0 | todos iguales |

En la corrida final pasaron todos, contra la referencia recalculada en esa misma sesión: cpu-seq,
cpu-mt y GPU `opt` dieron un error máximo de 9,5·10⁻⁶; las filas de GPU naive y con tiles son de las
sesiones de sus issues (anexo C). El error queda unas 100 veces por debajo de la tolerancia y no crece con la longitud del
prompt ni con el tamaño del modelo: es el error de hacer las mismas cuentas en FP32 en otro orden. El
modelo `test_256x2_w100` existe para probar la ventana deslizante con w = 100, que no es múltiplo de
ningún tile, y prompts de 99, 100, 101 y 333 tokens. Las tablas completas están en el anexo C.

**Tests.** `scripts/run_all_tests.sh` compila y corre 427 tests en un build sin GPU (los kernels
corren en el emulador del curso), otra vez con ThreadSanitizer, y los de Python. En la T4 se corren
además con nvcc y `compute-sanitizer` (memcheck) sobre los tests de kernels, con 0 errores en todas
las corridas. Cada kernel de GPU tiene su versión de CPU y un test que los compara; los tests del
sampling en GPU aceptan un token distinto solo si se explica por un borde de la CDF (u a menos de
10⁻⁵). El CI de GitHub corre el build de CPU, el de TSan y `clang-format` en cada PR.

# Las partes del proyecto

## Tokenizer

**Ideas del curso:** el entrenamiento BPE en GPU es una cadena de patrones paralelos: un *map* (los
límites de pre-token por posición), un histograma con atómicos (contar los 2²⁰ pares posibles), una
reducción con `atomicMin` sobre `(~cuenta << 32) | clave` (el mejor par, con desempate determinista)
y una compactación con flags + scan exclusivo + scatter (fusionar el par y cerrar los huecos).

| 768 merges sobre el corpus completo | cpu-seq | GPU | Hugging Face (CPU, 2 hilos) |
|---|---:|---:|---:|
| Entrenar (ms) | 8 387 | **245** | 1 095 |
| Encode (ms) | **87** | 243 | 915–1 714 |

- **Entrenar en GPU: 34× sobre la CPU y 4,5× sobre Hugging Face.** Nuestro algoritmo hace una pasada
  completa sobre el texto por merge (merges × texto); en GPU cada pasada es un histograma masivo. Hugging
  Face usa un algoritmo mejor (cuenta palabras únicas y actualiza los pares de forma incremental), que
  en CPU ya es 7,7× más rápido que el nuestro; la GPU gana igual. (S6 del scoreboard mide lo mismo con
  `bench_engine`: 254 ms en GPU contra 1 087 de Hugging Face.)
- **El encode no conviene en la GPU tal como está:** repite 768 pasadas globales (un piso de ~60 ms
  aunque el texto sea de 1 KB). La CPU trabaja pre-token por pre-token. Hugging Face tarda 1 714 ms
  con el texto entero y 915 ms línea por línea.
- **Limitación:** no hay CPU-mt del tokenizer.

## Motor

**Ideas del curso:** coalescencia, tiles en memoria compartida, reducciones con shuffles de warp,
softmax online (flash), ocupación, y un pool de hilos para la CPU. Cada paso de optimización fue un
experimento con su expectativa escrita antes de medir:

| Paso | Experimento | Efecto medido (misma sesión que su línea base) |
|---|---|---|
| Línea base `gpu-naive` | EXP-005 | PyTorch 57× delante en S3; la GEMM naive no es coalescente (45 GFLOP/s) |
| GEMM con tiles en memoria compartida | EXP-006 | S3 2 048: 15,2 → 2,2 s (7,0×); S2 batch 16 2,7×; S7 2,3× |
| GEMV con un warp por salida + reducciones por warp | EXP-007 | S1 3,6× (2,12 → 0,59 ms); S2 batch 16 3,9×; S7 3,2× sobre el naive |
| Atención fusionada con softmax online, solo en el prefill | EXP-008 | S3 2 048: 2,19 → 1,14 s; S4 5,5× (causal) y 3,5× (ventana) |

La atención fusionada empeoraba el decode 2,2× (cada secuencia aporta una fila y el tile de 16 filas
quedaba casi vacío), así que el atajo `opt` la usa solo con 2 filas o más (v2 de EXP-008). Contra
PyTorch: gana el decode, pierde el prefill (sección 6, pregunta 5).

## Sampling

La cadena es temperatura → top-k → top-p → sorteo por CDF inversa, con la semántica de top-p de
`bench_torch.py` (se incluye el token que cruza P) y orden determinista (logit mayor primero, ante
empate el menor ID). En GPU, un bloque por fila: bitonic sort en memoria compartida, softmax con una
reducción, scan para la acumulada de top-p y otro scan con una reducción de mínimo para el sorteo. La
GPU gana desde 4 filas si se cuentan las copias; con 1 fila gana la CPU (0,055 contra 0,061 ms). En el servidor (EXP-009), el sampling es una
estrategia (`BatchSampler`): los grupos de 4 filas o más con los mismos parámetros van a la GPU.

## Servidor

**Ideas del curso:** productor-consumidor con mutex y variable de condición, Active Object,
`std::promise`/`std::future`, atómicos para las métricas y batching continuo.

| | Throughput | Latencia p50 con 16 clientes |
|---|---:|---:|
| GPU, sampling en CPU | 5 652 tokens/s | 169 ms |
| GPU, sampling en GPU (EXP-009) | **10 086 tokens/s** | **100 ms** |
| cpu-mt (2 hilos) | 117 tokens/s | 8 103 ms |

![Batching: tokens/s del servidor según el máximo de slots, 64 clientes, prompt 64 y 64 tokens nuevos.
Mediana de 5 corridas después de 1. Con 64 slots, el sampling en GPU da 15 750 tokens/s contra 7 528 en
CPU (2,1×).](fig/batching.png)

![Latencia por request (p50 y p95) según los clientes concurrentes, servidor de 16 slots y 4 requests
por cliente, con el sampling en CPU y en GPU (5 corridas).](fig/latencia.png)

# Análisis (§6.7)

## Roofline (pregunta 1)

![Roofline de la T4 (8,1 TFLOP/s FP32, 320 GB/s): los kernels principales con d_model 1024, en el
prefill (2 048 filas) y en el decode (1 fila). Intensidad con los bytes mínimos de DRAM; tiempo, la
mejor versión de GPU de `bench_kernels` (solo el kernel). Datos: `data/final/roofline.csv`.](fig/roofline.png)

| Kernel | Fase | FLOP/byte | GFLOP/s | Techo | % del techo |
|---|---|---:|---:|---|---:|
| Lineales (QKV, fc1, fc2, logits) | decode | 0,50 | 107–117 | memoria | **67–73** |
| Lineales | prefill | 205–293 | 822–889 | cómputo | **10–11** |
| Atención fusionada | prefill | 256 | 418 | cómputo | **5** |
| Layer norm | prefill | 1,0 | 116 | memoria | 36 |
| Layer norm | decode | 0,5 | 0,33 | memoria | ~0 |

- **El decode es de memoria y está cerca de su techo:** el GEMV lee cada peso una vez (213–234 GB/s).
  Para bajar más hay que leer menos bytes (FP16) o leerlos una vez para varias filas (batching).
- **El prefill es de cómputo y está lejos del suyo.** ncu dice por qué: la GEMM con tiles tiene la DRAM
  al 12 % pero la L1/memoria compartida al 85 %, con 100 % de ocupación. Cada hilo calcula un solo
  elemento de la salida y lee dos valores de memoria compartida por FMA. Le falta un bloque de salidas
  por hilo en registros (4×4 u 8×8), que es lo que hace cuBLAS.
- **La atención fusionada tiene 12,5 % de ocupación:** cada bloque de 64 hilos reserva 22,8 KB de
  memoria compartida, entran 2 bloques por SM (4 warps de 32) y no hay con qué tapar la latencia (SM al
  30 %, DRAM al 1 %). Confirma la hipótesis que EXP-008 había dejado abierta.
- **Layer norm con 1 fila no está en ningún techo:** es lanzamiento puro (~25 µs).

## Prefill contra decode (pregunta 2)

El prefill multiplica B = n filas por los mismos pesos: la intensidad de un lineal es
≈ 2·n·in·out / 4·(in·out + n·in + n·out) ≈ n/2 FLOP/byte para n chico, y crece con n hasta el régimen de
cómputo (250–300 FLOP/byte con 2 048 filas). El decode es n = 1: 0,5 FLOP/byte, un orden de magnitud
bajo el codo de la T4 (25 FLOP/byte). Por eso el prefill usa la GPU mejor: frente a la VM, la GPU tiene
50× más ancho de banda pero más de 1 000× más FLOP/s.

![Prefill (§6.2.2): tiempo al primer token según el largo del prompt; CPU solo hasta 512
tokens.](fig/prefill.png)

![Decode (§6.2.3): ms por token del modelo 1024×12 según el contexto, con y sin KV cache y con ventana
de 512 y 128.](fig/decode.png)

**El batching** devuelve al decode lo que el prefill tiene gratis: con B secuencias, los pesos se leen
una vez para las B filas, la intensidad de los lineales sube a ~B/2 y el costo por token cae casi como
1/B (S2: un paso con batch 16 cuesta 36 ms contra 7,5 ms con batch 1, 4,8× más tiempo por 16× más
tokens). **A la atención no le pasa lo mismo:** cada secuencia tiene su propio KV cache, así que con B
secuencias se leen B cachés distintos; los bytes por token no se reparten y la intensidad de la
atención en el decode se queda en ~0,5 FLOP/byte con cualquier B. Por eso en S2 con batch 16 y contexto
2 048 la atención pesa cada vez más: lee 16 × 12 capas × 2 × 2 048 × 1 024 × 4 B ≈ 3,2 GB de caché por
paso (al menos 10 ms de los 36 a 320 GB/s), mientras que los 618 MB de pesos se leen una sola vez.

## Atención fusionada (pregunta 3)

- **Bytes:** la naive escribe la matriz de scores en memoria global: con N = 2 048 y 16 cabezas son
  268 MB reservados y ~0,94 GB de tráfico por capa (escribir, cinco accesos del softmax, leer). La
  fusionada no la escribe: mantiene en registros el máximo y la suma del softmax online, y solo lee Q,
  K y V por tiles.
- **Tiempo:** S4 con N = 2 048: 110,9 → 21,5 ms (5,2×); en EXP-008, S3 2 048 bajó de 2,19 a 1,14 s.
- **Desde qué largo importa:** en §6.2.1 la fusionada gana a la CPU desde 16 filas y a la naive desde
  64 (con 16 empatan; con 4 la naive es más rápida). En el decode (1 fila por secuencia) pierde, así
  que solo se usa en el prefill (con 2 filas o más, EXP-008 v2).

## Ventana deslizante y convolución (pregunta 4)

![S4: tiempo de una capa de atención (16 cabezas de 64) según N, causal completa y con ventana de 128.
Mediana de 10.](fig/atencion.png)

- **Sin ventana, la atención crece como N²:** 1,84 → 5,91 → 21,5 ms al duplicar N (3,2× y 3,6×; la
  parte cuadrática todavía no domina del todo en 512). **Con ventana de 128, crece como N:** 0,88 →
  1,80 → 3,72 ms (2,0× y 2,1×). En el decode, con ventana W el costo deja de crecer desde c = W (4,1 ms
  con 128 y 4,7 ms con 512, contra 7,4 ms sin ventana con contexto 2 048).
- **Costo del halo de los tiles** (cuenta, no medición): un tile de BR = 16 filas consecutivas necesita
  las claves de [i − 127, i + 15], 143 posiciones, que en tiles de BC = 32 alineados son 5 o 6 tiles
  (160 o 192 claves cargadas para 128 útiles por fila). Se cargan entre 1,25 y 1,5 veces las claves
  necesarias, y las posiciones fuera de la ventana se enmascaran dentro del tile.
- **Convolución:** en el prefill de S3, `convKernel` es el 0,16 % del tiempo de kernels; en el decode
  del modelo entrenado, convolución e historia suman el 6,6 % (dos lanzamientos de ~105 por paso). No
  vale la pena fusionarla en el prefill. En el decode, fusionarla con el layer norm de entrada ahorraría
  dos lanzamientos por capa y una lectura y escritura de la fila: ~2 % del paso. No lo hicimos.

## Contra PyTorch (pregunta 5)

![Línea de tiempo de nsys, ventanas de 8 ms: nuestro motor con 1 request y con un batch de 16 (antes
de EXP-009), y S1 de PyTorch en eager y compilado. Bajo el perfilador todo va más lento (cada
lanzamiento tarda 6,7 µs): los huecos son una cota superior. Datos:
`data/final/timelines/*.csv`.](fig/lineas_de_tiempo.png)

- **Donde gana PyTorch (S3, S4 causal) tiene lo que nos falta:** cuBLAS para la GEMM (2,8 TFLOP/s en el
  prefill contra nuestros 0,66) y el kernel flash de `scaled_dot_product_attention` (1,8 TFLOP/s contra
  0,40). Son kernels con bloques de salida en registros, doble buffer y alta ocupación.
- **Donde ganamos (S1, S2, S5, S7) es lanzamiento y planificación.** En S1 los dos lados hacen un
  trabajo de GPU parecido (0,78 ms por paso nosotros, 0,79–1,16 ms PyTorch), pero PyTorch eager tiene la
  GPU vacía el 89 % del paso: cada uno de sus 188 kernels por paso sale del dispatch de Python. En S5,
  PyTorch hace `sort` + `cumsum` + máscara en varios kernels; nosotros, un bloque por fila. En S7 suma
  el batching continuo. En S4 con ventana ganamos por algoritmo: con una máscara arbitraria PyTorch no
  puede usar el kernel flash y calcula los N² puntajes.
- **Qué cambió `torch.compile`:** fundió operaciones con Triton (de 188 a 109 kernels por paso y de 1,16
  a 0,79 ms de GPU) y bajó S1 de 4,8 a 2,0 ms. Pero `mode="reduce-overhead"` no grabó CUDA graphs
  (*"skipping cudagraphs due to mutated inputs"*: el KV cache se escribe en su lugar), así que cada
  kernel se sigue lanzando desde Python y la GPU está vacía el 82 % del paso. En el prefill no cambió
  nada (255 contra 263 ms) y en S2 con batch 1 fue peor (15,1 contra 9,3 ms).

## CPU contra GPU de punta a punta (pregunta 6)

- **Con un prompt corto la GPU ya gana, con las copias y los lanzamientos incluidos:** prefill de 32
  tokens del modelo entrenado, 2,4 ms en GPU contra 185 ms en cpu-seq (cpu-mt, 198 ms); un paso de
  decode, 0,92 ms contra 4,3 ms en cpu-mt. Los lineales ganan desde 1 fila incluso con PCIe (§6.2.1):
  con 1 fila el GEMV va a 213 GB/s y la VM a 6 GB/s.
- **La ventaja crece con el tamaño:** 109× en el prefill del entrenado (256 tokens), 286× en
  `scale_512x12` con 512 tokens, 127× en el servidor con 64 slots (15 750 contra 124 tokens/s). Con
  2 048 tokens del modelo 1024×12 la GPU tarda 1,1 s; la CPU no se midió (minutos por corrida).

![Kernel por kernel (§6.2.1): tiempo según las filas con d_model 1024, en cpu-seq, cpu-mt (2 hilos) y
GPU, midiendo solo el kernel o con las copias PCIe de las activaciones. Mediana de 10 corridas (3 en
CPU si pasan de 1 s). Datos: `data/final/kernels.csv`; los cruces, en el anexo C.](fig/cruces_kernels.png)

- **Lo que no gana en la GPU:** los kernels elemento a elemento si hay que copiar los datos (el motor
  no los copia), el encode BPE y el sampling de 1 fila.
- **CPU-mt** (#34): la VM tiene 2 vCPU que son 2 hyperthreads de un núcleo. Aun así el prefill acelera
  1,6–1,7× con 2 hilos, porque el producto escalar de la CPU suma en un solo acumulador y deja el núcleo
  esperando latencia; el decode, 1,4×; con 4 y 8 hilos el decode pierde casi todo lo ganado (1,11× y
  1,04×).

![Aceleración de CPU-mt sobre cpu-seq según los hilos (lscpu: 1 núcleo, 2 hilos por núcleo). Mediana
de 10 corridas (3 si pasan de 1 s); la banda cruza los extremos de cpu-seq y de cpu-mt. Datos:
`data/final/sweeps.csv`.](fig/hilos.png)

## Tokenizer y servidor (pregunta 7)

**Tokenizer:** vale la pena en GPU el entrenamiento (conteo de pares y merge: pasadas masivas
independientes por byte, 34×). No el encode tal como está: para ganarle a la CPU necesitaría trabajar
por pre-token (un warp por trozo) y no por pasadas globales.

**Dónde pasa una request su tiempo entre `submit` y `future.get()`** (rangos NVTX, bajo nsys):

- **1 request** (73 ms para 64 tokens): `tokenize` 0,04 ms en el hilo del cliente; la cola, casi nada
  (no hay otros requests); `prefill` 4,3 ms; 63 pasos de `decode` de ~0,99 ms (62 ms en total) y 64
  `sample` de 0,08 ms (5,8 ms). Las copias son el 0,4 %: 0,29 MB en toda la request.
- **Un batch de 16** (perfilado con el sampling en CPU, como antes de EXP-009): el scheduler hace todo
  en serie: `decode` 42 %, `sample` 39 % y `prefill` 18 % de la ventana. La request espera en la cola a
  que se admitan las anteriores (primer token p95: 27 ms) y después comparte cada paso. El 39 % del
  sampling, con la GPU parada, es lo que arregló EXP-009.

# Experimentos (§6.4)

| ID | Pregunta | Lo que encontré | Lo que cambió |
|---|---|---|---|
| EXP-001 | ¿Cómo entrena la configuración del enunciado con 3 000 pasos? | Sobreajuste desde el paso 750 | Barrer el presupuesto |
| EXP-002 | ¿Qué presupuesto de pasos minimiza la validación? | 1 000 pasos, perplejidad 28,1 | Es el modelo final |
| EXP-003 | ¿El weight decay ayuda a 1 000 pasos? | −0,46 %, irrelevante | Se queda 0,1 |
| EXP-004 | ¿Cuánto cuestan las métricas con atómicos o mutex? | 7 contra 16 ns por token | Atómicos |
| EXP-005 | Línea base: gpu-naive y CPU contra PyTorch | 57× detrás en S3; GEMM no coalescente | GEMM con tiles |
| EXP-006 | ¿Cuánto baja el prefill con tiles? | S3 7,0× | `gemm_tiles` en `opt` |
| EXP-007 | ¿Y el decode con GEMV por warp? | S1 3,6× | GEMV y reducciones por warp en `opt` |
| EXP-008 | ¿Qué ahorra fusionar la atención? | Prefill 2×, decode 2,2× peor (v1) | Fusionada solo en el prefill (v2) |
| EXP-009 | ¿Cuánto sube el servidor con el sampling en GPU? | S7 1,67×, batching 64 2,64× | Sampling en GPU por defecto con gpu |

Las preguntas encadenan: el perfil de la línea base (EXP-005) dio el orden de EXP-006 a 008 (la GEMM
era el 93 % del prefill), y el perfil del código `opt` dio EXP-009. Cada experimento tiene su tag de
git por intento (`exp-NNN-vK`) y sus CSV; el log completo está en el anexo A.

# Lo que salió mal y lo que salió bien (§6.5)

El registro completo, con el síntoma, la causa, el arreglo y cómo se evitó que se repita, está en el
anexo B. Los problemas que más enseñaron:

- **El modelo entrenado en Drive cambió sin que el código cambiara.** Los golden de GPU dieron errores
  distintos a los registrados; la causa era que el export de 3 000 pasos había pisado al de 1 000. Desde
  entonces cada notebook compara los hashes de los modelos con `configs/models.json` antes de correr.
- **"Más rápido" medido en sesiones distintas.** El reloj de la T4 va de 585 a 1 590 MHz y la VM
  cambia entre sesiones (S1 de PyTorch eager: 4,53 ms en la línea base, 6,52 ms en la corrida `5f2335a` y 4,82 ms en la final). Desde EXP-006
  solo se comparan números de la misma sesión y se registra el reloj antes y después.
- **Un mutante sobrevivía en el sampling.** El test de top-p no detectaba un máximo mal calculado,
  porque el NaN y el respaldo de la CDF elegían el token correcto; se agregó el test sin top-p. Desde
  ahí, los tests nuevos se validan rompiendo el código a propósito.
- **Una corrida de 25 minutos perdida.** Drive estaba lleno: Colab creó la carpeta pero no subió los
  archivos, y la máquina se reinició antes de recuperarlos. Los notebooks ahora escriben en la sesión,
  comprueban el espacio libre al montar Drive y descargan un zip al final.
- **El perfil mezclaba pasos de batch 1 y de batch 16** (los del request de calentamiento) y
  `sweeps_table` juntaba los dos samplers en una columna: dos errores de las herramientas de análisis,
  encontrados porque los números no cuadraban con el conteo esperado.
- **Hipótesis equivocadas, registradas como tales:** la GEMM con tiles da lo mismo bit a bit que la
  naive (yo esperaba que no); el hyperthreading no explicaba que CPU-mt a veces no acelerara (el prefill
  casi duplica con 2 hyperthreads).

**Lo que funcionó:** los golden contra PyTorch en cada backend y cada optimización; escribir la
expectativa antes de medir; un PR por tema con CI (build, TSan, formato); los ADR para las decisiones;
y el emulador de CUDA, que permitió desarrollar y testear todo sin GPU y usar la T4 solo para validar y
medir.

# Limitaciones y lo que haría después

- **GEMM con bloques de salida en registros** (4×4 u 8×8 por hilo, doble buffer): es lo que separa el
  prefill de cuBLAS (0,24×).
- **Atención fusionada con más hilos por bloque** para la misma memoria compartida (o tiles más
  chicos): hoy tiene 12,5 % de ocupación.
- **Sampling sobre los logits que ya están en la GPU**, sin la ida y vuelta por PCIe, y un CUDA graph
  para el paso de decode, que quitaría los ~105 lanzamientos por paso.
- **CPU:** el producto escalar con varios acumuladores (o vectorizado) subiría bastante cpu-seq; no hay
  CPU-mt del tokenizer.
- **Prefill por partes (*chunked prefill*) y KV cache paginado**, para que un prompt largo no frene el
  decode de los demás y para no reservar el contexto completo por slot.
- **Sin precisión reducida ni tensor cores**, por la regla de §6.3: FP16 duplicaría el ancho de banda
  efectivo del decode.
- **Mediciones:** PyTorch compilado no usó CUDA graphs por cómo está escrito el script de referencia,
  y PyTorch varió mucho entre sesiones (S1 de 4,5 a 6,5 ms), así que los cocientes del scoreboard valen
  para la sesión en que se midieron. Quedan sin explicar la diferencia del
  decode del modelo entrenado con contexto 256 contra 128 (§6.2.3) y la subida de 13 % con 1 cliente en
  EXP-009.
