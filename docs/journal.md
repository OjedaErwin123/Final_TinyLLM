# Diario de problemas y decisiones (§6.5 del enunciado)

Una entrada por problema, en orden cronológico. Formato: **síntoma → cómo se acotó → causa →
arreglo → cómo se comprobó**, y qué afectó. Las decisiones de diseño van en `docs/adr/`; aquí se
enlazan.

---

## 2026-12-12 — El hash de GoogleTest era el de un mensaje de error

- **Afectó:** M0, configuración de CMake.
- **Síntoma:** `FetchContent` fallaba con HTTP 403 al descargar el tarball de GoogleTest.
- **Cómo se acotó:** `file` sobre el archivo descargado con `curl` para calcular el SHA-256 decía
  *JSON text data*: el proxy del entorno de desarrollo le respondía a `curl -L` con un JSON de error
  (sin `--fail`, curl lo guardó como si fuera el tarball), y su hash había quedado en `URL_HASH`.
- **Causa:** se calculó el hash sin verificar qué se había descargado.
- **Arreglo:** fijar GoogleTest por **commit de git** (`b514bdc`, tag v1.15.2) en vez de URL + hash.
  El SHA de git identifica el contenido, así que no hay un segundo hash que pueda quedar mal.
- **Comprobación:** build limpio desde cero y tests en verde; el CI de GitHub descarga el mismo commit.
- **Aprendizaje:** un hash solo vale si se verificó el archivo del que salió.

## 2026-12-12 — La ruta `USE_CUDA=ON` no se pudo compilar fuera de Colab

- **Afectó:** M0.
- **Síntoma:** el entorno donde se armó la infraestructura no tiene `nvcc`; los paquetes
  `nvidia-cuda-nvcc-cu12` de PyPI solo traen `ptxas`, no el driver `nvcc`.
- **Decisión:** no seguir buscando un toolchain alternativo. La compilación con CUDA se verifica en
  Colab, como primer paso del notebook (issue de M0).
- **Estado:** resuelto el 2026-12-13 (ver la entrada siguiente).

## 2026-12-13 — Primera verificación en Colab: CUDA pasa, ThreadSanitizer aborta

- **Afectó:** M0, issue #6 (`notebooks/00_verificar_cuda.ipynb`).
- **Entorno de medición** (el de todas las mediciones del proyecto, §7):

  | | |
  |---|---|
  | GPU | Tesla T4, 15 360 MiB, compute capability 7.5 |
  | Driver / CUDA | 580.82.07 / CUDA 13.0 (nvcc V13.0.88) |
  | CPU | Intel Xeon @ 2.00 GHz, 2 vCPU |
  | Toolchain | g++ 13.3.0, CMake 3.31.10 |

- **Resultado CUDA:** con `-DUSE_CUDA=ON` todo compila con nvcc 13 (incluido `cuda_compat.h`),
  19/19 tests pasan y `compute-sanitizer --tool memcheck` reporta 0 errores.
- **Síntoma TSan:** la suite `tsan` abortó con
  `FATAL: ThreadSanitizer: unexpected memory mapping 0x798a3f872000-0x798a3fd00000` al listar los
  tests de `test_infra`, antes de ejecutar código del proyecto. Por `set -e`, el script se detuvo
  y la suite CUDA no llegó a correr.
- **Causa:** TSan reserva regiones fijas del espacio de direcciones para su memoria sombra. Los
  kernels recientes aleatorizan más la posición de las bibliotecas (más bits de ASLR) y una puede
  caer dentro de esas regiones. Es un problema del entorno, no del código: la misma suite pasa en
  WSL y en GitHub Actions.
- **Cómo se confirmó:** `setarch $(uname -m) -R ctest --test-dir build-tsan` (ASLR desactivado
  solo para ese proceso) pasa 19/19.
- **Arreglo:** `run_all_tests.sh` corre la suite TSan bajo `setarch -R` cuando está disponible.
- **Hallazgo lateral:** el test `Infra.BackendIsReported` solo comprobaba que `CUDA_BACKEND` no
  fuera vacío, así que un build con `USE_CUDA=ON` que compilara los `.cu` con g++ también lo
  habría pasado. Se reemplazó por `BackendMatchesCompiler`, que exige `"GPU (nvcc)"` con nvcc y
  `"CPU emulation (threads)"` con g++.
- **Segundo fallo, al volver a correr:** las tres suites pasaron, pero `compute-sanitizer` salió con
  código 255 en `test_bpe_count` (`Target application terminated before first instrumented API
  call`): ese test es CPU puro y nunca llama a CUDA, y por defecto el sanitizer lo cuenta como
  error. Como recorre los `test_*` en orden alfabético, `test_infra` no llegó a sanitizarse.
  Arreglo: `--require-cuda-init=no`. Comprobado a mano en Colab sobre `test_bpe_count` (sin
  error) y `test_infra` (0 errores).

## 2026-12-14 — Entrenamiento del modelo: sobreajuste y elección del modelo final

- **Afectó:** M2, issue #12 (`notebooks/01_entrenar_modelo.ipynb`).
- **Entorno:** Colab T4 (el de la entrada anterior), torch 2.14.1+cu130, numpy 2.4.6, repo en
  `ba296e5`. `train.bin` y `val.bin` regenerados en Colab con el CLI y verificados por hash
  (`62c282889b1565e6`, `7f549aa2fcb9723a`).
- **Síntoma:** con la configuración y el presupuesto por defecto (3000 pasos) la pérdida de
  validación tocó su mínimo en el paso 750 (3,385) y terminó en 6,206 (perplejidad 496), mientras
  la de entrenamiento bajaba a 0,31. Las muestras pegaban frases casi literales del libro.
- **Causa:** ~36 épocas sobre un corpus de 674 774 tokens, con 5,08 M parámetros
  (≈ 0,13 tokens por parámetro): el modelo memoriza. `train.py` sobrescribe `ckpt.pt` en cada
  evaluación, así que el mejor modelo de esa corrida no se conservó.
- **Qué se hizo:** tres experimentos, cada uno con su archivo en `docs/experiments/`:
  - EXP-001 — la línea base de arriba.
  - EXP-002 — barrido de `--steps`: el mejor es 1000 (validación 3,337, perplejidad 28,1).
  - EXP-003 — weight decay a 1000 pasos con 3 semillas: λ = 0,3 mejora un 0,46 % en perplejidad
    (efecto real con prueba apareada, irrelevante en la práctica); se mantiene λ = 0,1. La regla
    de decisión fijada antes de correr era una comparación no apareada; queda registrado por qué
    estaba mal planteada.
- **Modelo final:** `--steps 1000`, `--weight-decay 0.1`, semilla 1337 (`sweep/steps1000` en
  Drive). Export en `MyDrive/TinyLLM/export/trained/`:

  | Archivo | Tamaño | SHA-256 (prefijo) |
  |---|---|---|
  | `weights.bin` | 20 310 052 B | `16baea663e533638` |
  | `reference.json` | 107 391 B (5 prompts) | — |

  Reemplaza al export del modelo de 3000 pasos (`weights.bin` `307116a22b6e07e5`). Es el que usan
  los golden tests del motor (M3).
- **Muestras** (prompt de 32 tokens de `val.bin`: *"…que pidiese lo que quisiese: que de las
  paj"*):
  - 3000 pasos, greedy: *"…le desinteresó con los rigurosos. Oyendo"*, *"aquelmoo"*,
    *"naturalco enamorado"*: frases del libro pegadas fuera de contexto y palabras rotas.
  - Final, greedy: *"…— Señor, yo soy yo, que no me ha de dar a la señora Dulcinea del Toboso,
    que no me ha de dar a la señora Dulcinea del Toboso, que es la que…"*: castellano con la
    estructura del libro, pero cae en un **bucle de repetición**.
  - Final, sampling (temperatura 0,8, top-p 0,9): *"…Los cuales, cuando se les ofreció a don
    Fernando, por no embaraterna de su voluntad…"*: sin bucles, con palabras inventadas
    plausibles (perplejidad 28).
- **Decisión:** el bucle es el comportamiento conocido de la decodificación greedy en modelos
  chicos (una secuencia muy probable se refuerza a sí misma). Los golden tests siguen usando
  greedy porque es determinista; la demo del servidor usa sampling.

## 2026-12-14 — Export de las configuraciones de escala

- **Afectó:** M2, issue #13 (`notebooks/02_exportar_escala.ipynb`, `configs/models.json`).
- **Entorno:** Colab con entorno de CPU (Intel Xeon @ 2,20 GHz, 12 GB de RAM), torch 2.14.1+cpu,
  numpy 2.4.6, repo en `d117977`. `torch.get_num_threads()` devolvió 1.
- **Síntoma:** en la primera corrida, `export.py` rechazó `--n-layers 12 --n-heads 16` y la celda
  siguió hasta fallar después, al copiar a Drive, con un `FileNotFoundError` sobre `weights.bin`.
- **Causa:** dos errores en la celda 5. Los flags se armaban a partir de las claves de la
  configuración (`n_layers` → `--n-layers`), pero `export.py` usa `--layers` y `--heads`. Y una
  línea `!comando` ignora el código de salida, así que el bucle no se detuvo en el error. La prueba
  simulada del notebook cubría las celdas de verificación, pero no la que llama a `export.py`.
- **Arreglo:** un diccionario `FLAGS` con los nombres reales y `subprocess.run` con un `assert`
  sobre el código de salida. Los comandos de los 7 modelos se probaron contra el `parse_args()` de
  `export.py`, más una prueba negativa con los flags viejos (rechazados con código 2).
- **Resultado:** los 8 modelos pasan tamaño (36 + 4·parámetros), encabezado y hash. El hash de
  `trained` sigue siendo `16baea663e533638`, y ahora también queda el de su `reference.json`
  (`2ace0f27ccb4eb67`). Los hashes están en `configs/models.json`; en Drive ocupan unos 5,3 GB.
- **Ventana:** C1, C5 y C7 tienen el mismo payload (`6e75e3cf0a5cad47`). Los logits del último
  token son idénticos (Δ = 0 exacto) a los de C1 en todos los prompts con n ≤ w. Con n = 2048
  difieren: max |Δlogit| = 0,130 con w = 128 y 0,070 con w = 512 (la ventana más chica se aleja
  más del modelo sin ventana).
- **Greedy:** con w = 128 y el prompt de 128, los logits son idénticos pero la continuación greedy
  no: sus 50 tokens ocupan las posiciones 128 a 177, donde la ventana ya recorta. Con w = 512 el
  mismo prompt da la misma continuación (177 < 512). Con n = 2048 se genera 1 solo token (el
  contexto se llena) y su argmax no cambió.
- **Observaciones:**
  - Los tiempos de la celda 5 (77, 92 y 131 s para C1, C5 y C7, que son el mismo modelo) incluyen la
    copia a Drive: no son una medición de rendimiento.
  - Con un solo hilo de torch en este entorno, la línea base de PyTorch en CPU del M9 tiene que
    fijar `--threads` explícitamente e informarlo.

## 2026-12-15 — Golden tests del motor cpu-seq contra PyTorch

- **Afectó:** M3, issue #18 (`src/engine/cpu_seq_engine.*`, `tests/engine/test_golden.cpp`).
- **Entorno:** Colab con entorno de CPU, build Release, rama `feat/cpu-seq-engine` en `7d5effb`;
  pesos y `reference.json` de `MyDrive/TinyLLM/export` (hashes en `configs/models.json`).
- **Resultado:** los 18 prompts de los tres modelos (`trained`, `test_256x2_w100`,
  `scale_1024x12`) quedan dentro de la tolerancia de ADR-0006 en todos los logits, y los tokens
  greedy coinciden todos con los de PyTorch (50/50, o 1/1 cuando el prompt llena el contexto).
  El error absoluto máximo fue 9,5·10⁻⁶, unas 100 veces por debajo de la tolerancia (10⁻³).
  Tabla completa en `docs/report/correctitud.md`.
- **Ventana:** `test_256x2_w100` pasa también en los prompts de 100 (la última posición todavía ve
  todas las claves), 101 (primera longitud en la que la ventana recorta) y 333, y en los decodes de
  50 tokens que siguen, donde la ventana recorta en cada paso.
- **Observaciones:**
  - El error relativo máximo llega a 4,6·10⁻³ (prompt de 333 de `test_256x2_w100`), por encima de
    10⁻³. No es un problema: ocurre en logits cercanos a 0, donde un error absoluto de 10⁻⁷ es un
    error relativo grande. Por eso ADR-0006 usa una tolerancia combinada, 1e-3 + 1e-3·|r|.
  - `Golden.Escala1024x12` tardó 536 s, casi todo en el prefill del prompt de 2048 tokens. Es el
    primer dato de lo lenta que es la CPU secuencial con el modelo grande; no es una medición de
    rendimiento (una sola corrida, incluye los decodes y la lectura del JSON).

## 2026-12-15 — Primera validación del backend gpu-naive en la GPU

- **Afectó:** M6, issues #24–#27 (PRs #62–#65), rama `feat/gpu-engine`.
- **Entorno:** Colab con Tesla T4, CUDA 13.0, build Release con `-DUSE_CUDA=ON`.
- **Resultado:**
  - Compila con nvcc sin errores; la suite pasa con nvcc.
  - Golden en GPU: los 18 prompts de `trained`, `test_256x2_w100` y `scale_1024x12` dentro de la
    tolerancia, greedy 50/50 (1/1 con el contexto lleno). Error absoluto máximo 1,1·10⁻⁵, del mismo
    orden que la CPU. Tabla en `docs/report/correctitud.md`.
  - `compute-sanitizer` (memcheck) limpio en los kernels: `test_gpu_ops_naive`,
    `test_gpu_attention_naive` y `test_gpu_engine`.
  - `tinyllm_generate --backend gpu --seed 1` escribe **el mismo texto** que con `--backend cpu`:
    el generador por contador da los mismos números y los logits difieren en ~10⁻⁵, sin cambiar
    ningún token sorteado.
- **Síntoma:** `compute-sanitizer` marcó `test_gpu_runtime` con 2 errores
  (`cudaErrorInvalidValue` en `cudaGetLastError`).
- **Causa:** no es un bug. El test `ErrorDeLanzamiento` lanza a propósito un bloque de 2048 hilos
  para comprobar que el error se convierte en excepción, y el sanitizer informa toda llamada a CUDA
  que falla.
- **Arreglo:** el test pasa a llamarse `ErrorDeLanzamientoErrorIntencional` y `run_all_tests.sh`
  excluye `*ErrorIntencional*` solo bajo el sanitizer; en la suite cuda sigue corriendo.
- **Observaciones (una corrida, no son mediciones formales):**
  - Modelo entrenado, 8 tokens de prompt y 80 generados: 2,1 ms por token en gpu-naive contra
    8,2 ms en cpu-seq.
  - `Golden.Escala1024x12Gpu` tardó 36 s contra 536 s de la CPU, casi todo en el prefill de 2048.

## 2026-12-15 — BPE en GPU validado en la T4

- **Afectó:** M6, issue #29 (PR #66), rama `feat/gpu-bpe`.
- **Entorno:** Colab con Tesla T4, CUDA 13.0, build Release con `-DUSE_CUDA=ON`.
- **Resultado:** los 6 tests de `test_bpe_gpu` pasan con nvcc, incluidos los dos criterios del
  issue, que solo corren con la GPU real:
  - `CorpusCompletoMergesIdenticos`: con 256, 512 y 768 merges sobre el corpus completo
    (2 162 547 bytes), cada merge, su cuenta y la secuencia final son idénticos a la CPU.
  - `EncodeDelCorpusCompletoIdentico`: el encode del corpus completo con los 768 merges del repo
    es idéntico a `Tokenizer::encode`.
  - `compute-sanitizer` (memcheck) sobre los 4 tests de textos chicos: 0 errores. Sobre el corpus
    completo no se corre porque tarda demasiado.
- **Observación (no es una medición):** el test del corpus completo tardó 9,6 s, pero incluye el
  entrenamiento de referencia en CPU (~7 s en la laptop) y tres entrenamientos en GPU (256, 512 y
  768 merges). La comparación de tiempos CPU contra GPU es S6 y va en el M9.

## 2026-12-16 — El CSV de bench_engine anotaba un calentamiento que S6 y S7 no hacían

- **Afectó:** M9, issue #35, `bench/bench_engine.cpp` (mergeado en el #67); datos de EXP-005.
- **Síntoma:** al revisar `exp005_engine.csv`, las filas de S6 y S7 dicen `warmup = 3`, pero
  esos escenarios hacen 1 corrida de calentamiento (son de segundos cada una). El valor salía de
  `--warmup` para todas las filas.
- **Causa:** `Csv::add` escribía `args.warmup` en vez del calentamiento que usó cada medición.
- **Arreglo:** `Csv::add` recibe el calentamiento real; S6 y S7 declaran `warmup = 1` y lo usan
  en `measure` y en el CSV. Probado en emulación: S1 escribe 3 y S7 escribe 1.
- **Datos ya medidos:** las medianas de EXP-005 no cambian (el calentamiento sí fue 1); solo está
  mal esa columna en las filas de S6 y S7 de `exp005_engine.csv`. Se deja el archivo tal como salió
  de la corrida y la nota queda en EXP-005.

## 2026-12-16 — La GEMM con tiles da lo mismo bit a bit que el naive (supuse que no)

- **Afectó:** M7, issue #30 (PR #70), EXP-006.
- **Qué supuse:** que los tiles cambiaban el orden de las sumas y que el resultado iba a diferir del
  naive en unos pocos ε. Lo escribí en el header del kernel y en los tests, y por eso los tests solo
  comparaban contra la CPU con una cota de error.
- **Qué mostró la T4:** los golden con tiles dieron **exactamente** los mismos errores que los del
  naive en los 18 prompts, a cuatro cifras.
- **Por qué:** cada hilo acumula su salida con k = 0, 1, …, in − 1 en orden, igual que el naive; el
  tile solo cambia desde dónde se lee. El relleno suma productos 0 · 0.
- **Arreglo:** se corrigieron los comentarios y se agregó `GemmTiled.IdenticoAlNaive` (igualdad
  exacta). Un mutante que recorre el tile al revés pasa los 112 tests con cota y lo detecta solo
  ese test.

## 2026-12-16 — Golden gpu del modelo entrenado: errores distintos a los registrados en el #27

- **Afectó:** `docs/report/correctitud.md` (tabla de gpu-naive), sin efecto en la correctitud.
- **Qué se vio:** en la corrida de EXP-006 (`f12ed4f`), el golden de gpu-naive de `trained` dio
  errores máximos de 7,6·10⁻⁶ a 3,2·10⁻⁵; la tabla del #27 dice 6,7·10⁻⁶ a 1,1·10⁻⁵. Para
  `test_256x2_w100` y `scale_1024x12` los números son idénticos a los del #27.
- **Qué se sabe:** los kernels naive no cambiaron desde el #27 y siguen 30 veces por debajo de la
  tolerancia (10⁻³), con greedy 50/50.
- **Qué no se sabe:** la causa. Como solo cambia el modelo entrenado, sospecho del archivo
  exportado en Drive (`export/trained`), no del código. Pendiente: comparar el hash de
  `weights.bin` con `configs/models.json` y, si coincide, repetir el golden en `5a24e2a`.

## 2026-12-16 — Causa de los golden distintos: el export del modelo entrenado cambió en Drive

- **Afectó:** golden de `trained` (tablas de cpu-seq y gpu-naive en `correctitud.md`) y la
  trazabilidad de `configs/models.json`. No afecta las mediciones de tiempo (EXP-005 y EXP-006
  usaron todas el mismo archivo, y el tiempo no depende del valor de los pesos).
- **Cómo se encontró:** el notebook 04 ahora compara los hashes de Drive con `configs/models.json`
  antes de los golden. Resultado (sesión de EXP-006 v2):
  - `trained/weights.bin`: `307116a22b6e07e5`, registrado `16baea663e533638`.
  - `trained/reference.json`: `35f93e098406f1ee`, registrado `2ace0f27ccb4eb67`.
  - Los dos modificados el 2026-12-15 a las 20:34 (hora del contenedor, UTC).
  - Los otros 7 modelos coinciden y son del 2026-12-14.
- **Qué explica:** la entrada anterior ("golden gpu del modelo entrenado: errores distintos"). La
  tabla del #27 se midió con el export viejo y la corrida de EXP-006 con el nuevo. Los kernels no
  tienen nada que ver.
- **Qué falta saber:** qué sobrescribió `export/trained` ese día. `export.py` convierte un
  checkpoint de forma determinista, así que si `weights.bin` cambió, cambió el checkpoint de
  origen (`sweep/steps1000/ckpt.pt`), por ejemplo por volver a correr el entrenamiento del
  notebook 01.

## 2026-12-16 — Export del modelo entrenado: causa confirmada y restaurado

- **Afectó:** `MyDrive/TinyLLM/export/trained`, `configs/models.json`, notebooks 01 y 04. Continúa
  las dos entradas anteriores sobre los golden de `trained`.
- **Verificación (Colab, CPU):** `export.py` es determinista para un checkpoint dado, así que se
  exportaron los dos candidatos a una carpeta temporal, con `data/val.bin` regenerado y verificado
  (`7f549aa2fcb9723a`):

  | Checkpoint | `weights.bin` | `reference.json` |
  |---|---|---|
  | `run1/ckpt.pt` (3000 pasos) | `307116a22b6e07e5` | `8b71b5b4ab44ac0a` |
  | `sweep/steps1000/ckpt.pt` (modelo final) | `16baea663e533638` | `7ab7e9e32539ace9` |

- **Causa:** lo que había en Drive desde el 2026-12-15 a las 20:34 UTC era el export del modelo
  de **3000 pasos** (`307116a2…`, el mismo hash que ya registraba la entrada del 2026-12-14 para
  ese modelo). Los checkpoints y los `losses.csv` son del 14: no se reentrenó nada, y EXP-001 a
  EXP-003 siguen describiendo los modelos que hay. Ese día se reescribieron los `config.json` de
  todas las corridas, `run1/losses.png` y después el export: lo que hace un notebook de
  entrenamiento ejecutado de nuevo (con `--resume` no entrena, pero reescribe la configuración y
  exporta). Como el notebook 01 del repo exporta `sweep/steps1000`, lo más probable es que se haya
  corrido una copia vieja, anterior al #49, que exportaba `run1`.
- **Restauración:** se copió a `export/trained` el export de `sweep/steps1000` (verificado:
  `16baea663e533638`). El export de 3000 pasos quedó en `export/trained_3000pasos_respaldo`.
- **`reference.json`:** su hash es ahora `7ab7e9e32539ace9` (antes `2ace0f27ccb4eb67`) con los
  mismos pesos y los mismos prompts. Sus logits se calculan en la CPU de la sesión y otra CPU puede
  dar otros bits (`docs/models.md`, Reproducibilidad). Se actualiza el hash en
  `configs/models.json`. Las tablas de `correctitud.md` del #18 y el #27 se midieron con el
  archivo anterior; las corridas siguientes usan este.
- **Qué se midió con el modelo equivocado:** S1 y S7 de EXP-005 y de EXP-006, y los
  golden de `trained` de EXP-006. Los tiempos siguen valiendo: los dos modelos tienen la misma
  forma (d = 256, 6 capas, contexto 256) y hacen exactamente las mismas cuentas. Los golden de esas
  corridas validan el motor contra la referencia de ese modelo, pero no van al informe.
- **Para que no se repita:**
  - el notebook 01 exporta a una carpeta temporal y solo reemplaza `export/trained` si el hash es
    el registrado (o con `FORCE_EXPORT = True`, para registrar un modelo nuevo);
  - el notebook 04 no corre los golden si algún hash de Drive no coincide con
    `configs/models.json`.

## 2026-12-16 — Sin T4 en una cuenta: la otra cuenta no veía los modelos del Drive

- **Qué pasó:** la cuenta de Colab se quedó sin cuota de T4 y la corrida del #28 se hizo con otra
  cuenta de Google. La celda de integridad falló con `FileNotFoundError` en
  `MyDrive/TinyLLM/export/trained/weights.bin`.
- **Cómo se encontró:** la carpeta `MyDrive/TinyLLM` existía, pero solo tenía `results/2aa62a3`
  vacío, y `/content/drive/.shortcut-targets-by-id` estaba vacío: no había acceso directo a la
  carpeta compartida. La había creado el propio notebook, con `mkdir -p {OUT}` en la celda de
  configuración, al no encontrar nada en esa ruta.
- **Arreglo:** compartir `TinyLLM` desde la cuenta original como Editor, en la cuenta nueva borrar
  la carpeta vacía y agregar un acceso directo en *Mi unidad*, y reiniciar la sesión para volver a
  montar Drive. Los archivos que escribe la cuenta nueva ocupan su propio espacio, lo que además
  evita el Drive lleno de la cuenta original.
- **Para que no se repita:** el notebook 04 comprueba que exista `export` antes del `mkdir` y se
  detiene con las instrucciones si no está.

## 2026-12-16 — Scoreboard final: Colab escribió en Drive pero los archivos no se subieron

- **Qué pasó:** la corrida del notebook 03 (commit `bd263eb`, cuenta `alexinho.ojeda`) terminó
  bien y el `ls` final mostraba los 6 archivos en `results/bd263eb`, pero en Drive la carpeta
  quedó vacía. Al ir a descargarlos, Colab ya había reiniciado la máquina y se perdieron.
- **Cómo se encontró:** con el conector de Drive, la carpeta `bd263eb` existe (creada a las 19:54)
  y no tiene ningún archivo una hora después. Las corridas anteriores, de otra cuenta, sí los
  tienen. El montaje de Drive en Colab escribe primero en el disco de la máquina y sube después:
  una carpeta no ocupa espacio, cada archivo cuenta contra la cuenta que lo crea.
- **Causa confirmada:** en la corrida siguiente, la comprobación nueva del notebook leyó 0 MiB
  libres en el Drive de esa cuenta (`shutil.disk_usage("/content/drive")`).
- **Arreglo:** liberar espacio en esa cuenta y volver a correr el notebook 03.
- **Para que no se repita:** el notebook 03 escribe los resultados en `/content/results`,
  comprueba al montar que el Drive tenga más de 100 MiB libres, y al final copia a Drive, espera
  la subida con `drive.flush_and_unmount()` y descarga un zip al navegador.

## 2026-12-17 — El perfil del batch de 16 mezclaba los decode del calentamiento

- **Qué pasó:** en el primer reparto de `serve_16`, el rango `decode` tenía 128 apariciones para un
  batch que hizo 65 pasos.
- **Cómo se encontró:** `serve_1` también tenía el doble (126 para 63 pasos). Los 63 de más son los
  del request de calentamiento de `tinyllm_serve`, que corre solo (batch 1) antes del rango
  `batch`. La tabla de `decode` de `serve_16` promediaba pasos de batch 1 y de batch 16.
- **Arreglo:** `nsys_breakdown.py --within batch` deja solo las apariciones que caen enteras
  dentro de otro rango; el notebook 06 lo usa para los `decode`. Recalculado sobre los mismos
  `.sqlite`, sin volver a correr: los kernels del decode con batch 16 son el 82,7 % y no el 77,5 %.

## 2026-12-17 — sweeps_table juntaba los dos samplers en una columna

- **Qué pasó:** en la corrida de EXP-009, la tabla de `sweeps_table.py` mostraba una sola columna
  `gpu (opt)` para batching y concurrencia, con los números del sampler en GPU. Los del sampler en
  CPU no aparecían.
- **Cómo se encontró:** el CSV tenía las dos filas de cada caso (una con `sampler=gpu` en
  `options`) y la tabla, la mitad. `variant()` nombraba igual a toda variante `opt` de la GPU, así
  que la segunda fila pisaba a la primera.
- **Arreglo:** `sampler=gpu` en las opciones da otra columna, `gpu (opt, sampler gpu)`, con un
  test. Los números de EXP-009 salen del CSV, que estaba completo; no hubo que volver a medir.
