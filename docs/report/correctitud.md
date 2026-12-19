# Correctitud frente a PyTorch

El motor se compara con la especificación, `reference/model.py`, a través de `reference.json`:
`export.py` guarda, para un conjunto fijo de prompts, los logits de la última posición y los 50
primeros tokens greedy. El golden test (`tests/engine/test_golden.cpp`) carga los mismos pesos,
hace el prefill de cada prompt y compara:

- **Logits:** todos deben cumplir |x − r| ≤ 10⁻³ + 10⁻³·|r| (ADR-0006). La tolerancia combina un
  término absoluto, para los logits cercanos a 0, y uno relativo, para los grandes.
- **Tokens greedy:** deben coincidir todos. El motor genera con su KV cache (decode), así que esto
  valida también el camino de decode, no solo el prefill.

## Corrida final (notebook 07, commit `521551f`)

En la sesión de la corrida final, antes de medir:
- **Tests:** pasaron los 428 de la suite en la T4, compilada con nvcc. El golden del modelo de escala
  se corrió solo en GPU, porque en cpu-seq tarda minutos.
- **compute-sanitizer:** sin errores en los 8 tests de kernels.
- **Referencia:** `export.py` la recalculó en la misma sesión. Los tres `weights.bin` que escribió
  fueron idénticos byte a byte a los de Drive.
- **Golden:** pasaron contra esa referencia. El error máximo fue 9,5·10⁻⁶ en cpu-seq, cpu-mt (2
  hilos) y GPU, con el modelo entrenado. Con el de ventana fue 6,6·10⁻⁷. Todos los tokens greedy
  coinciden.

Las secciones siguientes son las validaciones de cada backend al implementarlo, con sus sesiones.

## Motor cpu-seq (issue #18)

Colab, entorno de CPU, build Release, FP32. Error absoluto máximo y error relativo máximo,
max |x − r| / max(|r|, 10⁻⁶), sobre los 1024 logits de cada prompt.

| Modelo | Prompt (tokens) | Error abs. máx. | Error rel. máx. | Fuera de tolerancia | Greedy |
|---|---:|---:|---:|---:|---:|
| `trained` (256 × 6) | 1 | 6,7·10⁻⁶ | 1,7·10⁻⁴ | 0 | 50/50 |
| | 8 | 6,2·10⁻⁶ | 7,5·10⁻⁴ | 0 | 50/50 |
| | 32 | 9,5·10⁻⁶ | 8,3·10⁻⁵ | 0 | 50/50 |
| | 128 | 8,6·10⁻⁶ | 9,4·10⁻⁴ | 0 | 50/50 |
| | 256 | 6,7·10⁻⁶ | 3,1·10⁻⁴ | 0 | 1/1 |
| `test_256x2_w100` (ventana 100) | 1 | 6,0·10⁻⁷ | 7,4·10⁻⁴ | 0 | 50/50 |
| | 8 | 5,4·10⁻⁷ | 1,6·10⁻⁴ | 0 | 50/50 |
| | 32 | 5,4·10⁻⁷ | 1,1·10⁻⁴ | 0 | 50/50 |
| | 99 | 6,0·10⁻⁷ | 1,4·10⁻⁴ | 0 | 50/50 |
| | 100 | 3,0·10⁻⁷ | 2,8·10⁻⁴ | 0 | 50/50 |
| | 101 | 5,1·10⁻⁷ | 1,5·10⁻³ | 0 | 50/50 |
| | 333 | 4,2·10⁻⁷ | 4,6·10⁻³ | 0 | 50/50 |
| | 512 | 4,2·10⁻⁷ | 4,2·10⁻⁴ | 0 | 1/1 |
| `scale_1024x12` (154 M parámetros) | 1 | 5,0·10⁻⁶ | 6,6·10⁻⁴ | 0 | 50/50 |
| | 8 | 3,4·10⁻⁶ | 9,3·10⁻⁴ | 0 | 50/50 |
| | 32 | 4,1·10⁻⁶ | 1,1·10⁻³ | 0 | 50/50 |
| | 128 | 2,9·10⁻⁶ | 1,2·10⁻³ | 0 | 50/50 |
| | 2048 | 2,7·10⁻⁶ | 1,6·10⁻³ | 0 | 1/1 |

Cuando el prompt llena el contexto (256, 512 y 2048), la referencia genera un solo token.

**Lectura.** El error absoluto no pasa de 10⁻⁵ en ningún caso: queda unas 100 veces por debajo de la
tolerancia. Es el error esperable de hacer las mismas cuentas en FP32 en otro orden: nuestras sumas
son secuenciales y las de PyTorch usan otras librerías y vectorización. El error no crece con la
longitud del prompt ni con el tamaño del modelo: el prompt de 2048 en el modelo de 154 M tiene el
mismo orden de error que el de 1 token.

El error relativo pasa de 10⁻³ en algunos prompts, pero siempre en logits cercanos a 0, donde un
error absoluto de 10⁻⁷ se convierte en un error relativo grande. Por eso la tolerancia no puede ser
solo relativa.

**Ventana deslizante.** El modelo entrenado no tiene ventana, así que la ventana se valida con
`test_256x2_w100` (w = 100). El prompt de 100 es el último en el que la última posición ve todas las
claves; con 101 la ventana recorta por primera vez; 333 cae en mitad de cualquier tamaño de tile. En
los 50 tokens de decode de esos prompts, la ventana recorta en cada paso. Todos coinciden.

## Motor gpu-naive (issue #27)

Colab, Tesla T4, CUDA 13.0, build Release con nvcc, FP32. Los mismos 18 prompts.

| Modelo | Prompt (tokens) | Error abs. máx. | Error rel. máx. | Fuera de tolerancia | Greedy |
|---|---:|---:|---:|---:|---:|
| `trained` (256 × 6) | 1 | 6,7·10⁻⁶ | 5,8·10⁻⁴ | 0 | 50/50 |
| | 8 | 6,7·10⁻⁶ | 1,9·10⁻³ | 0 | 50/50 |
| | 32 | 8,6·10⁻⁶ | 1,4·10⁻⁴ | 0 | 50/50 |
| | 128 | 7,6·10⁻⁶ | 4,6·10⁻⁴ | 0 | 50/50 |
| | 256 | 1,1·10⁻⁵ | 5,5·10⁻³ | 0 | 1/1 |
| `test_256x2_w100` (ventana 100) | 1 | 5,4·10⁻⁷ | 6,1·10⁻⁴ | 0 | 50/50 |
| | 8 | 7,7·10⁻⁷ | 1,5·10⁻⁴ | 0 | 50/50 |
| | 32 | 6,0·10⁻⁷ | 9,7·10⁻⁵ | 0 | 50/50 |
| | 99 | 3,9·10⁻⁷ | 1,4·10⁻⁴ | 0 | 50/50 |
| | 100 | 3,6·10⁻⁷ | 1,9·10⁻⁴ | 0 | 50/50 |
| | 101 | 5,1·10⁻⁷ | 3,6·10⁻⁴ | 0 | 50/50 |
| | 333 | 4,8·10⁻⁷ | 3,6·10⁻³ | 0 | 50/50 |
| | 512 | 5,4·10⁻⁷ | 1,3·10⁻³ | 0 | 1/1 |
| `scale_1024x12` (154 M parámetros) | 1 | 4,0·10⁻⁶ | 2,0·10⁻³ | 0 | 50/50 |
| | 8 | 3,0·10⁻⁶ | 5,6·10⁻⁴ | 0 | 50/50 |
| | 32 | 4,1·10⁻⁶ | 1,0·10⁻³ | 0 | 50/50 |
| | 128 | 4,3·10⁻⁶ | 1,1·10⁻³ | 0 | 50/50 |
| | 2048 | 3,1·10⁻⁶ | 8,7·10⁻³ | 0 | 1/1 |

**Lectura.** La GPU queda tan cerca de PyTorch como la CPU: error absoluto ≤ 1,1·10⁻⁵, unas 90 veces
por debajo de la tolerancia, y todos los tokens greedy iguales. Los kernels hacen las mismas
cuentas en otro orden y con multiplicaciones y sumas fusionadas (FMA), así que el error es otro pero
del mismo tamaño. Además, con la misma semilla, la generación con sampling en GPU escribe el mismo
texto que en CPU: el generador por contador da los mismos números y diferencias de 10⁻⁵ en los
logits no alcanzan para cambiar un token sorteado.

## gpu con la GEMM con tiles (issue #30)

Colab, Tesla T4, CUDA 13.0, commit `f12ed4f`, opciones `gemm_tiles,tile=16,min_rows=1` (todos los
lineales, también los del decode de una fila, pasan por la GEMM con tiles). Los mismos 18 prompts:
**0 fuera de tolerancia y greedy completo en todos**, con errores **idénticos** a los de gpu-naive
medidos en la misma corrida.

No es casualidad: cada hilo de la GEMM con tiles suma k = 0, 1, …, in − 1 en el mismo orden que el
kernel naive, así que el resultado es igual bit a bit. Los tiles cambian de dónde se leen los datos
(memoria compartida en vez de global), no las cuentas. `GemmTiled.IdenticoAlNaive` lo comprueba en
cada build.

`compute-sanitizer` (memcheck) sobre `test_gemm_tiled` (112 tests) y `test_gpu_engine`: 0 errores.

**Nota sobre `trained`:** en esa corrida, `export/trained` de Drive tenía por error el modelo de
3000 pasos (journal, 2026-12-16). La conclusión (tiles idéntico al naive) vale igual porque compara
dos backends con el mismo archivo, y `test_256x2_w100` y `scale_1024x12` sí eran los registrados.
Las cifras de `trained` con el modelo final se toman en la próxima corrida, que ya verifica los
hashes antes de los golden.

## gpu con todas las optimizaciones del M7 hasta EXP-007 (issues #30, #31, #33)

Colab, Tesla T4, CUDA 13.0, commit `62152f3`, opciones
`gemm_tiles,tile=auto,min_rows=1,gemv,gemv_rows=16,warp_reductions`. Hashes de los modelos
verificados contra `configs/models.json` antes de correr (modelo entrenado restaurado).

| Modelo | Prompt (tokens) | Error abs. máx. gpu-opt | Error abs. máx. gpu-naive (misma corrida) | Fuera | Greedy |
|---|---:|---:|---:|---:|---:|
| `trained` | 1 | 1,9·10⁻⁶ | 7,2·10⁻⁶ | 0 | 50/50 |
| | 8 | 4,3·10⁻⁶ | 8,6·10⁻⁶ | 0 | 50/50 |
| | 32 | 5,7·10⁻⁶ | 1,0·10⁻⁵ | 0 | 50/50 |
| | 128 | 8,6·10⁻⁶ | 8,6·10⁻⁶ | 0 | 50/50 |
| | 256 | 6,7·10⁻⁶ | 1,2·10⁻⁵ | 0 | 1/1 |
| `test_256x2_w100` | 1 a 512 (8 prompts) | ≤ 6,0·10⁻⁷ | ≤ 7,7·10⁻⁷ | 0 | completo |
| `scale_1024x12` | 1 a 2048 (5 prompts) | ≤ 3,7·10⁻⁶ | ≤ 4,3·10⁻⁶ | 0 | completo |

El GEMV y las reducciones por warp suman en otro orden que la CPU (32 sumas parciales y un árbol), y
el error baja: el de una suma en árbol crece con log₂(n) y el de una suma en serie, con n. La
diferencia con la tabla del #27 en `trained` (≤ 1,1·10⁻⁵ allí, ≤ 1,2·10⁻⁵ aquí con gpu-naive) viene
del `reference.json` regenerado en otra CPU (journal, 2026-12-16).

`compute-sanitizer` (memcheck) sobre `test_warp_ops`, `test_gpu_engine` y `test_gpu_attention_naive`:
0 errores.
