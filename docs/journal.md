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
