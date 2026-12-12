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
- **Estado:** pendiente de verificar en Colab.
