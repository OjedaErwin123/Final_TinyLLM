#!/usr/bin/env bash
# Corre todas las suites de tests del proyecto.
#
#   scripts/run_all_tests.sh            CPU (kernels emulados) + ThreadSanitizer, y CUDA si hay nvcc
#   scripts/run_all_tests.sh --no-cuda  solo CPU y ThreadSanitizer
#   scripts/run_all_tests.sh --cuda     exige CUDA (falla si no hay nvcc o GPU)
#
# En Colab con GPU corre además compute-sanitizer sobre los tests CUDA.
set -euo pipefail

cd "$(dirname "$0")/.."
ROOT="$(pwd)"
JOBS="$(nproc 2>/dev/null || echo 2)"
CUDA_MODE="auto"
EXTRA_CMAKE_ARGS=()

for arg in "$@"; do
  case "$arg" in
    --no-cuda) CUDA_MODE="off" ;;
    --cuda) CUDA_MODE="on" ;;
    -D*) EXTRA_CMAKE_ARGS+=("$arg") ;;
    *) echo "opción desconocida: $arg" >&2; exit 2 ;;
  esac
done

section() { printf '\n==== %s ====\n' "$1"; }

# ThreadSanitizer reserva regiones fijas del espacio de direcciones para su memoria sombra.
# Con kernels recientes (más bits de ASLR) una biblioteca puede caer dentro de ellas y TSan
# aborta con "unexpected memory mapping" antes de correr nada (pasa en Colab). setarch -R
# desactiva la aleatorización solo para este proceso y sus hijos. Ver docs/journal.md.
NO_ASLR=()
if command -v setarch >/dev/null 2>&1 && setarch "$(uname -m)" -R true 2>/dev/null; then
  NO_ASLR=(setarch "$(uname -m)" -R)
fi

run_suite() {
  local name="$1"; shift
  local dir="$ROOT/build-$name"
  local runner=()
  [[ "$name" == "tsan" ]] && runner=("${NO_ASLR[@]}")
  section "$name: configurar y compilar"
  cmake -S "$ROOT" -B "$dir" "$@" "${EXTRA_CMAKE_ARGS[@]}"
  cmake --build "$dir" -j "$JOBS"
  section "$name: tests"
  "${runner[@]}" ctest --test-dir "$dir" --output-on-failure -j "$JOBS"
}

git submodule update --init --recursive

run_suite cpu -DCMAKE_BUILD_TYPE=Release
run_suite tsan -DTINYLLM_TSAN=ON

if [[ "$CUDA_MODE" == "off" ]]; then
  section "CUDA omitido (--no-cuda)"
elif command -v nvcc >/dev/null 2>&1; then
  run_suite cuda -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=ON
  if command -v compute-sanitizer >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    section "compute-sanitizer"
    for exe in "$ROOT"/build-cuda/tests/test_*; do
      [[ -x "$exe" ]] || continue
      # --require-cuda-init=no: los tests que son CPU puro no llaman a CUDA, y eso no es un error.
      # Los tests *ErrorIntencional* provocan un error de CUDA a propósito (para probar que se
      # detecta) y el sanitizer lo informaría; corren en la suite cuda de arriba.
      compute-sanitizer --tool memcheck --require-cuda-init=no --error-exitcode 1 "$exe" \
        --gtest_brief=1 --gtest_filter='-*ErrorIntencional*'
    done
  fi
elif [[ "$CUDA_MODE" == "on" ]]; then
  echo "se pidió --cuda pero no hay nvcc" >&2
  exit 1
else
  section "CUDA omitido (no hay nvcc)"
fi

section "todo OK"
