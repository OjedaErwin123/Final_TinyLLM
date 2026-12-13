# Cómo se trabaja en este repositorio

Resumen operativo de [ADR-0001](docs/adr/0001-flujo-de-trabajo.md). Si algo de aquí cambia, cambia
primero el ADR.

## Ciclo de una tarea

1. **Issue** con criterios de aceptación verificables, etiquetas (`type:`, `area:` y, si aplica,
   `backend:`) y milestone.
2. **Rama** desde `main` actualizado: `<tipo>/<tema-corto>`, por ejemplo `feat/bpe-pair-count`,
   `fix/kv-cache-offset`, `exp/attn-online-softmax`, `docs/adr-tokenizer`.
3. **Commits pequeños** con [Conventional Commits](https://www.conventionalcommits.org/es/):
   `tipo(alcance): resumen en minúscula y en imperativo`.
   - tipos: `feat`, `fix`, `test`, `perf`, `bench`, `exp`, `refactor`, `docs`, `build`, `ci`, `chore`
   - alcances: `tokenizer`, `engine`, `sampling`, `server`, `gpu`, `bench`, `data`, `report`, `infra`
4. **PR** contra `main` con la plantilla completa. Un PR trata **un solo tema** y cambia
   **como mucho ~400 líneas sin contar tests**. Si crece más, se parte.
5. **CI en verde** (`cpu`, `tsan`, `format`) y revisión propia del diff completo.
6. **Squash merge**: el título del PR se vuelve el commit de `main`, así que sigue el mismo formato.
7. Al cerrar un milestone, **tag** `vX.Y-<hito>` (por ejemplo `v0.1-tokenizer`).

## Definición de terminado

Un PR está terminado cuando:

- compila sin CUDA (`cmake -S . -B build && cmake --build build`);
- `scripts/run_all_tests.sh` pasa;
- todo kernel GPU nuevo tiene su gemelo en CPU y un test que los compara con la tolerancia
  declarada y justificada;
- si cambia el rendimiento: trae su entrada `docs/experiments/EXP-NNN.md` y la fila actualizada del
  scoreboard;
- si resolvió un problema no trivial: trae su entrada en `docs/journal.md`;
- si tomó una decisión de diseño: trae su ADR o actualiza uno existente.

## Comandos

```sh
git clone --recurse-submodules https://github.com/OjedaErwin123/Final_TinyLLM.git
scripts/run_all_tests.sh             # CPU + ThreadSanitizer (+ CUDA si hay nvcc)
cmake -S . -B build -DUSE_CUDA=ON    # motor GPU (Colab)
clang-format -i <archivos>           # formato (lo verifica el CI)
```
