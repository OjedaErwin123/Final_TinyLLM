# Registro de decisiones de arquitectura (ADR)

Cada decisión importante tiene un archivo con **contexto, decisión, alternativas y consecuencias**.
Una decisión no se edita en silencio: si cambia, el ADR pasa a *Reemplazado por ADR-NNNN* y se
escribe uno nuevo.

| ADR | Decisión | Estado |
|---|---|---|
| [0001](0001-flujo-de-trabajo.md) | Flujo de git, PRs, etiquetas y estructura del repo | Aceptado |
| [0002](0002-lenguaje-build-tests.md) | C++17, CMake, GoogleTest | Aceptado |
| [0003](0003-material-del-curso-y-doble-backend.md) | Submódulo del curso; un `.cu`, dos backends | Aceptado |
| [0004](0004-tokenizer-bpe.md) | BPE: vocabulario, pre-tokenización, conteo, merge, desempate | Aceptado |
| [0005](0005-corpus.md) | Corpus: fuente, limpieza y split | Aceptado |
| [0006](0006-tolerancia-numerica.md) | Tolerancia frente a PyTorch | Aceptado |
| [0007](0007-runtime-gpu.md) | Capa `gpu/runtime.h` sobre `cuda_compat.h` | Aceptado |
| [0008](0008-motor-y-kv-cache.md) | Interfaz del motor, layouts y KV cache | Aceptado |
| [0009](0009-sampling.md) | Sampling y generador aleatorio | Aceptado |
| [0010](0010-cpu-multihilo.md) | CPU-mt con pool de hilos propio | Aceptado |
