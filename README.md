# TinyLLM — motor de inferencia y servidor en C++/CUDA

Proyecto final de *Computación concurrente, paralela y distribuida* (LIA-221, UCB).
Tokenizer BPE entrenado en GPU, motor de inferencia de un transformer decoder-only con kernels CUDA
propios, sampling, servidor concurrente con batching continuo e informe de rendimiento frente a
PyTorch.

El enunciado está en el repositorio del curso, incluido como submódulo en `third_party/lia-221-2026`
(`final_project/README.md`).

## Estado

En construcción. El plan de trabajo está en los milestones e issues del repositorio, y las decisiones
de diseño en `docs/adr/`.
