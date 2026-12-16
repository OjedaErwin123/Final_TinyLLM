# Scoreboard (§6.3)

Tabla de los escenarios S1–S7 de nuestros backends contra PyTorch. La genera
`python/scoreboard.py` a partir de los CSV de `notebooks/03_benchmarks.ipynb`; cada corrida queda en
`MyDrive/TinyLLM/results/<commit>/` y la que entra al informe se copia a `docs/experiments/data/`.

## Cómo se mide

| Escenario | Qué se cronometra | Nuestro programa | Igual que `bench_torch.py` |
|---|---|---|---|
| S1 | Un paso de decode más sampling top-p 0,9, con el caché en la posición `context − 1` (modelo entrenado, batch 1, contexto 32 y 256) | `bench_engine` | Sí: se usa `Engine::rewind` para repetir el mismo paso, como `reset()` en PyTorch |
| S2 | Lo mismo con el modelo de escala `scale_1024x12`, batch 1 y 16, contexto 2048 | `bench_engine` | Sí |
| S3 | Prefill de 512 y 2048 tokens (tiempo hasta el primer token) | `bench_engine` | Sí |
| S4 | Atención de una capa, 16 cabezas de 64, N = 512, 1024 y 2048, causal completa y con ventana 128 | `bench_attention` (eventos CUDA) | Casi: además escribimos K y V en el caché (una copia de 2·N·d floats) |
| S5 | Top-p 0,9 sobre filas de 1024 logits, batch 1 y 64 | `bench_engine` (CPU) | Sí; el sampling en GPU es el issue #28 |
| S6 | Entrenar BPE con 768 merges sobre el corpus completo | `bench_engine` | PyTorch usa HF tokenizers con vocabulario 1024, en CPU |
| S7 | 16 clientes concurrentes, prompt 64, 64 tokens nuevos (tokens/s) | `bench_engine` con el servidor | Sí |

- Mediana de 10 corridas después de 3 de calentamiento, con mínimo y máximo (S6: 3 corridas; S7: 5).
- Cada fila del CSV lleva la GPU, el driver, la versión de CUDA, la CPU y el commit.
- S2 y S3 en CPU solo con `--slow`: PyTorch en CPU tampoco los corre.

## Resultados

Pendiente: línea base de la implementación naive en la T4.
