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

### Línea base (gpu-naive), commit `ec97f37`, Tesla T4

Análisis en `docs/experiments/EXP-005.md`; CSV en `docs/experiments/data/exp005_*.csv`.

| Escenario | Caso | Unidad | cpu-seq (seq) | cpu-mt (mt) | gpu (naive) | HF tokenizers (cpu) | torch cpu (eager) | torch gpu (compiled) | torch gpu (eager) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| S1 | batch 1, context 32 | ms/token | 6.52 [6.34–7.04] | 4.07 [3.92–4.26] | 3.80 [3.78–4.70] | — | 7.75 [4.74–14.56] | 2.80 [2.63–3.17] | 4.53 [4.42–4.93] |
| S1 | batch 1, context 256 | ms/token | 7.82 [7.58–8.09] | 4.42 [4.29–4.84] | 4.33 [4.31–4.35] | — | 5.59 [5.21–5.95] | 1.99 [1.90–2.15] | 4.95 [4.79–6.61] |
| S2 | batch 1, context 2048 | ms/token | — | — | 23.24 [23.05–23.75] | — | — | 15.36 [15.16–15.77] | 9.17 [8.67–10.31] |
| S2 | batch 16, context 2048 | ms/token | — | — | 140.0 [138.9–141.4] | — | — | 47.82 [46.47–85.32] | 47.99 [47.07–48.78] |
| S3 | prompt 512 | ms to first token | — | — | 3309.2 [3240.1–3392.8] | — | — | 60.09 [58.92–61.46] | 59.14 [57.65–61.52] |
| S3 | prompt 2048 | ms to first token | — | — | 16232.7 [16023.7–16512.9] | — | — | 281.0 [277.2–281.8] | 290.5 [288.4–293.4] |
| S4 | N 512, full causal | ms | — | — | 7.68 [7.47–7.69] | — | — | 0.428 [0.409–0.539] | 0.466 [0.459–0.503] |
| S4 | N 512, window 128 | ms | — | — | 3.30 [3.29–3.31] | — | — | 0.593 [0.552–0.662] | 0.465 [0.455–0.487] |
| S4 | N 1024, full causal | ms | — | — | 24.29 [23.46–25.74] | — | — | 0.988 [0.945–1.063] | 0.725 [0.696–0.748] |
| S4 | N 1024, window 128 | ms | — | — | 5.60 [5.37–5.77] | — | — | 1.65 [1.60–1.76] | 1.39 [1.38–1.64] |
| S4 | N 2048, full causal | ms | — | — | 112.0 [106.6–114.0] | — | — | 3.92 [3.81–4.08] | 3.43 [2.74–3.70] |
| S4 | N 2048, window 128 | ms | — | — | 13.16 [12.23–13.59] | — | — | 7.47 [7.22–7.75] | 7.20 [7.03–7.34] |
| S5 | top-p 0.9, vocab 1024, batch 1 | ms | 0.055 [0.052–0.101] | — | — | — | 0.186 [0.180–0.208] | 0.239 [0.223–0.317] | 0.372 [0.359–0.388] |
| S5 | top-p 0.9, vocab 1024, batch 64 | ms | 4.78 [4.71–5.10] | — | — | — | 5.68 [5.55–6.27] | 0.271 [0.255–0.305] | 0.360 [0.335–0.389] |
| S6 | 768 merges, corpus completo | ms | 8356.0 [7677.1–8967.1] | — | 255.0 [252.8–256.2] | 1080.2 [1061.9–1256.4] | — | — | — |
| S7 | 16 clients, prompt 64, 64 new tokens | tokens/s | 79.86 [79.07–80.33] | 121.5 [111.9–142.4] | 1890.8 [1885.5–1895.0] | — | 845.9 [247.0–914.2] | — | 3181.7 [2804.6–3301.2] |

S7 compilado no aparece: `bench_torch.py` solo lo corre en eager.
