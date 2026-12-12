# ADR-0009 — Sampling y generador aleatorio

- **Estado:** Aceptado (2026-12-12)

## Decisión

- **Cadena de procesadores de logits:** temperatura → top-k → top-p → sorteo. Cada etapa es
  opcional. `greedy` es `argmax` directo (empate: el menor ID).
- **Semántica de top-p idéntica a `bench_torch.py`:** con las probabilidades ordenadas de mayor a
  menor, se conserva el token `i` si `acumulada(i) − p(i) < P`. Así se incluye el token que cruza
  `P`, y siempre queda al menos uno. El orden empata por ID ascendente, para ser determinista.
- **Generador basado en contador:** `u = uniforme(semilla, request_id, paso)` con una mezcla tipo
  *splitmix64*, como función `__host__ __device__`. Da los mismos números en CPU y en GPU, y no
  tiene estado compartido entre requests (ni entre hilos).
- **El sorteo** se hace por CDF inversa sobre las probabilidades filtradas y renormalizadas.

## Por qué

- Con un generador con estado (por ejemplo `std::mt19937` compartido), el resultado dependería del
  orden en que el scheduler procesa los requests, y los tests de CPU contra GPU no podrían comparar
  tokens sorteados.
- `torch.multinomial` usa otro generador. Contra PyTorch se compara la **distribución filtrada**
  (qué tokens sobreviven y con qué probabilidad), no el token sorteado.

## Consecuencias

- Dónde corre el sampling (CPU o GPU) es una pregunta de S5 con vocabulario 1024. Se mide; no se
  supone.
