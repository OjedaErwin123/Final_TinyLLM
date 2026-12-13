# ADR-0006 — Tolerancia numérica frente a PyTorch y entre backends

- **Estado:** Aceptado (2026-12-12)

## Decisión

Un valor calculado `x` pasa contra la referencia `r` si

    |x − r| ≤ atol + rtol·|r|,   con atol = rtol = 1·10⁻³ en los logits.

Siempre se reportan por separado el **error absoluto máximo** `max|x − r|` y el **error relativo
máximo** `max |x − r| / max(|r|, 10⁻⁶)`.

- **Generación greedy:** los 50 tokens deben coincidir con `reference.json`. Si difieren, se
  demuestra que en el primer token distinto los dos mejores logits de PyTorch están a menos de la
  tolerancia (un casi-empate), usando `model.pt` desde Python.
- **Kernels contra su gemelo CPU:** cada test declara su propia tolerancia con su justificación (la
  longitud de la reducción y la magnitud de los datos), como el test de humo de M0.
- **Tokenizer:** igualdad exacta (merges, IDs y bytes).

## Por qué esos valores

- La unidad de redondeo de FP32 es `u = 2⁻²⁴ ≈ 6·10⁻⁸`. Un producto punto de largo `K` sumado en
  otro orden tiene un error típico del orden de `√K · u · ‖·‖`. Con `K = 1024` (la entrada de
  `fc2`) es ~2·10⁻⁶ relativo por operación.
- Acumulado a lo largo de 6 capas, con LayerNorm (que divide por la desviación estándar) y GELU, se
  espera un error de 10⁻⁵–10⁻⁴ en logits de magnitud ~1–10. La tolerancia de 10⁻³ deja un margen
  de 10 a 100 veces.
- Hace falta `atol`: en un logit cercano a 0, el error relativo explota aunque el error absoluto sea
  ínfimo.
- **Para la configuración de escala** (12 capas, `K = 4096`) el margen no se supone: se **mide** y
  se reporta. Si 10⁻³ no alcanza, se cambia con un ADR nuevo y la medición que lo justifica.

## Alternativas

- *Solo error relativo:* falla en logits cercanos a cero.
- *Igualdad bit a bit:* imposible con distinto orden de suma (la suma en coma flotante no es
  asociativa).
