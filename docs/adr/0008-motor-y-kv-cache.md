# ADR-0008 — Interfaz del motor, layouts de memoria y KV cache

- **Estado:** Aceptado (2026-12-12)

## Contexto

`model.py` es la especificación: `forward` sin caché, y `prefill` / `decode_step` con caché de K, V
y de las últimas `conv_width − 1` entradas normalizadas de la convolución. El servidor necesita
admitir y sacar requests del batch entre pasos de decode (batching continuo).

## Decisión

### Interfaz (patrón Strategy)

Una interfaz `Engine` con tres backends (`CpuSeq`, `CpuMt`, `Gpu`):

- `forward(tokens) → logits [N, V]`: sin caché; es lo que compara el golden test con `last_logits`.
- `prefill(slot, tokens) → logits [V]` de la última posición; llena el caché de ese slot.
- `decode(slots, tokens) → logits [B, V]`: un paso para cada slot activo del batch.

Se eligió despacho virtual: se llama una vez por paso de decode o por prefill, así que su costo (un
salto indirecto) es despreciable frente a un paso de microsegundos o milisegundos. Dentro de los
bucles por elemento no hay virtuales.

### Pesos

- Se leen de `weights.bin` (formato de `export.py --format`) en **un solo bloque contiguo**, y cada
  tensor es una vista con desplazamiento. En GPU es una sola copia al dispositivo.
- **Se conserva el layout del archivo**, `[out, in]` en row-major. En decode (GEMV), la fila `j` de
  `W` es contigua y un warp por fila lee coalescente. En prefill es un GEMM `X·Wᵀ` donde los dos
  operandos son contiguos en `K`. Transponer al cargar es un experimento, no la base.

### KV cache

- **Preasignado** por slot: `K, V : [capa][slot][cabeza][pos][d]`, el mismo orden que
  `new_cache` de la referencia (`[B, H, ctx, d]` por capa). Historia de la convolución:
  `[capa][slot][conv_width − 1][d_model]`.
- **Memoria:** `2 · l · d_model · 4 B` por token y por slot.

| Configuración | Por token | Por slot (contexto lleno) | 16 slots | 64 slots |
|---|---|---|---|---|
| entrenada (d 256, l 6, ctx 256) | 12 KB | 3 MB | 48 MB | 192 MB |
| escala (d 1024, l 12, ctx 2048) | 96 KB | 192 MB | 3 GB | 12 GB |

  Con 64 slots, la configuración de escala casi llena los ~15 GB de la T4. El número de slots es un
  parámetro de construcción del motor.
- Con ventana deslizante el caché sigue teniendo `context` posiciones (como la referencia) y la
  ventana se aplica en la máscara. Un buffer circular de `w` posiciones es un experimento.

### Generación

- **No hay token de fin:** el modelo no tiene tokens especiales y `train.py` entrena sobre ventanas
  de un flujo continuo. Una generación termina por `max_new_tokens` o porque se llenó el contexto
  (`pos == context`, ya que `pos_emb` solo tiene `context` filas). `Completion` dice cuál de las dos.
- **Admisión:** como `tiny_server`, en cada ronda el scheduler admite requests hasta llenar los
  slots libres, hace el prefill de cada uno (en serie) y luego un paso de decode para todo el batch.
  El prefill por partes (*chunked prefill*) es un experimento.

## Alternativas

- *Plantillas en lugar de interfaz virtual:* cero costo de despacho, pero el servidor tendría que
  ser una plantilla por backend. No compensa a esta granularidad.
- *KV cache paginado (estilo vLLM):* ahorra memoria con requests de longitudes distintas, pero
  agrega una tabla de páginas y una indirección en cada lectura de atención. Queda como experimento
  si sobra tiempo.
