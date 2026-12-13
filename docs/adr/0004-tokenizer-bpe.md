# ADR-0004 — Tokenizer BPE: vocabulario, pre-tokenización, conteo, merge y desempate

- **Estado:** Aceptado (2026-12-12)

## Contexto

El tokenizer en GPU debe aprender **exactamente** los mismos merges que el de CPU (§5). Eso solo es
posible si la especificación no deja nada al criterio de la implementación: qué pares cuentan, cómo
se fusionan las rachas y cómo se desempata. `train.py` exige IDs `< vocab_size` en `uint16`, y el
modelo no tiene tokens especiales. S6 (`bench_torch.py`) compara contra Hugging Face con
`ByteLevel` y `vocab_size=1024`.

## Decisión

### Vocabulario

- IDs `0..255` = los bytes. El merge de rango `r` (0-based) crea el token `256 + r`.
- **768 merges → vocabulario de 1024.** Sin tokens especiales ni token de fin de texto (ADR-0008).
- Si en algún paso la frecuencia máxima es `< 2`, el entrenamiento se detiene antes.

### Pre-tokenización: límites sobre el flujo completo

El entrenamiento trabaja sobre **la secuencia completa del corpus** (no sobre un diccionario de
palabras). Hay un flag `limite[i]` que dice si hay un límite **antes** del token `i`. **Un par
`(t[i], t[i+1])` solo cuenta y solo se fusiona si `limite[i+1]` es falso.** Así ningún token cruza
un límite.

Los límites se calculan una vez, sobre los bytes, con una función pura de cada posición (un *map*):

- Un byte de continuación UTF-8 (`10xxxxxx`) nunca lleva límite: no se parte un carácter.
- La clase de un carácter se decide por su primer byte `b`:
  - `ESPACIO`: `b == 0x20`
  - `SALTO`: `b == 0x0A`
  - `LETRA`: `A–Z`, `a–z`, `0–9`, o `b == 0xC3` (letras latinas con tilde, `ñ`, `ü`, en NFC)
  - `OTRO`: todo lo demás (puntuación ASCII, `¡ ¿ « »` con `0xC2`, `— “ ” …` con `0xE2`)
- Hay límite antes del carácter actual (salvo en la posición 0) si se cumple **alguna** de estas:
  1. el actual es `ESPACIO`, porque un espacio abre un trozo nuevo y se pega a lo que sigue;
  2. el actual es `SALTO`, o el anterior es `SALTO`;
  3. el anterior no es `ESPACIO` y su clase es distinta de la del actual.

Ejemplos: `" Mancha,"` → `" Mancha"` y `","`; `"—dijo"` → `"—"` y `"dijo"`; `" ¿qué?"` → `" ¿"`,
`"qué"` y `"?"`.

### Conteo

En cada paso se cuenta **toda posición `i`** con `limite[i+1]` falso, incluidas las solapadas: en
`a a a` el par `(a,a)` cuenta 2. Es un *map* seguido de un histograma. Con IDs `< 1024`, la clave
`a·1024 + b < 2²⁰` indexa un histograma denso de 4 MB.

### Merge: de izquierda a derecha, sin solapamiento

- Si `a ≠ b`, dos coincidencias no pueden solaparse: se fusionan todas.
- Si `a = b`, dentro de una racha de coincidencias consecutivas se fusionan las posiciones que
  están a **distancia par del inicio de la racha**. `a a a` → `(aa) a`; `a a a a` → `(aa)(aa)`.
- El token fusionado conserva el `limite` de su primera mitad. La secuencia se reconstruye sin
  huecos con flags + scan exclusivo + scatter (patrones de `09_scan` y `10_filter`), y los flags de
  límite viajan con los tokens.

### Desempate

Gana el par con **mayor frecuencia**; si empatan, el de **menor clave** `a·1024 + b`. En GPU se
empaqueta como `((~cuenta) << 32) | clave` en 64 bits y se reduce con `atomicMin`, que el emulador
implementa. El resultado es determinista por construcción.

### Encode y decode

- **Encode:** se aplican los mismos límites y, dentro de cada trozo, los merges en orden de rango.
  Equivale a aplicar el merge `r` sobre todo el texto para `r = 0, 1, ...`, porque un merge que
  involucra al token `256 + r` tiene rango mayor que `r`. **Propiedad a testear:** `encode(corpus)`
  es idéntico a la secuencia final del entrenamiento.
- **Decode:** concatenar los bytes de cada token. `decode(encode(x)) == x` para todo texto `x`.

## Alternativas

- *Sin pre-tokenización:* lo más literal y simple, pero los tokens cruzan palabras y S6 compararía
  un problema distinto del que resuelve Hugging Face.
- *Diccionario de palabras (como HF):* más rápido en CPU, pero el entrenamiento ya no es el algoritmo
  sobre el flujo completo que describe el enunciado (§4), ni se paraleliza igual en GPU.
- *Contar sin solapamiento:* la cuenta coincidiría con los merges reales, pero contar dejaría de ser
  un *map* independiente por posición.

## Consecuencias

- La pre-tokenización es una **aproximación** a la de Hugging Face (que usa la expresión regular de
  GPT-2), no una copia; el informe lo dice al comparar S6.
- Con conteo solapado, la cuenta de un par `(a,a)` en rachas sobreestima los merges reales. Es
  aceptable y está documentado.
