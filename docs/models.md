# Modelos del proyecto

La fuente de verdad es [`configs/models.json`](../configs/models.json): configuración, carpeta en Drive,
longitudes de los prompts de referencia y hashes. Este documento explica **por qué** existe cada modelo.
Los archivos pesados (`weights.bin`, `model.pt`, `reference.json`) no van en git: están en
`MyDrive/TinyLLM/export/<nombre>` y se regeneran con `notebooks/02_exportar_escala.ipynb` (issue #13).

## Catálogo

| # | Nombre | d_model × capas | Cabezas | Contexto | Ventana | Parámetros | `weights.bin` | Para qué |
|---|---|---|---|---|---|---|---|---|
| — | `trained` | 256 × 6 | 4 | 256 | — | 5,08 M | 20,3 MB | Golden tests, S1, S5, S7 y la demo (EXP-002/003) |
| C1 | `scale_1024x12` | 1024 × 12 | 16 | 2048 | — | 154,39 M | 617,6 MB | S2, S3 y S4; prefill y decode del modelo más grande |
| C2 | `scale_512x12` | 512 × 12 | 8 | 2048 | — | 39,45 M | 157,8 MB | Barrido de tamaño (d_model) |
| C3 | `scale_768x12` | 768 × 12 | 12 | 2048 | — | 87,48 M | 349,9 MB | Barrido de tamaño (d_model) |
| C4 | `scale_1024x6` | 1024 × 6 | 16 | 2048 | — | 78,77 M | 315,1 MB | Efecto de la cantidad de capas |
| C5 | `scale_1024x12_w128` | 1024 × 12 | 16 | 2048 | 128 | 154,39 M | 617,6 MB | Decode con ventana, contra C1 |
| C6 | `test_256x2_w100` | 256 × 2 | 4 | 512 | 100 | 1,98 M | 7,9 MB | Golden tests de la ventana deslizante |
| C7 | `scale_1024x12_w512` | 1024 × 12 | 16 | 2048 | 512 | 154,39 M | 617,6 MB | Decode con ventana 512 |

Todos tienen vocabulario 1024 y convolución de ancho 4. C1–C7 usan pesos aleatorios (`export.py --random
--seed 0`). Por capa hay 12·d² + 20·d parámetros; `weights.bin` ocupa 36 bytes de encabezado más 4 bytes
por parámetro. El notebook comprueba ambas cosas.

## Decisiones

1. **No se exporta la grilla completa.** El enunciado define un espacio (d_model 512/768/1024, 6 y 12 capas,
   contexto de 512 a 2048, ventana off/128/512) de 54 combinaciones. Se exportan las que alguna medición
   necesita.
2. **Dimensión de cabeza fija en 64** (cabezas = d_model / 64), como en el modelo entrenado. Al cambiar d_model
   crece la cantidad de cabezas y no el costo por cabeza; si no, el barrido de tamaño mezclaría dos efectos.
3. **Contexto 2048 en todos los modelos de escala.** El contexto solo fija el techo del KV cache: el decode en
   función de la posición se mide dentro de un mismo modelo, variando la posición.
4. **Ventanas como modelos exportados (C5, C7), no como parámetro del motor.** El motor lee la ventana del
   encabezado: una sola fuente de verdad y sin código para reemplazarla. Además PyTorch da la referencia de
   cada una. Con off, 128 y 512 se ve que el punto donde el costo del decode deja de crecer se mueve con w,
   porque la atención en la posición t lee min(t + 1, w) claves.
5. **C1, C5 y C7 tienen los mismos pesos.** Misma semilla y mismas formas: solo cambia el entero `window` del
   encabezado. El notebook lo verifica y comprueba que los logits son idénticos a C1 cuando el prompt cabe en
   la ventana, y distintos cuando no.
6. **C6 existe porque el modelo entrenado no tiene ventana y C5 es demasiado grande para un test.**
   - w = 100 no es múltiplo de 8, 16 ni 32. Con w = 128, el borde de la ventana siempre caería en el borde de
     un tile del kernel optimizado, y un error al enmascarar un tile a medias pasaría los tests.
   - Prompts de longitud 1, 8, 32, 99, 100, 101, 333 y 512: con 100 la última posición todavía ve todas las
     claves, con 101 la ventana recorta por primera vez, y 333 cae en mitad de cualquier tile.
   - Los tokens greedy de los prompts de 99 en adelante prueban el decode con ventana: 50 por prompt, salvo el
     de 512, que llena el contexto y genera 1.

## Reproducibilidad

- `weights.bin` sale del generador aleatorio de torch con semilla 0: se reproduce con la misma versión de
  torch (la de Colab). Entre versiones no está garantizado.
- `reference.json` contiene logits calculados en CPU. Las sumas en coma flotante no son asociativas y su orden
  depende de la librería y del procesador, así que otra CPU puede dar otros bits. Su hash identifica el
  archivo que usan los tests, no un resultado matemático. La comparación con el motor usa la tolerancia de
  ADR-0006.
