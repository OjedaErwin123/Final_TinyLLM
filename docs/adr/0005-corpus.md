# ADR-0005 — Corpus: fuente, limpieza y split

- **Estado:** Aceptado (2026-12-12)

## Decisión

- **Fuente:** *Don Quijote*, Project Gutenberg #2000 (`pg2000.txt`, UTF-8), dominio público.
- **Limpieza** (`python/clean_corpus.py`), en este orden:
  1. quitar el BOM y normalizar saltos `\r\n` → `\n`;
  2. conservar solo el texto entre las marcas `*** START OF ...` y `*** END OF ...` de Gutenberg;
  3. normalizar Unicode a **NFC**, para que `á` sea siempre un solo carácter (`0xC3 0xA1`), como
     supone la pre-tokenización (ADR-0004);
  4. **unir los cortes de línea duros**: dentro de un párrafo, las líneas se unen con un espacio;
     los párrafos (separados por una o más líneas en blanco) quedan separados por **un** `\n`;
  5. recortar espacios al inicio y al final de cada línea, y colapsar espacios repetidos en uno.
- **Se versiona el corpus limpio** (`data/corpus.txt`, ~2 MB) junto con el script y el SHA-256 del
  archivo original. Así Colab no necesita acceso a Gutenberg y el corpus no cambia sin que se note.
- **Split:** se codifica el corpus completo y el **10 % final de los tokens** es validación
  (`data/val.bin`); el resto es `data/train.bin`, en `uint16` little-endian como pide `train.py`.
- **Los merges se aprenden sobre el corpus completo**, como pide S6 ("learning 768 merges on the
  whole corpus").

## Por qué

- Sin unir los cortes de línea, el modelo gastaría capacidad en aprender un `\n` cada ~70
  caracteres, que no es propiedad del texto sino de cómo Gutenberg lo formatea.
- Un split por posición (no al azar) evita que ventanas de entrenamiento y de validación se solapen.

## Consecuencias

- Aprender los merges con el 10 % de validación incluido filtra estadística de la validación al
  tokenizer, no al modelo. Su efecto en la pérdida de validación es despreciable frente a la
  alternativa de tener dos listas de merges (una para S6 y otra para el modelo). Queda declarado.
