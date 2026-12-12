"""Limpia el texto de Project Gutenberg y escribe el corpus del proyecto (ADR-0005).

  python3 python/clean_corpus.py pg2000.txt data/corpus.txt

Pasos, en orden: BOM y saltos \\r\\n; solo el texto entre las marcas START/END de Gutenberg;
Unicode NFC; los cortes de línea dentro de un párrafo se unen con un espacio y los párrafos quedan
separados por un solo \\n; se recortan los espacios de los bordes y se colapsan los repetidos.

Imprime el SHA-256 del original y del resultado, y cuántos caracteres no ASCII hay por byte inicial
UTF-8, para comprobar la suposición de ADR-0004 (las letras con tilde empiezan con 0xC3).
"""

import argparse
import collections
import hashlib
import re
import sys
import unicodedata

START_MARK = re.compile(r"^\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG EBOOK.*$", re.IGNORECASE | re.MULTILINE)
END_MARK = re.compile(r"^\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG EBOOK.*$", re.IGNORECASE | re.MULTILINE)
SPACES = re.compile(r"[ \t]+")


def strip_gutenberg(text):
    start = START_MARK.search(text)
    end = END_MARK.search(text)
    if not start or not end or end.start() <= start.end():
        raise ValueError("no se encontraron las marcas START/END de Project Gutenberg")
    return text[start.end():end.start()]


def join_paragraphs(text):
    paragraphs = []
    current = []
    for line in text.split("\n"):
        line = SPACES.sub(" ", line).strip()
        if line:
            current.append(line)
        elif current:
            paragraphs.append(" ".join(current))
            current = []
    if current:
        paragraphs.append(" ".join(current))
    return "\n".join(paragraphs) + "\n"


def clean(raw):
    text = raw.lstrip("﻿").replace("\r\n", "\n").replace("\r", "\n")
    text = strip_gutenberg(text)
    text = unicodedata.normalize("NFC", text)
    return join_paragraphs(text)


def lead_byte_histogram(text):
    counts = collections.Counter()
    for ch in text:
        encoded = ch.encode("utf-8")
        if len(encoded) > 1:
            counts[encoded[0]] += 1
    return counts


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input")
    p.add_argument("output")
    args = p.parse_args(argv)

    raw_bytes = open(args.input, "rb").read()
    corpus = clean(raw_bytes.decode("utf-8"))
    out_bytes = corpus.encode("utf-8")
    with open(args.output, "wb") as f:
        f.write(out_bytes)

    print(f"original  {len(raw_bytes):>9} bytes  sha256 {hashlib.sha256(raw_bytes).hexdigest()}")
    print(f"corpus    {len(out_bytes):>9} bytes  sha256 {hashlib.sha256(out_bytes).hexdigest()}")
    print(f"párrafos  {corpus.count(chr(10)):>9}")
    print("caracteres no ASCII por byte inicial UTF-8:")
    for lead, n in sorted(lead_byte_histogram(corpus).items()):
        sample = "".join(sorted({c for c in corpus if c.encode("utf-8")[0] == lead and len(c.encode("utf-8")) > 1}))
        print(f"  0x{lead:02X}  {n:>8}  {sample[:40]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
