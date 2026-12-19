"""Arma el Markdown completo del informe (cuerpo + anexos) para pandoc (§6.8, #39).

  python python/build_report.py --out build/report/informe.md

El cuerpo es docs/report/report.md. Los anexos son los documentos del repositorio tal como están,
con sus títulos bajados un nivel (su # pasa a ##) y los enlaces a otros archivos convertidos en
texto (en el PDF no llevan a ningún lado); las imágenes apuntan a docs/report/fig. Lo compila
scripts/build_report.sh.
"""

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"

METADATA = """---
title: "TinyLLM: motor de inferencia y servidor en C++/CUDA"
subtitle: "Proyecto final — LIA-221 Computación concurrente, paralela y distribuida"
author: "Erwin Alejandro Ojeda Justiniano"
date: |
  Universidad Católica Boliviana «San Pablo», Santa Cruz\\
  Docente: Ing. Jose Jesus Cabrera Pantoja\\
  19 de diciembre de 2026
lang: es
secnumdepth: 2
---
"""

# (título del anexo, archivos en orden)
APPENDICES = [
    ("Log de experimentos (§6.4)",
     [f"experiments/EXP-{i:03d}.md" for i in range(1, 10)]),
    ("Registro de problemas y decisiones (§6.5)", ["journal.md"]),
    ("Mediciones completas", ["report/scoreboard.md", "report/mediciones.md", "report/perfil.md",
                              "report/correctitud.md", "models.md"]),
    ("Decisiones de diseño (ADR)",
     sorted(str(p.relative_to(DOCS)) for p in (DOCS / "adr").glob("0*.md"))),
    ("Comandos y datos crudos", ["report/anexo_comandos.md"]),
]

LINK = re.compile(r"(?<!!)\[([^\]]+)\]\((?!https?://)[^)]+\)")
IMAGE = re.compile(r"(!\[[^\]]*\]\()([^)]+)\)")


def demote(text, levels=1):
    """Baja un nivel cada título #, fuera de los bloques de código."""
    out, fenced = [], False
    for line in text.splitlines():
        if line.startswith("```"):
            fenced = not fenced
        if not fenced and re.match(r"#{1,5} ", line):
            line = "#" * levels + line
        out.append(line)
    return "\n".join(out)


def fix_paths(text, source):
    """Imágenes relativas al archivo de origen → relativas a docs/report; enlaces internos → texto."""
    def image(m):
        target = (source.parent / m.group(2)).resolve()
        try:
            return f"{m.group(1)}{target.relative_to(DOCS / 'report')})"
        except ValueError:
            return m.group(0)

    return LINK.sub(r"\1", IMAGE.sub(image, text))


def cells(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def table_widths(text):
    """En cada tabla, guiones del separador proporcionales al contenido de cada columna.

    pandoc reparte el ancho de una tabla ancha según los guiones del separador; con guiones
    iguales, una columna de texto largo queda tan angosta como una de números.
    """
    lines, out, i = text.splitlines(), [], 0
    while i < len(lines):
        line = lines[i]
        is_sep = (i > 0 and lines[i - 1].lstrip().startswith("|") and
                  re.fullmatch(r"\s*\|(\s*:?-+:?\s*\|)+\s*", line or ""))
        if not is_sep:
            out.append(line)
            i += 1
            continue
        j = i + 1
        while j < len(lines) and lines[j].lstrip().startswith("|"):
            j += 1
        rows = [cells(lines[i - 1])] + [cells(r) for r in lines[i + 1:j]]
        seps = cells(line)
        widths = [max((len(r[k]) for r in rows if k < len(r)), default=3) for k in range(len(seps))]
        new = []
        header = rows[0]
        for k, (sep, w) in enumerate(zip(seps, widths)):
            # Nunca más angosta que la palabra más larga del encabezado, para que no se pise.
            word = max((len(x) for x in header[k].split()), default=0) if k < len(header) else 0
            # Ni que parta una palabra de las celdas (EXP-001, 1 024 ms).
            longest = max((len(x) for r in rows[1:] if k < len(r) for x in r[k].split()), default=0)
            dashes = "-" * max(3, min(w, 40), word + 5, min(longest + 6, 24))
            new.append((":" if sep.startswith(":") else "") + dashes + (":" if sep.endswith(":") else ""))
        out.append("|" + "|".join(new) + "|")
        i += 1
    return "\n".join(out)


def keep_numbers(text):
    """«2 048» no se parte entre líneas: el espacio de miles pasa a ser no separable."""
    out, fenced = [], False
    for line in text.splitlines():
        if line.startswith("```"):
            fenced = not fenced
        out.append(line if fenced else re.sub(r"(?<=\d) (?=\d{3}(?!\d))", "\u00a0", line))
    return "\n".join(out)


def plain_fences(text):
    """Los bloques de código sin lenguaje pasan a `text`, para que el PDF parta las líneas largas."""
    out, fenced = [], False
    for line in text.splitlines():
        if line.startswith("```"):
            if not fenced and line.strip() == "```":
                line = "```text"
            fenced = not fenced
        out.append(line)
    return "\n".join(out)


def appendix(path):
    source = DOCS / path
    return demote(fix_paths(source.read_text(encoding="utf-8"), source))


def build():
    body = (DOCS / "report/report.md").read_text(encoding="utf-8")
    parts = [body, "\n\\clearpage\n\\appendix\n"]
    for title, files in APPENDICES:
        parts.append(f"\n# {title}\n")
        # Cada experimento del log empieza en una página nueva.
        brk = "\n\\clearpage\n" if title.startswith("Log de experimentos") else "\n"
        parts.extend((brk if i else "\n") + appendix(f) + "\n" for i, f in enumerate(files))
    return METADATA + keep_numbers(plain_fences(table_widths("\n".join(parts))))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build(), encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
