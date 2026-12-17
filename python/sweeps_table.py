"""Tablas de los barridos de §6.2 (CSV de bench_sweeps), una por escenario.

Filas: modelo y caso, en el orden del CSV. Columnas: cada variante (backend, implementación y
opciones). Cada celda: mediana [mínimo–máximo]; con una sola corrida, solo el valor.

    python python/sweeps_table.py sweeps.csv [otro.csv ...] [--out tablas.md]
"""

import argparse
import csv
import sys
from collections import OrderedDict


def load(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def variant(r):
    if r["backend"] == "-":
        return "calculado"
    label = f"{r['backend']} ({r['implementation']})"
    if r["backend"] == "gpu" and r["options"] not in ("", "-"):
        if r["implementation"] == "naive":
            return label
        # El sampler del servidor (EXP-009) es otra columna: si no, una fila pisa a la otra.
        return "gpu (opt, sampler gpu)" if "sampler=gpu" in r["options"].split(",") else "gpu (opt)"
    return label


def cell(r):
    med, lo, hi = float(r["median"]), float(r["min"]), float(r["max"])
    text = f"{med:.4g}"
    if int(r["runs"]) > 1:
        text += f" [{lo:.4g}–{hi:.4g}]"
    if int(r["runs"]) != 10 and r["backend"] != "-":
        text += f" ({r['runs']})"
    return text


def tables(rows):
    by_scenario = OrderedDict()
    for r in rows:
        by_scenario.setdefault(r["scenario"], []).append(r)
    out = []
    for scenario, rs in by_scenario.items():
        columns = list(OrderedDict.fromkeys(variant(r) for r in rs))
        lines = OrderedDict()
        for r in rs:
            key = (r["model"], r["case"], r["unit"])
            lines.setdefault(key, {})[variant(r)] = cell(r)
        out.append(f"### {scenario}\n")
        out.append("| Modelo | Caso | Unidad | " + " | ".join(columns) + " |")
        out.append("|---|---|---|" + "---:|" * len(columns))
        for (model, case, unit), cells in lines.items():
            out.append(f"| {model} | {case} | {unit} | "
                       + " | ".join(cells.get(c, "—") for c in columns) + " |")
        out.append("")
    return "\n".join(out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("csv", nargs="+")
    p.add_argument("--out")
    a = p.parse_args(argv)
    text = tables([r for path in a.csv for r in load(path)])
    print(text)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
