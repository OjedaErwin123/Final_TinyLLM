"""Arma el scoreboard (§6.3) a partir de los CSV de nuestros benchmarks y de bench_torch.py.

    python python/scoreboard.py --ours engine.csv attention.csv \
        --torch-gpu torch_cuda.csv --torch-cpu torch_cpu.csv --out docs/report/scoreboard.md

Escribe dos tablas:

1. El resumen de §6.3: por escenario y caso, nuestro mejor tiempo (y qué implementación lo dio),
   PyTorch en GPU eager y compilado, y Torch-GPU / nuestro (mayor que 1: nuestro motor es más
   rápido). Con tokens/s el cociente se invierte (nuestro / Torch), así sigue valiendo "mayor que 1
   gana el nuestro". En S6 la referencia son los HF tokenizers en CPU.
2. Todas las implementaciones: cada columna, una implementación (nuestros backends y PyTorch en
   CPU, en GPU eager y en GPU compilado); cada celda, la mediana y entre corchetes el mínimo y el
   máximo.

Solo usa la biblioteca estándar.
"""

import argparse
import csv
import re
from collections import OrderedDict

ORDER = ["S1", "S2", "S3", "S4", "S5", "S6", "S7"]
BASE_COLUMNS = ["cpu-seq (seq)", "cpu-mt (mt)", "gpu (naive)"]


def our_column(row):
    """Nombre de la columna de una fila nuestra; las variantes optimizadas llevan sus opciones."""
    options = row.get("options") or "-"  # los CSV anteriores al #30 no tienen la columna
    if options == "-":
        return f"{row['backend']} ({row['implementation']})"
    return f"{row['backend']} ({row['implementation']}: {options})"


def normalize_case(scenario, case):
    """El caso como lo escriben las dos herramientas. S6 describe el corpus distinto en cada una."""
    if scenario == "S6":
        return "768 merges, corpus completo"
    return re.sub(r"\s+", " ", case.strip())


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fmt(row):
    med, lo, hi = (float(row[k]) for k in ("median", "min", "max"))
    digits = 1 if med >= 100 else 2 if med >= 1 else 3
    return f"{med:.{digits}f} [{lo:.{digits}f}–{hi:.{digits}f}]"


def build(ours, torch_gpu, torch_cpu):
    """Devuelve (columnas, filas). filas: {(escenario, caso): {columna: texto}} y la unidad."""
    table = OrderedDict()
    units = {}

    def put(scenario, case, column, row):
        key = (scenario, normalize_case(scenario, case))
        table.setdefault(key, {})[column] = fmt(row)
        units[key] = row["unit"]

    ours_order = []
    for row in ours:
        column = our_column(row)
        if column not in ours_order:
            ours_order.append(column)
        put(row["scenario"], row["case"], column, row)
    # S6 de PyTorch son los HF tokenizers en CPU, sin importar el --device de la corrida.
    for device, rows in (("cpu", torch_cpu), ("gpu", torch_gpu)):
        for row in rows:
            column = "HF tokenizers (cpu)" if row["scenario"] == "S6" else f"torch {device} ({row['mode']})"
            put(row["scenario"], row["case"], column, row)

    present = {c for cells in table.values() for c in cells}
    # Primero las líneas base, después nuestras variantes en el orden en que se midieron y al
    # final PyTorch.
    columns = [c for c in BASE_COLUMNS if c in present]
    columns += [c for c in ours_order if c not in columns]
    columns += sorted(c for c in present if c not in columns)
    keys = sorted(table, key=lambda k: (ORDER.index(k[0]) if k[0] in ORDER else 99, list(table).index(k)))
    rows = [(k, units[k], table[k]) for k in keys]
    return columns, rows


def markdown(columns, rows):
    head = "| Escenario | Caso | Unidad | " + " | ".join(columns) + " |"
    sep = "|---|---|---|" + "---:|" * len(columns)
    lines = [head, sep]
    for (scenario, case), unit, cells in rows:
        lines.append(f"| {scenario} | {case} | {unit} | " + " | ".join(cells.get(c, "—") for c in columns) + " |")
    return "\n".join(lines) + "\n"


def higher_is_better(unit):
    return unit.endswith("/s")


def summary(ours, torch_gpu, torch_cpu):
    """Filas del resumen de §6.3: (escenario, caso, unidad, mejor, columna del mejor, eager,
    compilado, cociente). Los valores que faltan son None."""
    best = OrderedDict()
    for row in ours:
        key = (row["scenario"], normalize_case(row["scenario"], row["case"]))
        value = float(row["median"])
        better = higher_is_better(row["unit"])
        if key not in best or (value > best[key][0] if better else value < best[key][0]):
            best[key] = (value, our_column(row), row["unit"])
    ref = {}
    for row in torch_gpu + torch_cpu:
        key = (row["scenario"], normalize_case(row["scenario"], row["case"]))
        mode = row["mode"]
        if row["scenario"] == "S6":
            ref.setdefault(key, {})["eager"] = float(row["median"])  # HF tokenizers, CPU
        elif row in torch_gpu and mode in ("eager", "compiled"):
            ref.setdefault(key, {})[mode] = float(row["median"])
    out = []
    for key in sorted(best, key=lambda k: (ORDER.index(k[0]) if k[0] in ORDER else 99,
                                           list(best).index(k))):
        value, column, unit = best[key]
        eager = ref.get(key, {}).get("eager")
        compiled = ref.get(key, {}).get("compiled")
        ratio = None
        if eager is not None and value > 0:
            ratio = value / eager if higher_is_better(unit) else eager / value
        out.append((key[0], key[1], unit, value, column, eager, compiled, ratio))
    return out


def summary_markdown(rows):
    def num(v):
        if v is None:
            return "—"
        return f"{v:.1f}" if v >= 100 else f"{v:.2f}" if v >= 1 else f"{v:.3f}"

    lines = ["| Escenario | Caso | Unidad | Nuestro mejor | Implementación | Torch-GPU | "
             "Torch compilado | Torch-GPU / nuestro |",
             "|---|---|---|---:|---|---:|---:|---:|"]
    for scenario, case, unit, value, column, eager, compiled, ratio in rows:
        ref = num(eager) + (" (HF, CPU)" if scenario == "S6" and eager is not None else "")
        lines.append(f"| {scenario} | {case} | {unit} | {num(value)} | {column} | {ref} | "
                     f"{num(compiled)} | {'—' if ratio is None else f'{ratio:.2f}×'} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ours", nargs="+", default=[], help="CSV de bench_engine y bench_attention")
    ap.add_argument("--torch-gpu", nargs="*", default=[], help="CSV de bench_torch.py en cuda")
    ap.add_argument("--torch-cpu", nargs="*", default=[], help="CSV de bench_torch.py en cpu")
    ap.add_argument("--out", help="archivo Markdown; si falta, se imprime")
    args = ap.parse_args()
    load = lambda paths: [r for p in paths for r in read_rows(p)]  # noqa: E731
    ours, tgpu, tcpu = load(args.ours), load(args.torch_gpu), load(args.torch_cpu)
    columns, rows = build(ours, tgpu, tcpu)
    text = ("## Resumen (§6.3)\n\n" + summary_markdown(summary(ours, tgpu, tcpu))
            + "\n## Todas las implementaciones\n\n" + markdown(columns, rows))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
    print(text)


if __name__ == "__main__":
    main()
