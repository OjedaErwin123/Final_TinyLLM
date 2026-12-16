"""Puntos de cruce CPU/GPU kernel por kernel (§6.2.1), a partir del CSV de bench_kernels.

Para cada kernel y d_model compara, tamaño por tamaño, la mejor CPU con la GPU:
  - CPU: cpu-mt si el kernel la tiene (lo reparte CpuMtEngine); si no, cpu-seq, que es lo que
    corre el motor CPU-mt para ese kernel.
  - GPU "compute": la mejor implementación (naive u opt) midiendo solo el kernel.
  - GPU "with_pcie": la que usa el motor, con las copias de las activaciones.

El cruce es el menor tamaño desde el cual la GPU gana en ese tamaño y en todos los más grandes;
así una inversión aislada por ruido no adelanta el cruce. Si gana en todos, el cruce es el primer
tamaño ("desde el primero"); si no gana en el más grande, no hay cruce.

    python python/crossover.py kernels.csv [--out cruces.md]
"""

import argparse
import csv
import sys
from collections import defaultdict


def load(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def series(rows):
    """{(kernel, d_model): {"cpu": {size: ms}, "cpu_label": str, "compute": {...}, "with_pcie": {...},
    "unit": str}}"""
    out = defaultdict(lambda: {"cpu-seq": {}, "cpu-mt": {}, "compute": {}, "with_pcie": {}})
    units = {}
    for r in rows:
        key = (r["kernel"], int(r["d_model"]))
        size, ms = int(r["size"]), float(r["median"])
        units[key] = r["size_unit"]
        s = out[key]
        if r["backend"] in ("cpu-seq", "cpu-mt"):
            s[r["backend"]][size] = ms
        elif r["timing"] == "compute":
            s["compute"][size] = min(ms, s["compute"].get(size, float("inf")))
        else:
            s["with_pcie"][size] = ms
    result = {}
    for key, s in out.items():
        cpu_label = "cpu-mt" if s["cpu-mt"] else "cpu-seq"
        result[key] = {"cpu": s[cpu_label], "cpu_label": cpu_label, "compute": s["compute"],
                       "with_pcie": s["with_pcie"], "unit": units[key]}
    return result


def crossover(cpu, gpu):
    """Menor tamaño desde el cual gpu < cpu en él y en todos los mayores; None si no hay."""
    sizes = sorted(set(cpu) & set(gpu))
    found = None
    for size in reversed(sizes):
        if gpu[size] < cpu[size]:
            found = size
        else:
            break
    return found


UNITS = {"rows": "filas", "bytes": "bytes"}


def describe(size, sizes, unit):
    unit = UNITS.get(unit, unit)
    if size is None:
        return f"no hay (CPU gana en {sizes[-1]} {unit})" if sizes else "—"
    if size == sizes[0]:
        return f"desde el primero ({size} {unit})"
    return f"{size} {unit}"


def table(data):
    lines = ["| Kernel | d_model | CPU | Cruce, solo kernel | Cruce, con PCIe | "
             "Más grande: CPU / GPU (ms) |",
             "|---|---:|---|---|---|---|"]
    for (kernel, d), s in sorted(data.items()):
        sizes = sorted(set(s["cpu"]) & (set(s["compute"]) | set(s["with_pcie"])))
        if not sizes:
            continue
        big = sizes[-1]
        gpu_big = s["compute"].get(big, s["with_pcie"].get(big))
        lines.append(
            f"| {kernel} | {d if d else '—'} | {s['cpu_label']} | "
            f"{describe(crossover(s['cpu'], s['compute']), sizes, s['unit']) if s['compute'] else '—'} | "
            f"{describe(crossover(s['cpu'], s['with_pcie']), sizes, s['unit'])} | "
            f"{big} {UNITS.get(s['unit'], s['unit'])}: {s['cpu'][big]:.4g} / {gpu_big:.4g} |")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("csv")
    p.add_argument("--out")
    a = p.parse_args(argv)
    text = table(series(load(a.csv)))
    print(text)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
