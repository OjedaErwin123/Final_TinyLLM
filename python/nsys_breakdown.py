"""Reparto del tiempo de la GPU dentro de un rango NVTX, desde un perfil de nsys (§6.6, #38).

  nsys export --type sqlite -o perfil perfil.nsys-rep
  python nsys_breakdown.py perfil.sqlite --range decode [--within batch] [--top 10] [--md salida.md]

La ventana es la unión de todas las apariciones del rango pedido (por ejemplo, los 16 rangos
"request" de un batch, que se solapan, cuentan una sola vez). Dentro de la ventana, sobre la línea
de tiempo de la GPU:

  kernels  tiempo con al menos un kernel corriendo;
  copias   tiempo con una copia o un memset y ningún kernel;
  huecos   el resto: la GPU sin nada que hacer.

Además: los kernels que más tiempo ocupan y el tiempo (de CPU) de los rangos NVTX que caen dentro
de la ventana (tokenize, prefill, decode, sample...), sumado por nombre.
"""

import argparse
import sqlite3
import statistics
import sys
from collections import defaultdict

PUSH_POP, START_END = 59, 60  # eventType de NVTX_EVENTS para rangos


def tables(conn):
    return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def read_ranges(conn):
    """[(nombre, inicio, fin)] de todos los rangos NVTX cerrados, en ns."""
    if "NVTX_EVENTS" not in tables(conn):
        return []
    has_strings = "StringIds" in tables(conn)
    name = ("COALESCE(e.text, s.value)" if has_strings else "e.text")
    join = "LEFT JOIN StringIds s ON s.id = e.textId" if has_strings else ""
    rows = conn.execute(f"SELECT {name}, e.start, e.end FROM NVTX_EVENTS e {join} "
                        f"WHERE e.eventType IN ({PUSH_POP}, {START_END}) AND e.end IS NOT NULL")
    return [(n, s, e) for n, s, e in rows if n is not None]


def read_kernels(conn):
    """[(inicio, fin, nombre)] de los kernels; el nombre corto si está."""
    if "CUPTI_ACTIVITY_KIND_KERNEL" not in tables(conn):
        return []
    cols = {r[1] for r in conn.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")}
    key = "shortName" if "shortName" in cols else "demangledName"
    return list(conn.execute(f"SELECT k.start, k.end, s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k "
                             f"LEFT JOIN StringIds s ON s.id = k.{key}"))


def read_copies(conn):
    """[(inicio, fin, bytes)] de las copias y los memset."""
    out = []
    for table in ("CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"):
        if table in tables(conn):
            out += list(conn.execute(f"SELECT start, end, bytes FROM {table}"))
    return out


def merge(intervals):
    """Une intervalos [inicio, fin) que se solapan o se tocan; devuelve la lista ordenada."""
    out = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def clip(intervals, windows):
    """Partes de los intervalos que caen dentro de alguna ventana (ventanas ya unidas)."""
    out = []
    for s, e in intervals:
        for ws, we in windows:
            lo, hi = max(s, ws), min(e, we)
            if lo < hi:
                out.append((lo, hi))
    return out


def length(intervals):
    return sum(e - s for s, e in merge(intervals))


def breakdown(windows, kernels, copies):
    """Tiempos en ns dentro de las ventanas: ventana, kernels, copias sin kernel y huecos."""
    windows = merge(windows)
    k = clip([(s, e) for s, e, _ in kernels], windows)
    c = clip([(s, e) for s, e, _ in copies], windows)
    total = length(windows)
    busy_k = length(k)
    busy = length(k + c)
    return {"window": total, "kernels": busy_k, "copies": busy - busy_k, "idle": total - busy,
            "n_kernels": sum(1 for s, e, _ in kernels if clip([(s, e)], windows)),
            "n_copies": sum(1 for s, e, _ in copies if clip([(s, e)], windows)),
            "copy_bytes": sum(b or 0 for s, e, b in copies if clip([(s, e)], windows))}


def top_kernels(windows, kernels, top):
    """[(nombre, llamadas, ns)] de los kernels con más tiempo dentro de las ventanas."""
    windows = merge(windows)
    per = defaultdict(lambda: [0, 0])
    for s, e, name in kernels:
        inside = length(clip([(s, e)], windows))
        if inside:
            per[name or "?"][0] += 1
            per[name or "?"][1] += inside
    rows = sorted(((n, c, t) for n, (c, t) in per.items()), key=lambda r: -r[2])
    return rows[:top]


def nested_ranges(windows, ranges, exclude):
    """{nombre: [duraciones ns]} de los rangos enteros dentro de alguna ventana."""
    windows = merge(windows)
    per = defaultdict(list)
    for name, s, e in ranges:
        if name != exclude and any(ws <= s and e <= we for ws, we in windows):
            per[name].append(e - s)
    return dict(per)


def inside(windows, outer):
    """Las ventanas que caen enteras dentro de alguna de `outer`."""
    return [(s, e) for s, e in windows if any(os_ <= s and e <= oe for os_, oe in outer)]


def report(path, range_name, top, within=None):
    conn = sqlite3.connect(path)
    ranges = read_ranges(conn)
    windows = [(s, e) for n, s, e in ranges if n == range_name]
    if within:
        windows = inside(windows, [(s, e) for n, s, e in ranges if n == within])
    if not windows:
        names = sorted({n for n, _, _ in ranges})
        where = f" dentro de '{within}'" if within else ""
        raise SystemExit(f"{path}: no hay rangos '{range_name}'{where}; hay: "
                         f"{', '.join(names) or 'ninguno'}")
    kernels = read_kernels(conn)
    b = breakdown(windows, kernels, read_copies(conn))
    ms = lambda ns: ns / 1e6  # noqa: E731
    pct = lambda ns: 100.0 * ns / b["window"] if b["window"] else 0.0  # noqa: E731
    where = f" dentro de `{within}`" if within else ""
    lines = [f"### `{path.split('/')[-1]}` — rango `{range_name}`{where} "
             f"({len(windows)} apariciones, {ms(b['window']):.2f} ms)", "",
             "| GPU | ms | % de la ventana |", "|---|---:|---:|"]
    for label, key in (("kernels", "kernels"), ("copias (sin kernel)", "copies"),
                       ("huecos", "idle")):
        lines.append(f"| {label} | {ms(b[key]):.2f} | {pct(b[key]):.1f} |")
    lines += ["", f"{b['n_kernels']} kernels, {b['n_copies']} copias o memset "
                  f"({b['copy_bytes'] / 1e6:.2f} MB).", ""]
    nested = nested_ranges(windows, ranges, range_name)
    if nested:
        lines += ["| Rango NVTX (CPU) | apariciones | total ms | mediana ms |", "|---|---:|---:|---:|"]
        for name, d in sorted(nested.items(), key=lambda kv: -sum(kv[1])):
            lines.append(f"| `{name}` | {len(d)} | {ms(sum(d)):.2f} | {ms(statistics.median(d)):.3f} |")
        lines.append("")
    rows = top_kernels(windows, kernels, top)
    if rows:
        lines += ["| Kernel | llamadas | ms | % de los kernels |", "|---|---:|---:|---:|"]
        for name, count, ns in rows:
            share = 100.0 * ns / b["kernels"] if b["kernels"] else 0.0
            lines.append(f"| `{name}` | {count} | {ms(ns):.2f} | {share:.1f} |")
        lines.append("")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("sqlite", nargs="+", help="perfiles exportados con nsys export --type sqlite")
    p.add_argument("--range", required=True, help="nombre del rango NVTX que define la ventana")
    p.add_argument("--within", help="solo las apariciones que caen dentro de este otro rango "
                                    "(por ejemplo, los decode del batch y no los del calentamiento)")
    p.add_argument("--top", type=int, default=10, help="cuántos kernels listar")
    p.add_argument("--md", help="además, escribir el resultado en este archivo")
    args = p.parse_args(argv)
    text = "\n".join(report(path, args.range, args.top, args.within) for path in args.sqlite)
    print(text)
    if args.md:
        with open(args.md, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
