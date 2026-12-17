"""Recorta una ventana de la línea de tiempo de nsys a un CSV chico, para dibujarla (§6.6, #39).

  python nsys_timeline.py perfil.sqlite --anchor decode [--within batch] [--nth 10] \\
      [--span-ms 6] --out timeline.csv

La ventana empieza donde empieza la aparición número --nth (desde 0) del rango NVTX --anchor (con
--within, contando solo las que caen dentro de ese otro rango) y dura --span-ms. El CSV tiene una
fila por intervalo que se cruza con la ventana, recortado a ella y en ms desde su inicio:

  lane,label,start_ms,end_ms
  nvtx,decode,0.000,1.036       rangos NVTX (CPU), de cualquier hilo
  kernel,gemvKernel,0.021,0.030 kernels (GPU)
  copy,memcpy,1.010,1.012       copias y memset (GPU)

Así la figura del informe se rehace desde el repositorio, sin los .sqlite de cientos de MB.
"""

import argparse
import csv
import sqlite3
import sys

import nsys_breakdown as nb


def window(ranges, anchor, nth, span_ns, within=None):
    """(inicio, fin) en ns de la ventana; SystemExit si no hay esa aparición."""
    starts = sorted((s, e) for n, s, e in ranges if n == anchor)
    if within:
        starts = nb.inside(starts, [(s, e) for n, s, e in ranges if n == within])
    if nth >= len(starts):
        raise SystemExit(f"hay {len(starts)} rangos '{anchor}'; se pidió el número {nth}")
    t0 = starts[nth][0]
    return t0, t0 + span_ns


def clipped(intervals, lo, hi):
    """[(label, inicio, fin)] recortados a [lo, hi), en ms desde lo."""
    out = []
    for label, s, e in intervals:
        a, b = max(s, lo), min(e, hi)
        if a < b:
            out.append((label, (a - lo) / 1e6, (b - lo) / 1e6))
    return out


def extract(path, anchor, nth, span_ms, within=None):
    conn = sqlite3.connect(path)
    ranges = nb.read_ranges(conn)
    lo, hi = window(ranges, anchor, nth, span_ms * 1e6, within)
    rows = [("nvtx",) + r for r in clipped([(n, s, e) for n, s, e in ranges], lo, hi)]
    rows += [("kernel",) + r for r in clipped([(n or "?", s, e) for s, e, n in nb.read_kernels(conn)],
                                              lo, hi)]
    rows += [("copy",) + r for r in clipped([("memcpy", s, e) for s, e, _ in nb.read_copies(conn)],
                                            lo, hi)]
    return sorted(rows, key=lambda r: (r[0], r[2]))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("sqlite")
    p.add_argument("--anchor", required=True, help="rango NVTX donde empieza la ventana")
    p.add_argument("--within", help="contar solo los --anchor dentro de este rango")
    p.add_argument("--nth", type=int, default=0, help="qué aparición del ancla (desde 0)")
    p.add_argument("--span-ms", type=float, default=5.0, help="duración de la ventana")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    rows = extract(a.sqlite, a.anchor, a.nth, a.span_ms, a.within)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["lane", "label", "start_ms", "end_ms"])
        for lane, label, s, e in rows:
            w.writerow([lane, label, f"{s:.4f}", f"{e:.4f}"])
    print(f"{a.out}: {len(rows)} intervalos en {a.span_ms} ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
