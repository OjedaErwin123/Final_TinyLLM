"""Roofline de la T4 para los kernels principales del motor (§6.7, pregunta 1; #39).

  python python/roofline.py docs/report/data/s62_kernels.csv [--out docs/report/data/roofline.csv]

Para cada kernel en el prefill (2 048 filas) y en el decode (1 fila) de d_model 1024 toma el mejor
tiempo de GPU de bench_kernels (solo el kernel) y lo cruza con sus FLOP y sus bytes mínimos de
DRAM. Dice qué techo lo limita (memoria si la intensidad está bajo el codo de 25 FLOP/byte) y qué
fracción de ese techo logra.
"""

import argparse
import csv
import sys

T4_FLOPS, T4_BYTES = 8.1e12, 320e9
KERNELS = ("linear_qkv", "linear_fc1", "linear_fc2", "linear_logits", "attention", "layernorm")


def kernel_cost(kernel, n, d, vocab=1024):
    """(FLOP, bytes mínimos de DRAM) de un kernel con n filas y d_model d.

    Lineal: 2·n·in·out FLOP; lee los pesos, la entrada y escribe la salida una vez. Atención: la
    de un prefill causal de n tokens, Q·Kᵀ y P·V sobre la mitad de la matriz (2·n²·d FLOP); lee Q,
    K y V y escribe la salida. Layer norm: ~8 FLOP por elemento; lee y escribe la fila y lee γ, β.
    """
    shapes = {"linear_qkv": (d, 3 * d), "linear_proj": (d, d), "linear_fc1": (d, 4 * d),
              "linear_fc2": (4 * d, d), "linear_logits": (d, vocab)}
    if kernel in shapes:
        i, o = shapes[kernel]
        return 2 * n * i * o, 4 * (i * o + n * i + n * o)
    if kernel == "attention":
        return 2 * n * n * d, 4 * 4 * n * d
    if kernel == "layernorm":
        return 8 * n * d, 4 * (2 * n * d + 2 * d)
    raise KeyError(kernel)


def points(rows, d=1024, phases=((2048, "prefill"), (1, "decode"))):
    """[dict] con kernel, fase, filas, ms, FLOP, bytes, intensidad, GFLOP/s, techo y % del techo."""
    best = {}
    for r in rows:
        if r["backend"] != "gpu" or r["timing"] != "compute" or r["d_model"] != str(d):
            continue
        key = (r["kernel"], int(r["size"]))
        best[key] = min(float(r["median"]), best.get(key, float("inf")))
    out = []
    for kernel in KERNELS:
        for n, phase in phases:
            if (kernel, n) not in best or (kernel == "attention" and n == 1):
                continue
            flops, nbytes = kernel_cost(kernel, n, d)
            ms = best[(kernel, n)]
            ai = flops / nbytes
            achieved = flops / (ms / 1e3)
            roof = min(T4_FLOPS, ai * T4_BYTES)
            out.append({"kernel": kernel, "phase": phase, "rows": n, "ms": ms, "flop": flops,
                        "bytes": nbytes, "intensity": ai, "gflops": achieved / 1e9,
                        "bound": "memoria" if ai * T4_BYTES < T4_FLOPS else "cómputo",
                        "pct_of_roof": 100 * achieved / roof})
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("kernels_csv")
    p.add_argument("--out")
    a = p.parse_args(argv)
    with open(a.kernels_csv, newline="", encoding="utf-8") as f:
        pts = points(list(csv.DictReader(f)))
    fields = ["kernel", "phase", "rows", "ms", "flop", "bytes", "intensity", "gflops", "bound",
              "pct_of_roof"]
    print("| Kernel | Fase | ms | FLOP/byte | GFLOP/s | Techo | % del techo |")
    print("|---|---|---:|---:|---:|---|---:|")
    for q in pts:
        print(f"| {q['kernel']} | {q['phase']} | {q['ms']:.4g} | {q['intensity']:.3g} | "
              f"{q['gflops']:.4g} | {q['bound']} | {q['pct_of_roof']:.0f} |")
    if a.out:
        with open(a.out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for q in pts:
                w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in q.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
