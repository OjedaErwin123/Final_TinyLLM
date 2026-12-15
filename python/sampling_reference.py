"""Referencia en Python de la distribución filtrada del sampling (issue #19, ADR-0009).

Escribe tests/data/sampling_fixtures.json: logits de prueba y, para cada combinación de parámetros,
los tokens que sobreviven (en el orden de la CDF) con sus probabilidades renormalizadas. El test de
C++ compara el sampler contra este archivo.

La regla de top-p sigue, operación por operación, a bench_torch.sample_top_p:
    probs = softmax(logits); sorted, order = sort(probs, descending)
    cumulative = cumsum(sorted); keep = cumulative - sorted < TOP_P
Solo usa la biblioteca estándar (corre en el CI). Con --check-torch, en un entorno con torch
(Colab), además compara contra bench_torch.sample_top_p real, sorteando muchas veces.

    python python/sampling_reference.py --out tests/data/sampling_fixtures.json
    python python/sampling_reference.py --check-torch
"""

import argparse
import itertools
import json
import math
import random
import struct

# Distancia mínima entre (acumulada − p) y P. Lejos del borde, calcular en float64 (aquí) o en
# float32 (C++, torch) decide lo mismo. Los casos que no la cumplen se regeneran con otra semilla.
MARGIN = 1e-4

CASES = [
    # nombre, n, temperatura, top_k, top_p
    ("bench_torch", 1024, 1.0, 0, 0.9),
    ("temperatura_y_top_k", 256, 0.7, 40, 1.0),
    ("cadena_completa", 256, 1.3, 100, 0.8),
    ("top_p_chico", 64, 1.0, 0, 0.05),
    ("sin_filtros", 64, 1.0, 0, 1.0),
]


def to_float32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def filtered_distribution(logits, temperature=1.0, top_k=0, top_p=1.0):
    """Lista de (id, probabilidad) en el orden de la CDF: logit mayor primero, empate por menor ID."""
    order = sorted(range(len(logits)), key=lambda i: (-logits[i], i))
    if top_k > 0:
        order = order[:top_k]
    scaled = [logits[i] / temperature for i in order]
    m = scaled[0]
    exps = [math.exp(s - m) for s in scaled]
    total = sum(exps)
    probs = [e / total for e in exps]
    if top_p < 1.0:
        cumulative = list(itertools.accumulate(probs))
        keep = [c - p < top_p for c, p in zip(cumulative, probs)]
        order = [i for i, k in zip(order, keep) if k]
        probs = [p for p, k in zip(probs, keep) if k]
    total = sum(probs)
    return [(i, p / total) for i, p in zip(order, probs)]


def min_distance_to_threshold(logits, temperature, top_k, top_p):
    if top_p >= 1.0:
        return math.inf
    order = sorted(range(len(logits)), key=lambda i: (-logits[i], i))[: top_k or None]
    scaled = [logits[i] / temperature for i in order]
    exps = [math.exp(s - scaled[0]) for s in scaled]
    probs = [e / sum(exps) for e in exps]
    before = [c - p for c, p in zip(itertools.accumulate(probs), probs)]
    return min(abs(b - top_p) for b in before)


def build_fixtures():
    cases = []
    for name, n, temperature, top_k, top_p in CASES:
        seed = 0
        while True:
            rng = random.Random(f"{name}-{seed}")
            logits = [to_float32(rng.gauss(0.0, 2.5)) for _ in range(n)]
            if min_distance_to_threshold(logits, temperature, top_k, top_p) > MARGIN:
                break
            seed += 1
        dist = filtered_distribution(logits, temperature, top_k, top_p)
        cases.append({
            "name": name, "temperature": temperature, "top_k": top_k, "top_p": top_p,
            "logits": logits, "ids": [i for i, _ in dist], "probs": [p for _, p in dist],
        })
    return {"description": "generado por python/sampling_reference.py", "cases": cases}


def check_torch(draws=20000):
    import sys
    from pathlib import Path

    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]
                           / "third_party/lia-221-2026/final_project/reference"))
    import bench_torch  # noqa: E402

    case = build_fixtures()["cases"][0]  # "bench_torch": temperatura 1, sin top-k, P = 0,9
    assert case["top_p"] == bench_torch.TOP_P
    logits = torch.tensor(case["logits"], dtype=torch.float32)
    gen = torch.Generator().manual_seed(0)
    counts = {}
    for _ in range(draws):
        token = int(bench_torch.sample_top_p(logits, gen))
        counts[token] = counts.get(token, 0) + 1
    expected = dict(zip(case["ids"], case["probs"]))
    outside = set(counts) - set(expected)
    worst = max(abs(counts.get(i, 0) / draws - p) / math.sqrt(p * (1 - p) / draws)
                for i, p in expected.items() if p < 1)
    print(f"sorteos: {draws}; tokens permitidos: {len(expected)}; "
          f"sorteados fuera del conjunto: {len(outside)}; peor desvío: {worst:.2f} sigma")
    assert not outside, f"bench_torch sorteó tokens que la referencia filtra: {sorted(outside)}"
    assert worst < 5, "alguna frecuencia se aleja más de 5 sigma de su probabilidad"
    print("OK: la referencia coincide con bench_torch.sample_top_p")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", help="archivo JSON de salida")
    ap.add_argument("--check-torch", action="store_true", help="comparar con bench_torch")
    args = ap.parse_args()
    if args.check_torch:
        check_torch()
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(build_fixtures(), f, indent=1)
            f.write("\n")
    if not (args.out or args.check_torch):
        ap.error("indica --out o --check-torch")


if __name__ == "__main__":
    main()
