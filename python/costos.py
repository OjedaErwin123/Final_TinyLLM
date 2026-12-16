"""Trabajo mínimo de cada escenario: FLOP y bytes que no se pueden evitar, para el roofline.

    python python/costos.py --model scale_1024x12 --prefill 2048 --ms 16232.7
    python python/costos.py --model scale_1024x12 --decode 2048 --batch 16 --ms 140.0

Con --ms dice cuántos GFLOP/s o GB/s logró esa medición y qué fracción del pico de la T4 es.
Cuenta solo los lineales (pesos y un-embedding compartido) y la atención; LayerNorm, GELU y la
convolución son O(n·d) y no cambian el orden.
"""

import argparse
import json
from pathlib import Path

T4_FLOPS = 8.1e12  # FP32
T4_BYTES = 320e9


def linear_params(c):
    d = c["d_model"]
    return c["n_layers"] * (12 * d * d + (16 + c["conv_width"]) * d) + c["vocab_size"] * d


def attended(pos, window):
    """Cuántas posiciones mira la query en `pos` (incluida ella misma)."""
    return min(pos + 1, window) if window else pos + 1


def prefill(c, n):
    """FLOP del prefill de n tokens: 2 por peso y fila, más QKᵀ y AV con máscara causal."""
    d, layers = c["d_model"], c["n_layers"]
    attn = sum(attended(p, c["window"]) for p in range(n))
    return 2 * linear_params(c) * n + layers * 4 * d * attn


def decode_bytes(c, context, batch):
    """Bytes de un paso de decode con el caché en context-1: pesos una vez y K, V por fila."""
    d, layers = c["d_model"], c["n_layers"]
    kv = 2 * layers * attended(context - 1, c["window"]) * d * 4
    return 4 * linear_params(c) + batch * kv


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--prefill", type=int, help="tokens del prompt")
    ap.add_argument("--decode", type=int, help="contexto del paso de decode")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--ms", type=float, help="tiempo medido, para el rendimiento logrado")
    args = ap.parse_args()
    models = json.load(open(Path(__file__).resolve().parents[1] / "configs" / "models.json"))
    c = next(m["config"] for m in models["models"] if m["name"] == args.model)
    print(f"{args.model}: {linear_params(c) / 1e6:.1f} M parámetros en lineales")
    if args.prefill:
        f = prefill(c, args.prefill)
        print(f"prefill {args.prefill}: {f / 1e9:.1f} GFLOP; a pico {f / T4_FLOPS * 1e3:.2f} ms")
        if args.ms:
            got = f / (args.ms / 1e3)
            print(f"  logrado {got / 1e9:.1f} GFLOP/s = {100 * got / T4_FLOPS:.2f} % del pico")
    if args.decode:
        b = decode_bytes(c, args.decode, args.batch)
        print(f"decode ctx {args.decode} batch {args.batch}: {b / 1e6:.0f} MB; "
              f"a pico {b / T4_BYTES * 1e3:.2f} ms")
        if args.ms:
            got = b / (args.ms / 1e3)
            print(f"  logrado {got / 1e9:.1f} GB/s = {100 * got / T4_BYTES:.1f} % del pico")


if __name__ == "__main__":
    main()
