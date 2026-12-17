"""S1 de PyTorch con rangos NVTX, para ver su línea de tiempo en nsys junto a la nuestra (#38).

  nsys profile --trace cuda,nvtx,osrt -o torch_s1 \\
      python profile_torch.py --ref <reference/> --trained model.pt [--context 32] [--steps 30]

Repite el paso de S1 de bench_torch.py (decode de un token y top-p 0,9 con el caché en la posición
context − 1) en eager y compilado con mode="reduce-overhead", usando sus mismas funciones. Cada
modo queda en un rango "torch_eager" o "torch_compiled", y cada paso medido en un rango "step" que
termina con torch.cuda.synchronize(), así el trabajo de la GPU cae dentro del rango. En eager el
paso marca además "decode" y "sample". El calentamiento (incluida la compilación) queda fuera de
esos rangos.

No es una medición: los tiempos son los de bench_torch.py en el scoreboard.
"""

import argparse
import sys


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ref", required=True, help="carpeta reference/ del curso (model.py, bench_torch.py)")
    p.add_argument("--trained", required=True, help="model.pt del modelo entrenado")
    p.add_argument("--context", type=int, default=32)
    p.add_argument("--steps", type=int, default=30, help="pasos medidos por modo")
    p.add_argument("--warmup", type=int, default=5, help="pasos antes de medir (y de compilar)")
    p.add_argument("--modes", default="eager,compiled")
    args = p.parse_args(argv)
    args.modes = [m for m in args.modes.split(",") if m]
    unknown = set(args.modes) - {"eager", "compiled"}
    if unknown:
        p.error(f"modos desconocidos: {', '.join(sorted(unknown))}")
    return args


def main(argv=None):
    args = parse_args(argv)
    sys.path.insert(0, args.ref)
    import torch  # noqa: E402
    from bench_torch import load, sample_top_p  # noqa: E402

    nvtx = torch.cuda.nvtx
    model = load(args.trained, "cuda")
    context = min(args.context, model.cfg.context)
    prompt = torch.randint(0, model.cfg.vocab_size, (1, context - 1), device="cuda")
    cache = model.new_cache(1, "cuda")
    model.prefill(prompt, cache)
    token = torch.zeros(1, 1, dtype=torch.long, device="cuda")

    def step():  # el mismo paso que decode_scenario de bench_torch.py
        logits = model.decode_step(token, cache)
        return sample_top_p(logits[:, -1])

    def step_marked():
        with nvtx.range("decode"):
            logits = model.decode_step(token, cache)
        with nvtx.range("sample"):
            return sample_top_p(logits[:, -1])

    fns = {"eager": step_marked, "compiled": torch.compile(step, mode="reduce-overhead")}
    for mode in args.modes:
        fn = fns[mode]
        for _ in range(args.warmup):
            cache["pos"] = context - 1
            fn()
        torch.cuda.synchronize()
        with nvtx.range(f"torch_{mode}"):
            for _ in range(args.steps):
                cache["pos"] = context - 1
                with nvtx.range("step"):
                    fn()
                    torch.cuda.synchronize()
        print(f"{mode}: {args.steps} pasos con contexto {context}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
