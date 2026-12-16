"""Referencia de §6.2.5: Hugging Face tokenizers (Rust, en la CPU) sobre el mismo corpus.

Entrena BPE con 256, 512 y 768 merges (vocabulario = 256 bytes + merges, como bench_torch) y
codifica el corpus completo con el de 768. Escribe filas con el esquema de bench_sweeps (scenario
tokenizer, backend hf-tokenizers), así sweeps_table.py las pone en la misma tabla.

No es exactamente el mismo trabajo que el BPE propio: Hugging Face pre-tokeniza con la expresión
regular de GPT-2 (ByteLevel) y el propio con los límites de palabra de ADR-0004. Además, Hugging
Face usa todos los hilos de la CPU (Rayon): la columna cpu_threads lo dice.

El encode se mide de dos formas: el corpus como un solo texto (lo mismo que el propio) y por
líneas con encode_batch, que es como se usa Hugging Face para un corpus y reparte las líneas
entre hilos. Requiere tokenizers < 1 (la 1.0 quitó trainers); la versión va en la columna options.

    python python/hf_tokenizer_bench.py --corpus data/corpus.txt [--merges 256,512,768]
                                        [--runs 3] [--warmup 1] [--csv salida.csv]
"""

import argparse
import csv
import os
import statistics
import sys
import time

COLUMNS = ["scenario", "case", "backend", "implementation", "options", "model", "median", "min",
           "max", "unit", "runs", "warmup", "threads", "gpu", "driver", "cuda", "cpu",
           "cpu_threads", "commit"]


def train(text, merges):
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    trainer = trainers.BpeTrainer(vocab_size=len(alphabet) + merges, initial_alphabet=alphabet,
                                  show_progress=False)
    tok.train_from_iterator([text], trainer)
    return tok


def measure(fn, runs, warmup):
    times = []
    for i in range(warmup + runs):
        t0 = time.perf_counter()
        fn()
        if i >= warmup:
            times.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(times), min(times), max(times)


def rows(text, merges_list, runs, warmup, commit="-"):
    mb = f"{len(text.encode('utf-8')) / 1e6:.2f}"
    import tokenizers
    base = {"backend": "hf-tokenizers", "implementation": "rust",
            "options": f"tokenizers {tokenizers.__version__}", "model": "-",
            "unit": "ms", "runs": runs, "warmup": warmup, "threads": os.cpu_count(), "gpu": "-",
            "driver": "-", "cuda": "-", "cpu": "-", "cpu_threads": os.cpu_count(),
            "commit": commit}
    out = []
    for merges in merges_list:
        med, lo, hi = measure(lambda: train(text, merges), runs, warmup)
        out.append(dict(base, scenario="tokenizer", case=f"train {merges} merges, {mb} MB",
                        median=med, min=lo, max=hi))
    tok = train(text, merges_list[-1])
    med, lo, hi = measure(lambda: tok.encode(text), runs, warmup)
    out.append(dict(base, scenario="tokenizer", case=f"encode {mb} MB", median=med, min=lo,
                    max=hi))
    lines = text.splitlines(keepends=True)
    med, lo, hi = measure(lambda: tok.encode_batch(lines), runs, warmup)
    out.append(dict(base, scenario="tokenizer", case=f"encode {mb} MB, batch of lines",
                    median=med, min=lo, max=hi))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--corpus", default="data/corpus.txt")
    p.add_argument("--merges", default="256,512,768")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--commit", default="-")
    p.add_argument("--csv")
    a = p.parse_args(argv)
    with open(a.corpus, encoding="utf-8") as f:
        text = f.read()
    result = rows(text, [int(m) for m in a.merges.split(",")], a.runs, a.warmup, a.commit)
    for r in result:
        print(f"  {r['case']:<36} hf-tokenizers  median {r['median']:10.2f} ms "
              f"(min {r['min']:.2f}, max {r['max']:.2f})")
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            w.writeheader()
            w.writerows(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
