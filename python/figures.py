"""Figuras del informe (§6.8, #39), todas desde los CSV del repositorio.

  python python/figures.py [--data docs] [--out docs/report/fig]

Cada figura lee sus datos de docs/report/data o docs/experiments/data y se guarda como PNG de
página completa (6,3 pulgadas de ancho, texto de 7 a 9 pt). Colores de Okabe-Ito (seguros para
daltónicos) y, además del color, marcadores o trazos distintos por serie.

Dispersión (§6.2: "show the spread of the runs"): cada curva lleva una banda del mínimo al máximo
de sus corridas, y el scoreboard una barra con el rango del cociente. El roofline y las líneas de
tiempo usan medianas (sus kernels tienen la dispersión en la figura de cruces).
"""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import roofline  # noqa: E402
import scoreboard  # noqa: E402

WIDTH = 6.3  # pulgadas: el ancho del texto en A4 con márgenes de 2,5 cm
T4_FLOPS, T4_BYTES = roofline.T4_FLOPS, roofline.T4_BYTES
# Okabe-Ito
BLUE, ORANGE, GREEN, VERMILION, PURPLE, SKY, YELLOW = (
    "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442")
GREY, BLACK = "#7A7A7A", "#222222"


def style():
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
        "axes.spines.right": False, "axes.titlelocation": "left", "legend.frameon": False,
        "savefig.dpi": 300, "savefig.bbox": "tight", "lines.linewidth": 1.3,
        "lines.markersize": 4.5, "figure.dpi": 100})


def human(v, _pos=None):
    """Ticks legibles en ejes log: 0,01 · 0,1 · 1 · 10 · 100 · 1k · 10k."""
    if v >= 1000:
        return f"{v / 1000:g}k"
    return f"{v:g}".replace(".", ",")


def log_axis(ax, which="both"):
    for axis, scale in (("x", ax.set_xscale), ("y", ax.set_yscale)):
        if which in (axis, "both"):
            scale("log")
            a = getattr(ax, f"{axis}axis")
            a.set_major_locator(LogLocator(base=10))
            a.set_major_formatter(FuncFormatter(human))
            a.set_minor_formatter(NullFormatter())


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def mmm(r):
    """(mediana, mínimo, máximo) de una fila de CSV."""
    return float(r["median"]), float(r["min"]), float(r["max"])


def curve(ax, pts, fmt, color, label=None, **kw):
    """Una curva con su banda min–max. pts: [(x, mediana, mínimo, máximo)], ordenados por x."""
    xs = [p[0] for p in pts]
    ax.fill_between(xs, [p[2] for p in pts], [p[3] for p in pts], color=color, alpha=0.2, lw=0)
    ax.plot(xs, [p[1] for p in pts], fmt, color=color, label=label, **kw)


def save(fig, out, name):
    path = out / name
    fig.savefig(path)
    plt.close(fig)
    print(path)


# --- Scoreboard ---------------------------------------------------------------------------------

def short_case(scenario, case):
    """Etiqueta corta en castellano para un caso del scoreboard."""
    reps = [("batch 1, context ", "contexto "), ("batch 16, context 2048", "batch 16"),
            ("full causal", "causal"), ("window 128", "ventana 128"),
            ("top-p 0.9, vocab 1024, ", ""), ("768 merges, corpus completo", "768 merges (HF, CPU)"),
            ("16 clients, prompt 64, 64 new tokens", "16 clientes"), (",", "")]
    for a, b in reps:
        case = case.replace(a, b)
    return f"{scenario} · {case}"


def ratio_spread(ours, torch_gpu, torch_cpu):
    """(escenario, caso, mejor mediana) → (cociente mínimo, cociente máximo), combinando los
    extremos de nuestras corridas con los de Torch-GPU eager (S6: Hugging Face en CPU), la
    misma referencia que scoreboard.summary."""
    ref = {}
    refs = [r for r in torch_gpu if r["mode"] == "eager"]
    refs += [r for r in torch_gpu + torch_cpu if r["scenario"] == "S6"]
    for r in refs:
        ref[(r["scenario"], scoreboard.normalize_case(r["scenario"], r["case"]))] = mmm(r)
    out = {}
    for r in ours:
        key = (r["scenario"], scoreboard.normalize_case(r["scenario"], r["case"]))
        if key not in ref:
            continue
        med, lo, hi = mmm(r)
        _, tlo, thi = ref[key]
        if scoreboard.higher_is_better(r["unit"]):
            out[key + (med,)] = (lo / thi, hi / tlo)
        else:
            out[key + (med,)] = (tlo / hi, thi / lo)
    return out


def fig_scoreboard(data, out):
    d = data / "report/data"
    ours = load(d / "s63_engine.csv") + load(d / "s63_attention.csv")
    rows = scoreboard.summary(ours, load(d / "s63_torch_cuda.csv"), load(d / "s63_torch_cpu.csv"))
    rows = [r for r in rows if r[7] is not None]
    spread = ratio_spread(ours, load(d / "s63_torch_cuda.csv"), load(d / "s63_torch_cpu.csv"))
    fig, ax = plt.subplots(figsize=(WIDTH, 3.6))
    y = list(range(len(rows)))[::-1]
    for yi, r in zip(y, rows):
        ratio = r[7]
        win = ratio >= 1
        color = BLUE if win else VERMILION
        ax.plot([1, ratio], [yi, yi], color=color, lw=1, alpha=0.6)
        lo, hi = spread.get((r[0], r[1], r[3]), (ratio, ratio))
        ax.plot([lo, hi], [yi, yi], color=color, lw=3.2, alpha=0.35, solid_capstyle="butt")
        ax.plot(ratio, yi, "o", color=color, mfc=color if win else "white")
        ax.text(ratio * (1.15 if win else 1 / 1.15), yi, f"{ratio:.2g}×".replace(".", ","),
                va="center", ha="left" if win else "right", fontsize=7)
    ax.axvline(1, color=GREY, lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([short_case(r[0], r[1]) for r in rows])
    log_axis(ax, "x")
    ax.set_xlim(0.05, 40)
    ax.set_xlabel("Tiempo de Torch-GPU / nuestro tiempo   (← gana PyTorch · gana nuestro motor →);"
                  " barra: rango min–max")
    ax.set_title("Ganamos donde mandan el lanzamiento o el algoritmo; perdemos en cómputo puro")
    save(fig, out, "scoreboard.png")


# --- §6.2.1: cruces kernel por kernel ------------------------------------------------------------

KERNEL_ORDER = ["embedding", "linear_qkv", "linear_proj", "linear_fc1", "linear_fc2",
                "linear_logits", "attention", "layernorm", "gelu", "residual_add", "causal_conv",
                "sampling"]


def fig_crossover(data, out):
    rows = load(data / "report/data/s62_kernels.csv")
    series = defaultdict(lambda: defaultdict(dict))  # kernel -> serie -> {filas: (ms, min, max)}
    for r in rows:
        if r["kernel"] not in KERNEL_ORDER or r["d_model"] not in ("1024", "0"):
            continue
        n, ms = int(r["size"]), mmm(r)
        if r["backend"] in ("cpu-seq", "cpu-mt"):
            key = r["backend"]
        else:  # la mejor implementación de GPU (naive u opt) en cada tamaño
            key = "gpu" if r["timing"] == "compute" else "gpu + PCIe"
            ms = min(ms, series[r["kernel"]][key].get(n, (float("inf"),)))
        series[r["kernel"]][key][n] = ms
    styles = {"cpu-seq": (GREY, "s", "-"), "cpu-mt": (BLACK, "^", "-"),
              "gpu": (BLUE, "o", "-"), "gpu + PCIe": (ORANGE, "D", "--")}
    fig, axes = plt.subplots(3, 4, figsize=(WIDTH, 5.2), sharex=True)
    for ax, kernel in zip(axes.flat, KERNEL_ORDER):
        for key, (color, marker, ls) in styles.items():
            pts = sorted((n,) + v for n, v in series[kernel][key].items())
            if pts:
                curve(ax, pts, ls, color, label=key, marker=marker, ms=3)
        log_axis(ax)
        ax.set_title(kernel.replace("_", " "), fontsize=8)
        ax.margins(0.06)
    for ax in axes[-1]:
        ax.set_xlabel("Filas")
    for ax in axes[:, 0]:
        ax.set_ylabel("ms")
    handles, labels = axes.flat[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.03))
    fig.suptitle("Kernel por kernel, d_model 1024 (sampling: filas de 1 024 logits); banda: min–max",
                 x=0.01, ha="left", y=1.07, fontsize=9)
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    save(fig, out, "cruces_kernels.png")


# --- Roofline ------------------------------------------------------------------------------------

def fig_roofline(data, out):
    pts = [(q["kernel"], q["phase"], q["intensity"], q["gflops"] * 1e9)
           for q in roofline.points(load(data / "report/data/s62_kernels.csv"))]
    fig, ax = plt.subplots(figsize=(WIDTH, 3.4))
    ai = [0.05, 2000]
    ridge = T4_FLOPS / T4_BYTES
    ax.plot([ai[0], ridge], [ai[0] * T4_BYTES / 1e9, T4_FLOPS / 1e9], color=GREY, lw=1)
    ax.plot([ridge, ai[1]], [T4_FLOPS / 1e9] * 2, color=GREY, lw=1)
    ax.text(2.5, 2.5 * T4_BYTES / 1e9 * 3.2, "320 GB/s", rotation=31, color=GREY, fontsize=7)
    ax.text(600, T4_FLOPS / 1e9 * 1.15, "8,1 TFLOP/s FP32", color=GREY, fontsize=7, ha="center")
    names = {"linear_qkv": "QKV", "linear_fc1": "fc1", "linear_fc2": "fc2",
             "linear_logits": "logits", "attention": "atención", "layernorm": "layer norm"}
    for kernel, phase, x, flops in pts:
        prefill = phase == "prefill"
        ax.plot(x, flops / 1e9, "o" if prefill else "s", color=BLUE if prefill else ORANGE,
                mfc=BLUE if prefill else "white", ms=5)
        if not kernel.startswith("linear"):
            ax.annotate(names[kernel], (x, flops / 1e9), textcoords="offset points",
                        xytext=(6, -3), fontsize=7)
    # Los cuatro lineales de cada fase quedan juntos: una etiqueta por grupo.
    for phase, dy in (("prefill", 8), ("decode", 8)):
        lin = [(x, f) for k, ph, x, f in pts if ph == phase and k.startswith("linear")]
        if lin:
            x, f = max(lin, key=lambda p: p[1])
            text = "lineales (QKV, fc1, fc2, logits)" if phase == "prefill" else "lineales"
            ax.annotate(text, (x, f / 1e9), textcoords="offset points",
                        xytext=(-10, dy) if phase == "prefill" else (6, -16), fontsize=7,
                        ha="right" if phase == "prefill" else "left")
    ax.plot([], [], "o", color=BLUE, label="prefill, 2 048 filas")
    ax.plot([], [], "s", color=ORANGE, mfc="white", label="decode, 1 fila")
    ax.legend(loc="lower right")
    log_axis(ax)
    ax.set_xlim(*ai)
    ax.set_ylim(0.15, 2e4)
    ax.set_xlabel("Intensidad aritmética (FLOP por byte mínimo de DRAM)")
    ax.set_ylabel("GFLOP/s logrados")
    ax.set_title("El decode vive bajo el techo de memoria; el prefill, lejos del de cómputo")
    save(fig, out, "roofline.png")


# --- §6.2.2–6.2.4 ------------------------------------------------------------------------------

def by(rows, **kw):
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


def fig_prefill(data, out):
    rows = by(load(data / "report/data/s62_sweeps.csv"), scenario="prefill")
    fig, ax = plt.subplots(figsize=(WIDTH, 3.0))
    lines = [("trained", "gpu", BLUE, "o", "-", "GPU, entrenado (d 256)"),
             ("scale_512x12", "gpu", SKY, "o", "-", "GPU, 512×12"),
             ("scale_1024x12", "gpu", GREEN, "o", "-", "GPU, 1024×12"),
             ("trained", "cpu-mt", BLACK, "^", "--", "CPU-mt, entrenado"),
             ("scale_512x12", "cpu-mt", GREY, "^", "--", "CPU-mt, 512×12")]
    for model, backend, color, marker, ls, label in lines:
        pts = sorted((int(r["case"].split()[1]),) + mmm(r)
                     for r in by(rows, model=model, backend=backend))
        curve(ax, pts, ls, color, marker=marker)
        ax.annotate(label, pts[-1][:2], textcoords="offset points", xytext=(5, -2), fontsize=7,
                    color=color)
    log_axis(ax)
    ax.set_xlim(20, 9000)
    ax.set_xlabel("Tokens del prompt")
    ax.set_ylabel("ms al primer token")
    ax.set_title("Prefill: la GPU va 100–280× delante de CPU-mt y crece casi lineal con el prompt")
    save(fig, out, "prefill.png")


def fig_decode(data, out):
    rows = by(load(data / "report/data/s62_sweeps.csv"), scenario="decode", backend="gpu")
    fig, ax = plt.subplots(figsize=(WIDTH, 3.0))
    lines = [("scale_1024x12", "no cache", VERMILION, "x", "--", "sin KV cache", 0),
             ("scale_1024x12", "kv cache", BLUE, "o", "-", "KV cache, sin ventana", 4),
             ("scale_1024x12_w512", "kv cache", GREEN, "s", "-", "KV cache, ventana 512", -3),
             ("scale_1024x12_w128", "kv cache", PURPLE, "^", "-", "KV cache, ventana 128", -10)]
    for model, kind, color, marker, ls, label, dy in lines:
        pts = sorted((int(r["case"].split()[1].rstrip(",")),) + mmm(r)
                     for r in by(rows, model=model) if r["case"].endswith(kind))
        curve(ax, pts, ls, color, marker=marker)
        ax.annotate(label, pts[-1][:2], textcoords="offset points", xytext=(5, dy - 2),
                    fontsize=7, color=color)
    log_axis(ax)
    ax.set_xlim(25, 9000)
    ax.margins(y=0.12)
    ax.set_xlabel("Contexto (tokens)")
    ax.set_ylabel("ms por token")
    ax.set_title("Decode del modelo 1024×12 en GPU: el caché lo deja casi plano")
    save(fig, out, "decode.png")


def fig_batching(data, out):
    s62 = by(load(data / "report/data/s62_sweeps.csv"), scenario="batching")
    e9 = by(load(data / "experiments/data/exp009_v1_sweeps.csv"), scenario="batching")
    fig, ax = plt.subplots(figsize=(WIDTH, 2.9))

    def pts(rows):
        return sorted((int(r["case"].split()[2].rstrip(",")),) + mmm(r) for r in rows)

    lines = [(pts([r for r in e9 if "sampler=gpu" in r["options"]]), BLUE, "o", "-",
              "GPU, sampling en GPU (EXP-009)"),
             (pts([r for r in e9 if "sampler=gpu" not in r["options"]]), SKY, "o", "--",
              "GPU, sampling en CPU (EXP-009)"),
             (pts(by(s62, backend="cpu-mt")), BLACK, "^", "-", "CPU-mt (§6.2.4)"),
             (pts(by(s62, backend="cpu-seq")), GREY, "s", "-", "cpu-seq (§6.2.4)")]
    for p, color, marker, ls, label in lines:
        curve(ax, p, ls, color, marker=marker)
        ax.annotate(label, p[-1][:2], textcoords="offset points", xytext=(5, -2), fontsize=7,
                    color=color)
    log_axis(ax)
    ax.set_xticks([1, 4, 16, 64])
    ax.set_xlim(0.8, 400)
    ax.set_xlabel("max batch (slots del servidor), 64 clientes")
    ax.set_ylabel("tokens/s")
    ax.set_title("Batching: con el sampling en GPU el throughput sigue subiendo hasta 64")
    save(fig, out, "batching.png")


def fig_latency(data, out):
    rows = by(load(data / "experiments/data/exp009_v1_sweeps.csv"), scenario="concurrency")
    fig, ax = plt.subplots(figsize=(WIDTH, 2.8))
    for sampler, color, label in (("cpu", SKY, "sampling en CPU"), ("gpu", BLUE, "sampling en GPU")):
        rs = [r for r in rows if ("sampler=gpu" in r["options"]) == (sampler == "gpu")]
        for pct, ls, marker in (("p50", "-", "o"), ("p95", "--", "v")):
            p = sorted((int(r["case"].split()[0]),) + mmm(r)
                       for r in rs if r["case"].endswith(f"latency {pct}"))
            curve(ax, p, ls, color, marker=marker)
            ax.annotate(f"{label}, {pct}", p[-1][:2], textcoords="offset points",
                        xytext=(5, 4 if pct == "p95" else -6), fontsize=7, color=color)
    ax.set_xscale("log")
    ax.set_xticks([1, 4, 16])
    ax.xaxis.set_major_formatter(FuncFormatter(human))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(0.8, 60)
    ax.set_xlabel("Clientes concurrentes (servidor de 16 slots, 4 requests cada uno)")
    ax.set_ylabel("Latencia por request (ms)")
    ax.set_ylim(0, 250)
    ax.set_title("Con 16 clientes, el sampling en GPU baja la latencia de 185 a 102 ms")
    save(fig, out, "latencia.png")


def fig_threads(data, out):
    rows = by(load(data / "report/data/s62_threads.csv"), scenario="threads")
    fig, ax = plt.subplots(figsize=(WIDTH, 2.8))
    cases = [("trained", "prefill 256", BLUE, "o", "prefill 256, entrenado"),
             ("trained", "decode, context 256", VERMILION, "s", "decode, entrenado"),
             ("scale_512x12", "prefill 128", GREEN, "^", "prefill 128, 512×12")]
    for model, prefix, color, marker, label in cases:
        rs = [r for r in rows if r["model"] == model and r["case"].startswith(prefix)]
        seq, seq_lo, seq_hi = mmm(next(r for r in rs if r["backend"] == "cpu-seq"))
        # Aceleración = cpu-seq / cpu-mt; su rango cruza los extremos de las dos mediciones.
        p = sorted((int(r["threads"]), seq / mmm(r)[0], seq_lo / mmm(r)[2], seq_hi / mmm(r)[1])
                   for r in rs if r["backend"] == "cpu-mt")
        curve(ax, p, "-", color, marker=marker)
        ax.annotate(label, p[-1][:2], textcoords="offset points", xytext=(5, -2), fontsize=7,
                    color=color)
    ax.axhline(1, color=GREY, lw=0.8)
    ax.axvline(2, color=GREY, lw=0.8, ls=":")
    ax.text(2.1, 0.62, "2 vCPU = 1 núcleo\ncon hyperthreading", fontsize=7, color=GREY)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8])
    ax.xaxis.set_major_formatter(FuncFormatter(human))
    ax.set_xlim(0.85, 30)
    ax.set_ylim(0.5, 2.2)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:.1f}".replace(".", ",")))
    ax.set_xlabel("Hilos de CPU-mt")
    ax.set_ylabel("Aceleración sobre cpu-seq")
    ax.set_title("CPU-mt en Colab: 1,8× en el prefill con 2 hilos; más hilos hunden el decode")
    save(fig, out, "hilos.png")


def fig_attention(data, out):
    d = data / "report/data"
    ours = load(d / "s63_attention.csv")
    torch = [r for r in load(d / "s63_torch_cuda.csv") if r["scenario"] == "S4"]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.8), sharey=True)
    impl = [("-", GREY, "s", "naive"), ("warp_reductions", BLACK, "^", "softmax por warp"),
            ("fused_attention,attn_br=16,attn_bc=32", BLUE, "o", "fusionada (opt)")]
    for ax, kind, title in ((axes[0], "full causal", "Causal completa"),
                            (axes[1], "window 128", "Ventana de 128")):
        for opts, color, marker, label in impl:
            p = sorted((int(r["case"].split()[1].rstrip(",")),) + mmm(r)
                       for r in ours if r["options"] == opts and r["case"].endswith(kind))
            curve(ax, p, "-", color, label=label, marker=marker)
        for mode, ls in (("eager", "--"), ("compiled", ":")):
            p = sorted((int(r["case"].split()[1].rstrip(",")),) + mmm(r)
                       for r in torch if r["mode"] == mode and r["case"].endswith(kind))
            curve(ax, p, ls, ORANGE, label=f"PyTorch {'eager' if mode == 'eager' else 'compilado'}",
                  marker="D", ms=3.5)
        log_axis(ax)
        ax.set_xticks([512, 1024, 2048])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:.0f}"))
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("N (tokens)")
        ax.margins(0.08)
    axes[0].set_ylabel("ms por capa (16 cabezas de 64)")
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.suptitle("S4: la ventana hace la atención lineal en N; PyTorch con máscara no lo aprovecha",
                 x=0.01, ha="left", fontsize=9)
    fig.tight_layout(w_pad=0.5)
    save(fig, out, "atencion.png")


# --- Líneas de tiempo de nsys --------------------------------------------------------------------

NVTX_COLORS = {"prefill": GREEN, "decode": BLUE, "sample": VERMILION, "tokenize": PURPLE,
               "step": GREY}


def fig_timelines(data, out):
    d = data / "report/data/timelines"
    panels = [("serve_1_decode.csv", "Nuestro motor, 1 request (decode + sample)"),
              ("serve_16_decode.csv", "Nuestro motor, batch de 16 (sampling en CPU)"),
              ("torch_eager_step.csv", "PyTorch eager, S1"),
              ("torch_compiled_step.csv", "PyTorch compilado, S1")]
    fig, axes = plt.subplots(len(panels), 1, figsize=(WIDTH, 4.6), sharex=True)
    for ax, (name, title) in zip(axes, panels):
        rows = load(d / name)
        nvtx = defaultdict(list)
        for r in rows:
            s, e = float(r["start_ms"]), float(r["end_ms"])
            if r["lane"] == "nvtx" and r["label"] in NVTX_COLORS:
                nvtx[r["label"]].append((s, e - s))
        for label, spans in nvtx.items():
            ax.broken_barh(spans, (2.1, 0.8), facecolors=NVTX_COLORS[label], label=label)
        kernels = [(float(r["start_ms"]), float(r["end_ms"]) - float(r["start_ms"]))
                   for r in rows if r["lane"] == "kernel"]
        copies = [(float(r["start_ms"]), float(r["end_ms"]) - float(r["start_ms"]))
                  for r in rows if r["lane"] == "copy"]
        ax.broken_barh(kernels, (1.1, 0.8), facecolors=BLACK, linewidth=0)
        ax.broken_barh(copies, (0.1, 0.8), facecolors=ORANGE, linewidth=0)
        busy = sum(w for _, w in kernels)
        ax.set_title(f"{title}: kernels {100 * busy / 8:.0f} % de la ventana", fontsize=8)
        ax.set_yticks([0.5, 1.5, 2.5])
        ax.set_yticklabels(["copias", "kernels", "CPU (NVTX)"])
        ax.set_ylim(0, 3)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[-1].set_xlabel("ms (ventana de 8 ms, bajo nsys)")
    axes[-1].set_xlim(0, 8)
    shown = [k for k in NVTX_COLORS if k not in ("prefill", "tokenize")]  # no caen en las ventanas
    handles = [plt.Rectangle((0, 0), 1, 1, color=NVTX_COLORS[k]) for k in shown]
    fig.legend(handles, ["decode", "sample", "step (PyTorch)"], loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(h_pad=0.4)
    save(fig, out, "lineas_de_tiempo.png")


FIGURES = [fig_scoreboard, fig_crossover, fig_roofline, fig_prefill, fig_decode, fig_batching,
           fig_latency, fig_threads, fig_attention, fig_timelines]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    root = Path(__file__).resolve().parents[1]
    p.add_argument("--data", default=str(root / "docs"), help="carpeta docs/ con los CSV")
    p.add_argument("--out", default=str(root / "docs/report/fig"))
    p.add_argument("--only", help="nombres de funciones separados por coma (fig_roofline,...)")
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    style()
    only = set(a.only.split(",")) if a.only else None
    for f in FIGURES:
        if only is None or f.__name__ in only:
            f(Path(a.data), out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
