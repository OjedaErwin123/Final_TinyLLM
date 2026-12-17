"""Tests de python/roofline.py."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

import roofline  # noqa: E402


def row(kernel, n, ms, backend="gpu", timing="compute", d="1024"):
    return {"kernel": kernel, "size": str(n), "median": str(ms), "backend": backend,
            "timing": timing, "d_model": d}


class Cost(unittest.TestCase):
    def test_lineal_cuenta_pesos_entrada_y_salida(self):
        flops, nbytes = roofline.kernel_cost("linear_fc1", 2, 4)  # 4 → 16
        self.assertEqual(flops, 2 * 2 * 4 * 16)
        self.assertEqual(nbytes, 4 * (4 * 16 + 2 * 4 + 2 * 16))

    def test_atencion_causal_y_layernorm(self):
        self.assertEqual(roofline.kernel_cost("attention", 8, 16), (2 * 64 * 16, 16 * 8 * 16))
        self.assertEqual(roofline.kernel_cost("layernorm", 2, 4), (64, 4 * (16 + 8)))
        with self.assertRaises(KeyError):
            roofline.kernel_cost("gelu", 1, 1)


class Points(unittest.TestCase):
    def test_mejor_gpu_de_solo_kernel_y_techo(self):
        rows = [row("linear_qkv", 1, 0.05), row("linear_qkv", 1, 0.04),  # naive y opt: el menor
                row("linear_qkv", 1, 0.02, timing="with_pcie"),  # con copias: no cuenta
                row("linear_qkv", 1, 9.0, backend="cpu-seq"),
                row("attention", 1, 0.01), row("attention", 2048, 20.0)]
        pts = roofline.points(rows)
        self.assertEqual([(q["kernel"], q["phase"]) for q in pts],
                         [("linear_qkv", "decode"), ("attention", "prefill")])  # sin atención de 1
        q = pts[0]
        self.assertEqual(q["ms"], 0.04)
        self.assertEqual(q["bound"], "memoria")
        self.assertAlmostEqual(q["intensity"], q["flop"] / q["bytes"])
        roof = q["intensity"] * roofline.T4_BYTES
        self.assertAlmostEqual(q["pct_of_roof"], 100 * q["flop"] / 0.04e-3 / roof)
        self.assertEqual(pts[1]["bound"], "cómputo")


if __name__ == "__main__":
    unittest.main()
