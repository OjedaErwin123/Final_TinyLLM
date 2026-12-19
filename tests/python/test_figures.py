"""Tests de python/figures.py: el rango del cociente del scoreboard (§6.2, la dispersión)."""

import importlib.util
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

HAS_MPL = importlib.util.find_spec("matplotlib") is not None
if HAS_MPL:
    import figures  # noqa: E402


def row(scenario, case, median, lo, hi, unit="ms", **kw):
    r = {"scenario": scenario, "case": case, "median": str(median), "min": str(lo),
         "max": str(hi), "unit": unit}
    r.update(kw)
    return r


@unittest.skipUnless(HAS_MPL, "sin matplotlib")
class RatioSpread(unittest.TestCase):
    def test_tiempos_cruzan_nuestro_peor_con_el_mejor_de_pytorch(self):
        ours = [row("S1", "batch 1, context 32", 2.0, 1.0, 4.0)]
        torch = [row("S1", "batch 1, context 32", 10.0, 8.0, 12.0, mode="eager"),
                 row("S1", "batch 1, context 32", 5.0, 5.0, 5.0, mode="compiled")]
        spread = figures.ratio_spread(ours, torch, [])
        lo, hi = spread[("S1", "batch 1, context 32", 2.0)]
        self.assertAlmostEqual(lo, 8.0 / 4.0)  # PyTorch en su mejor, nosotros en el peor
        self.assertAlmostEqual(hi, 12.0 / 1.0)

    def test_tokens_por_segundo_al_reves(self):
        ours = [row("S7", "16 clients", 100.0, 90.0, 110.0, unit="tokens/s")]
        torch = [row("S7", "16 clients", 50.0, 40.0, 60.0, unit="tokens/s", mode="eager")]
        lo, hi = figures.ratio_spread(ours, torch, [])[("S7", "16 clients", 100.0)]
        self.assertAlmostEqual(lo, 90.0 / 60.0)
        self.assertAlmostEqual(hi, 110.0 / 40.0)

    def test_s6_usa_hugging_face_y_la_cpu_no_pisa_a_la_gpu(self):
        ours = [row("S6", "BPE, 768 merges, 2.1 MB", 250.0, 240.0, 260.0),
                row("S1", "batch 1, context 32", 2.0, 2.0, 2.0)]
        tgpu = [row("S1", "batch 1, context 32", 10.0, 10.0, 10.0, mode="eager")]
        tcpu = [row("S6", "768 merges, whole corpus", 1000.0, 900.0, 1100.0, mode="hf"),
                row("S1", "batch 1, context 32", 99.0, 99.0, 99.0, mode="eager")]
        spread = figures.ratio_spread(ours, tgpu, tcpu)
        self.assertAlmostEqual(spread[("S1", "batch 1, context 32", 2.0)][0], 5.0)
        lo, hi = spread[("S6", "768 merges, corpus completo", 250.0)]
        self.assertAlmostEqual(lo, 900.0 / 260.0)
        self.assertAlmostEqual(hi, 1100.0 / 240.0)

    def test_sin_referencia_no_hay_rango(self):
        ours = [row("S3", "prompt 512", 200.0, 190.0, 210.0)]
        self.assertEqual(figures.ratio_spread(ours, [], []), {})


if __name__ == "__main__":
    unittest.main()
