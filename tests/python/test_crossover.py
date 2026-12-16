"""Tests de python/crossover.py."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

import crossover  # noqa: E402


def row(kernel, size, backend, impl, timing, median, d="1024", unit="rows"):
    return {"kernel": kernel, "d_model": d, "size": str(size), "size_unit": unit,
            "backend": backend, "implementation": impl, "timing": timing, "median": str(median)}


class Crossover(unittest.TestCase):
    def test_primer_tamano_desde_el_que_gana_siempre(self):
        cpu = {1: 1.0, 4: 2.0, 16: 8.0, 64: 30.0}
        self.assertEqual(crossover.crossover(cpu, {1: 5.0, 4: 3.0, 16: 4.0, 64: 5.0}), 16)

    def test_una_inversion_aislada_no_adelanta_el_cruce(self):
        cpu = {1: 1.0, 4: 2.0, 16: 8.0, 64: 30.0}
        # gana en 4 por ruido, pierde en 16, gana desde 64
        self.assertEqual(crossover.crossover(cpu, {1: 5.0, 4: 1.0, 16: 9.0, 64: 5.0}), 64)

    def test_sin_cruce_si_pierde_en_el_mas_grande(self):
        self.assertIsNone(crossover.crossover({1: 1.0, 4: 2.0}, {1: 0.5, 4: 3.0}))


class Series(unittest.TestCase):
    def test_usa_cpu_mt_si_existe_y_la_mejor_gpu_de_solo_kernel(self):
        rows = [row("linear", 4, "cpu-seq", "seq", "compute", 9),
                row("linear", 4, "cpu-mt", "mt", "compute", 5),
                row("linear", 4, "gpu", "naive", "compute", 3),
                row("linear", 4, "gpu", "opt", "compute", 1),
                row("linear", 4, "gpu", "opt", "with_pcie", 6),
                row("gelu", 4, "cpu-seq", "seq", "compute", 2)]
        s = crossover.series(rows)
        self.assertEqual(s[("linear", 1024)]["cpu"], {4: 5.0})
        self.assertEqual(s[("linear", 1024)]["cpu_label"], "cpu-mt")
        self.assertEqual(s[("linear", 1024)]["compute"], {4: 1.0})
        self.assertEqual(s[("linear", 1024)]["with_pcie"], {4: 6.0})
        self.assertEqual(s[("gelu", 1024)]["cpu_label"], "cpu-seq")

    def test_tabla(self):
        rows = []
        for n, c, g, p in [(1, 1.0, 2.0, 3.0), (4, 4.0, 2.0, 5.0), (16, 16.0, 2.0, 6.0)]:
            rows += [row("linear", n, "cpu-mt", "mt", "compute", c),
                     row("linear", n, "gpu", "opt", "compute", g),
                     row("linear", n, "gpu", "opt", "with_pcie", p)]
        text = crossover.table(crossover.series(rows))
        self.assertIn("| linear | 1024 | cpu-mt | 4 filas | 16 filas | 16 filas: 16 / 2 |", text)


if __name__ == "__main__":
    unittest.main()
