"""Tests de python/scoreboard.py."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

import scoreboard  # noqa: E402


def row(**kw):
    base = {"median": "1.0", "min": "0.9", "max": "1.2", "unit": "ms"}
    base.update(kw)
    return base


class Build(unittest.TestCase):
    def test_une_nuestros_backends_con_pytorch_por_escenario_y_caso(self):
        ours = [row(scenario="S1", case="batch 1, context 32", backend="gpu", implementation="naive",
                    median="2.5", unit="ms/token"),
                row(scenario="S1", case="batch 1, context 32", backend="cpu-seq", implementation="seq",
                    median="8.0", unit="ms/token")]
        torch_gpu = [row(scenario="S1", case="batch 1,  context 32", mode="eager", median="3.0",
                         unit="ms/token"),
                     row(scenario="S6", case="HF tokenizers BPE, vocab 1024, 2.2 MB", mode="cpu",
                         median="900")]
        ours.append(row(scenario="S6", case="BPE, 768 merges, 2.1 MB", backend="gpu",
                        implementation="naive", median="1500"))
        columns, rows = scoreboard.build(ours, torch_gpu, [])
        self.assertEqual(columns[:2], ["cpu-seq (seq)", "gpu (naive)"])  # nuestros primero, en orden
        keys = [k for k, _, _ in rows]
        self.assertEqual(keys, [("S1", "batch 1, context 32"), ("S6", "768 merges, corpus completo")])
        s1 = rows[0][2]
        self.assertTrue(s1["gpu (naive)"].startswith("2.50"))
        self.assertTrue(s1["torch gpu (eager)"].startswith("3.00"))
        self.assertIn("HF tokenizers (cpu)", rows[1][2])

    def test_variantes_optimizadas_van_despues_de_la_base_con_sus_opciones(self):
        ours = [row(scenario="S3", case="prompt 512", backend="gpu", implementation="opt",
                    options="gemm_tiles,tile=32,min_rows=2", median="40"),
                row(scenario="S3", case="prompt 512", backend="gpu", implementation="opt",
                    options="gemm_tiles,tile=16,min_rows=2", median="50"),
                row(scenario="S3", case="prompt 512", backend="gpu", implementation="naive",
                    options="-", median="3000")]
        columns, rows = scoreboard.build(ours, [], [])
        self.assertEqual(columns, ["gpu (naive)", "gpu (opt: gemm_tiles,tile=32,min_rows=2)",
                                   "gpu (opt: gemm_tiles,tile=16,min_rows=2)"])
        self.assertTrue(rows[0][2]["gpu (opt: gemm_tiles,tile=16,min_rows=2)"].startswith("50.00"))

    def test_markdown_marca_lo_que_falta(self):
        columns, rows = scoreboard.build(
            [row(scenario="S3", case="prompt 512", backend="gpu", implementation="naive")],
            [], [row(scenario="S5", case="top-p 0.9, vocab 1024, batch 1", mode="2 threads")])
        text = scoreboard.markdown(columns, rows)
        self.assertIn("| S3 | prompt 512 | ms | 1.00 [0.90–1.20] | — |", text)
        self.assertEqual(text.count("\n"), 4)


if __name__ == "__main__":
    unittest.main()
