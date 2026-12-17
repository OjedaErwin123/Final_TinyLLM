"""Tests de python/sweeps_table.py."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

import sweeps_table  # noqa: E402


def row(scenario, case, backend, impl, model, median, runs="10", options="-", unit="ms"):
    return {"scenario": scenario, "case": case, "backend": backend, "implementation": impl,
            "options": options, "model": model, "median": str(median), "min": str(median * 0.9),
            "max": str(median * 1.1), "unit": unit, "runs": runs}


class Tables(unittest.TestCase):
    def test_una_tabla_por_escenario_con_filas_por_modelo_y_caso(self):
        rows = [row("prefill", "prompt 32", "cpu-seq", "seq", "trained", 1.0),
                row("prefill", "prompt 32", "gpu", "opt", "trained", 0.5, options="gemm_tiles"),
                row("prefill", "prompt 32", "gpu", "opt", "scale_512x12", 0.7, options="gemm_tiles"),
                row("kv_memory", "slots 4", "-", "-", "trained", 3.0, runs="1", unit="MiB")]
        text = sweeps_table.tables(rows)
        self.assertIn("### prefill", text)
        self.assertIn("| Modelo | Caso | Unidad | cpu-seq (seq) | gpu (opt) |", text)
        self.assertIn("| trained | prompt 32 | ms | 1 [0.9–1.1] | 0.5 [0.45–0.55] |", text)
        self.assertIn("| scale_512x12 | prompt 32 | ms | — | 0.7 [0.63–0.77] |", text)
        self.assertIn("| trained | slots 4 | MiB | 3 |", text)

    def test_el_sampler_en_gpu_es_otra_columna(self):
        rows = [row("batching", "max batch 16", "gpu", "opt", "trained", 5630.0, options="gemv"),
                row("batching", "max batch 16", "gpu", "opt", "trained", 9895.0,
                    options="gemv,sampler=gpu")]
        text = sweeps_table.tables(rows)
        self.assertIn("| Modelo | Caso | Unidad | gpu (opt) | gpu (opt, sampler gpu) |", text)
        self.assertIn("| 5630 [", text)  # la fila del sampler en CPU no queda pisada

    def test_marca_las_mediciones_con_menos_corridas(self):
        text = sweeps_table.tables([row("prefill", "prompt 512", "cpu-seq", "seq", "m", 2.0, runs="3")])
        self.assertIn("2 [1.8–2.2] (3)", text)


if __name__ == "__main__":
    unittest.main()
