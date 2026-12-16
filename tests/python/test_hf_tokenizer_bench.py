"""Tests de python/hf_tokenizer_bench.py (se saltean si no está instalado tokenizers)."""

import importlib.util
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

import hf_tokenizer_bench  # noqa: E402

TEXT = "el gato come pescado y el perro come carne; el gato duerme.\n" * 50


@unittest.skipIf(importlib.util.find_spec("tokenizers") is None, "falta tokenizers")
class HfTokenizerBench(unittest.TestCase):
    def test_aprende_exactamente_los_merges_pedidos(self):
        tok = hf_tokenizer_bench.train(TEXT, 20)
        self.assertEqual(tok.get_vocab_size(), 256 + 20)

    def test_filas_con_el_esquema_de_bench_sweeps(self):
        rows = hf_tokenizer_bench.rows(TEXT, [10, 20], runs=1, warmup=0)
        self.assertEqual([r["case"] for r in rows],
                         ["train 10 merges, 0.00 MB", "train 20 merges, 0.00 MB", "encode 0.00 MB",
                          "encode 0.00 MB, batch of lines"])
        for r in rows:
            self.assertEqual(set(r), set(hf_tokenizer_bench.COLUMNS))
            self.assertEqual(r["scenario"], "tokenizer")
            self.assertLessEqual(r["min"], r["median"])


if __name__ == "__main__":
    unittest.main()
