"""Tests de python/nsys_timeline.py con una base SQLite armada a mano (el esquema de nsys export)."""

import csv
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import nsys_timeline as nt  # noqa: E402
from test_nsys_breakdown import make_db  # noqa: E402


class Extract(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.dir.name, "p.sqlite")
        # ns: dos decode del calentamiento y dos del batch; 1 ms = 1e6 ns.
        make_db(self.path,
                ranges=[("decode", 0, 1_000_000), ("batch", 5_000_000, 20_000_000),
                        ("decode", 6_000_000, 7_000_000), ("decode", 8_000_000, 9_000_000)],
                kernels=[(6_100_000, 6_500_000, "gemv"), (8_900_000, 9_200_000, "gemm")],
                copies=[(6_900_000, 6_950_000, 64)])

    def tearDown(self):
        self.dir.cleanup()

    def test_ventana_desde_la_aparicion_pedida_y_recortada(self):
        rows = nt.extract(self.path, "decode", 0, 3.0, within="batch")
        by_lane = {}
        for lane, label, s, e in rows:
            by_lane.setdefault(lane, []).append((label, round(s, 3), round(e, 3)))
        self.assertEqual(by_lane["kernel"], [("gemv", 0.1, 0.5), ("gemm", 2.9, 3.0)])  # recortado
        self.assertEqual(by_lane["copy"], [("memcpy", 0.9, 0.95)])
        self.assertIn(("decode", 0.0, 1.0), by_lane["nvtx"])
        self.assertIn(("batch", 0.0, 3.0), by_lane["nvtx"])  # empezó antes: se recorta

    def test_sin_within_cuenta_tambien_el_calentamiento(self):
        rows = nt.extract(self.path, "decode", 1, 1.0)
        self.assertIn(("kernel", "gemv", 0.1, 0.5),
                      [(l, n, round(s, 3), round(e, 3)) for l, n, s, e in rows])

    def test_aparicion_inexistente(self):
        with self.assertRaises(SystemExit):
            nt.extract(self.path, "decode", 2, 1.0, within="batch")

    def test_main_escribe_el_csv(self):
        out = os.path.join(self.dir.name, "t.csv")
        with open(os.devnull, "w") as devnull:
            stdout, sys.stdout = sys.stdout, devnull
            try:
                nt.main([self.path, "--anchor", "decode", "--within", "batch", "--span-ms", "1",
                         "--out", out])
            finally:
                sys.stdout = stdout
        with open(out, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(rows[0].keys(), {"lane", "label", "start_ms", "end_ms"})
        self.assertIn({"lane": "kernel", "label": "gemv", "start_ms": "0.1000",
                       "end_ms": "0.5000"}, rows)


if __name__ == "__main__":
    unittest.main()
