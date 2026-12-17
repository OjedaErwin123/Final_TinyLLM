"""Tests de python/nsys_breakdown.py con una base SQLite armada a mano (el esquema de nsys export)."""

import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

import nsys_breakdown as nb  # noqa: E402


def make_db(path, ranges, kernels, copies=(), memsets=(), text_ids=False):
    """ranges: (nombre, inicio, fin); kernels: (inicio, fin, nombre); copias: (inicio, fin, bytes)."""
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
    conn.execute("CREATE TABLE NVTX_EVENTS (start INT, end INT, eventType INT, text TEXT, "
                 "textId INT, globalTid INT)")
    conn.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INT, end INT, shortName INT, "
                 "demangledName INT)")
    conn.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INT, end INT, bytes INT)")
    ids = {}

    def sid(value):
        if value not in ids:
            ids[value] = len(ids) + 1
            conn.execute("INSERT INTO StringIds VALUES (?, ?)", (ids[value], value))
        return ids[value]

    for name, s, e in ranges:
        if text_ids:
            conn.execute("INSERT INTO NVTX_EVENTS VALUES (?, ?, 59, NULL, ?, 1)", (s, e, sid(name)))
        else:
            conn.execute("INSERT INTO NVTX_EVENTS VALUES (?, ?, 59, ?, NULL, 1)", (s, e, name))
    conn.execute("INSERT INTO NVTX_EVENTS VALUES (5, NULL, 34, 'marca', NULL, 1)")  # no es rango
    for s, e, name in kernels:
        conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?)",
                     (s, e, sid(name), sid(name + "(float*)")))
    for s, e, b in copies:
        conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?, ?, ?)", (s, e, b))
    if memsets:
        conn.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_MEMSET (start INT, end INT, bytes INT)")
        for s, e, b in memsets:
            conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMSET VALUES (?, ?, ?)", (s, e, b))
    conn.commit()
    conn.close()


class Intervals(unittest.TestCase):
    def test_merge_une_los_que_se_solapan_o_se_tocan(self):
        self.assertEqual(nb.merge([(5, 7), (0, 2), (1, 3), (3, 4)]), [(0, 4), (5, 7)])

    def test_clip_recorta_a_las_ventanas(self):
        self.assertEqual(nb.clip([(0, 10)], [(2, 4), (6, 8)]), [(2, 4), (6, 8)])
        self.assertEqual(nb.clip([(0, 1)], [(2, 4)]), [])


class Breakdown(unittest.TestCase):
    def test_kernels_copias_y_huecos_suman_la_ventana(self):
        # Ventana [0, 100): kernels en [10, 40) y [30, 50) (unión 40), copia en [45, 70): 20 sin
        # kernel; el kernel de [90, 120) cuenta solo hasta 100.
        kernels = [(10, 40, "a"), (30, 50, "b"), (90, 120, "a")]
        copies = [(45, 70, 1000)]
        b = nb.breakdown([(0, 100)], kernels, copies)
        self.assertEqual(b["window"], 100)
        self.assertEqual(b["kernels"], 50)
        self.assertEqual(b["copies"], 20)
        self.assertEqual(b["idle"], 30)
        self.assertEqual(b["kernels"] + b["copies"] + b["idle"], b["window"])
        self.assertEqual((b["n_kernels"], b["n_copies"], b["copy_bytes"]), (3, 1, 1000))

    def test_ventanas_solapadas_cuentan_una_vez(self):
        # Dos "request" que se solapan: la ventana es [0, 150), no 200.
        b = nb.breakdown([(0, 100), (50, 150)], [(0, 150, "k")], [])
        self.assertEqual((b["window"], b["kernels"], b["idle"]), (150, 150, 0))

    def test_actividad_fuera_de_la_ventana_no_cuenta(self):
        b = nb.breakdown([(100, 200)], [(0, 50, "k")], [(60, 90, 8)])
        self.assertEqual((b["kernels"], b["copies"], b["idle"], b["n_kernels"]), (0, 0, 100, 0))


class Report(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.dir.name, "perfil.sqlite")

    def tearDown(self):
        self.dir.cleanup()

    def test_lee_rangos_kernels_y_copias_de_nsys(self):
        make_db(self.path,
                ranges=[("batch", 0, 1000), ("prefill", 100, 300), ("decode", 400, 500),
                        ("decode", 600, 700), ("warmup", 2000, 3000)],
                kernels=[(100, 300, "gemm"), (400, 450, "gemv"), (600, 650, "gemv"),
                         (2000, 2500, "gemm")],
                copies=[(300, 320, 4096)], memsets=[(320, 330, 64)])
        text = nb.report(self.path, "batch", top=5)
        self.assertIn("1 apariciones, 0.00 ms", text)
        self.assertIn("| kernels | 0.00 | 30.0 |", text)  # 300 ns de 1000
        self.assertIn("| copias (sin kernel) | 0.00 | 3.0 |", text)
        self.assertIn("| huecos | 0.00 | 67.0 |", text)
        self.assertIn("2 copias o memset", text)
        self.assertIn("| `decode` | 2 |", text)  # rangos anidados; warmup queda fuera
        self.assertNotIn("warmup", text)
        self.assertIn("| `gemm` | 1 |", text)  # el gemm del warmup no entra
        self.assertLess(text.index("`gemm`"), text.index("`gemv`"))  # ordenados por tiempo

    def test_within_deja_solo_las_apariciones_dentro_del_otro_rango(self):
        # Un decode del calentamiento (fuera de batch) y dos del batch.
        make_db(self.path,
                ranges=[("warmup", 0, 100), ("decode", 10, 60), ("batch", 200, 400),
                        ("decode", 210, 260), ("decode", 300, 350)],
                kernels=[(10, 60, "gemv"), (210, 260, "gemm"), (300, 325, "gemm")])
        todos = nb.report(self.path, "decode", top=5)
        self.assertIn("3 apariciones", todos)
        solo = nb.report(self.path, "decode", top=5, within="batch")
        self.assertIn("rango `decode` dentro de `batch` (2 apariciones", solo)
        self.assertIn("| kernels | 0.00 | 75.0 |", solo)  # 75 ns de 100
        self.assertNotIn("gemv", solo)
        with self.assertRaises(SystemExit):
            nb.report(self.path, "decode", top=5, within="request")

    def test_nombres_por_textid(self):
        make_db(self.path, ranges=[("request", 0, 10)], kernels=[(0, 5, "k")], text_ids=True)
        self.assertIn("| kernels | 0.00 | 50.0 |", nb.report(self.path, "request", top=5))

    def test_rango_inexistente_dice_cuales_hay(self):
        make_db(self.path, ranges=[("batch", 0, 10)], kernels=[])
        with self.assertRaises(SystemExit) as ctx:
            nb.report(self.path, "request", top=5)
        self.assertIn("batch", str(ctx.exception))

    def test_main_escribe_el_markdown(self):
        make_db(self.path, ranges=[("batch", 0, 10)], kernels=[(0, 10, "k")])
        out = os.path.join(self.dir.name, "r.md")
        with open(os.devnull, "w") as devnull:
            stdout, sys.stdout = sys.stdout, devnull
            try:
                self.assertEqual(nb.main([self.path, "--range", "batch", "--md", out]), 0)
            finally:
                sys.stdout = stdout
        with open(out, encoding="utf-8") as f:
            self.assertIn("| kernels | 0.00 | 100.0 |", f.read())


if __name__ == "__main__":
    unittest.main()
