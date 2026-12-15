"""Tests de la referencia del sampling (python/sampling_reference.py)."""

import json
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import sampling_reference as ref  # noqa: E402


class FilteredDistribution(unittest.TestCase):
    def test_top_p_incluye_el_token_que_cruza_el_umbral(self):
        # Probabilidades 0,5 / 0,3 / 0,15 / 0,05. Masa anterior: 0 / 0,5 / 0,8 / 0,95.
        logits = [math.log(p) for p in (0.5, 0.3, 0.15, 0.05)]
        dist = ref.filtered_distribution(logits, top_p=0.9)
        self.assertEqual([i for i, _ in dist], [0, 1, 2])
        for (_, p), want in zip(dist, (0.5 / 0.95, 0.3 / 0.95, 0.15 / 0.95)):
            self.assertAlmostEqual(p, want, places=12)

    def test_siempre_queda_al_menos_un_token(self):
        dist = ref.filtered_distribution([1.0, 0.0, -1.0], top_p=1e-9)
        self.assertEqual(dist, [(0, 1.0)])

    def test_top_k_y_empate_por_menor_id(self):
        dist = ref.filtered_distribution([2.0, 5.0, 5.0, 1.0], top_k=2)
        self.assertEqual([i for i, _ in dist], [1, 2])
        self.assertAlmostEqual(dist[0][1], 0.5)

    def test_temperatura(self):
        dist = ref.filtered_distribution([math.log(3), 0.0], temperature=0.5)
        self.assertAlmostEqual(dist[0][1], 9 / 10)  # (3/1)^(1/0,5) = 9


class Fixtures(unittest.TestCase):
    def test_el_archivo_del_repo_esta_al_dia(self):
        committed = json.loads((ROOT / "tests/data/sampling_fixtures.json").read_text("utf-8"))
        self.assertEqual(committed, json.loads(json.dumps(ref.build_fixtures())))


if __name__ == "__main__":
    unittest.main()
