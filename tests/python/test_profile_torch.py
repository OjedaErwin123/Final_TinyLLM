"""Tests de python/profile_torch.py (solo los argumentos: el resto necesita PyTorch y una GPU)."""

import contextlib
import io
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

import profile_torch  # noqa: E402


class Args(unittest.TestCase):
    def test_por_defecto_eager_y_compilado(self):
        args = profile_torch.parse_args(["--ref", "r", "--trained", "m.pt"])
        self.assertEqual(args.modes, ["eager", "compiled"])
        self.assertEqual((args.context, args.steps, args.warmup), (32, 30, 5))

    def test_un_solo_modo(self):
        args = profile_torch.parse_args(["--ref", "r", "--trained", "m.pt", "--modes", "eager"])
        self.assertEqual(args.modes, ["eager"])

    def test_rechaza_modos_desconocidos(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            profile_torch.parse_args(["--ref", "r", "--trained", "m.pt", "--modes", "eager,jit"])


if __name__ == "__main__":
    unittest.main()
