"""Tests de python/build_report.py (las transformaciones del Markdown; pandoc no se corre aquí)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

import build_report as br  # noqa: E402


class Transform(unittest.TestCase):
    def test_demote_baja_los_titulos_salvo_en_codigo(self):
        text = "# A\n## B\n```\n# comentario\n```\ntexto #1"
        self.assertEqual(br.demote(text), "## A\n### B\n```\n# comentario\n```\ntexto #1")

    def test_enlaces_internos_pasan_a_texto_e_imagenes_a_fig(self):
        source = br.DOCS / "experiments" / "EXP-002.md"
        text = "ver [EXP-001](EXP-001.md) y [web](https://x.org)\n![g](../report/fig/a.png)"
        out = br.fix_paths(text, source)
        self.assertIn("ver EXP-001 y [web](https://x.org)", out)
        self.assertIn("![g](fig/a.png)", out)

    def test_ancho_de_columnas_segun_el_contenido(self):
        text = "| ID | Pregunta |\n|---|---|\n| EXP-001 | una pregunta bastante larga para la tabla |"
        sep = br.table_widths(text).splitlines()[1]
        first, second = sep.strip("|").split("|")
        self.assertGreaterEqual(len(first), len("EXP-001") + 2)  # no parte EXP-001
        self.assertGreater(len(second), len(first))

    def test_alineacion_del_separador_se_conserva(self):
        sep = br.table_widths("| a | b |\n|:---|---:|\n| 1 | 2 |").splitlines()[1]
        self.assertTrue(sep.startswith("|:") and sep.endswith(":|"))

    def test_bloques_sin_lenguaje_pasan_a_text(self):
        self.assertEqual(br.plain_fences("```\nx\n```\n```bash\ny\n```"),
                         "```text\nx\n```\n```bash\ny\n```")

    def test_miles_con_espacio_no_separable_fuera_del_codigo(self):
        out = br.keep_numbers("2 048 tokens y 15 628 tok/s, 16 × 12\n```\n2 048\n```")
        self.assertIn("2\u00a0048 tokens y 15\u00a0628 tok/s, 16 × 12", out)
        self.assertIn("```\n2 048\n```", out)


class Build(unittest.TestCase):
    def test_arma_cuerpo_y_anexos(self):
        text = br.build()
        self.assertTrue(text.startswith("---\ntitle:"))
        self.assertIn("\\appendix", text)
        for title, _ in br.APPENDICES:
            self.assertIn(f"\n# {title}\n", text)
        self.assertIn("## EXP-009", text)  # el log completo, con sus títulos bajados un nivel


if __name__ == "__main__":
    unittest.main()
