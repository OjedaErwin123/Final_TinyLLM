import os
import sys
import unicodedata
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))

from clean_corpus import clean, lead_byte_histogram  # noqa: E402

HEADER = "The Project Gutenberg eBook of Don Quijote\r\n\r\n*** START OF THE PROJECT GUTENBERG EBOOK DON QUIJOTE ***\r\n"
FOOTER = "\r\n*** END OF THE PROJECT GUTENBERG EBOOK DON QUIJOTE ***\r\nLicencia y otros textos.\r\n"


def wrap(body):
    return "﻿" + HEADER + body + FOOTER


class CleanCorpusTest(unittest.TestCase):
    def test_quita_cabecera_y_pie(self):
        out = clean(wrap("En un lugar de la Mancha"))
        self.assertEqual(out, "En un lugar de la Mancha\n")

    def test_une_cortes_de_linea_dentro_del_parrafo(self):
        body = "En un lugar de la Mancha,\r\nde cuyo nombre no quiero\r\nacordarme.\r\n\r\n\r\nNo ha mucho tiempo."
        out = clean(wrap(body))
        self.assertEqual(out, "En un lugar de la Mancha, de cuyo nombre no quiero acordarme.\nNo ha mucho tiempo.\n")

    def test_colapsa_espacios_y_recorta_bordes(self):
        out = clean(wrap("   hidalgo \t de  los\r\n   de lanza   "))
        self.assertEqual(out, "hidalgo de los de lanza\n")

    def test_normaliza_a_nfc(self):
        decomposed = unicodedata.normalize("NFD", "rocín ñoño")
        self.assertNotEqual(decomposed, "rocín ñoño")
        out = clean(wrap(decomposed))
        self.assertEqual(out, "rocín ñoño\n")
        self.assertEqual("í".encode("utf-8")[0], 0xC3)

    def test_sin_marcas_es_error(self):
        with self.assertRaises(ValueError):
            clean("texto sin marcas de Gutenberg")

    def test_histograma_de_bytes_iniciales(self):
        counts = lead_byte_histogram("á¿—a")
        self.assertEqual(counts, {0xC3: 1, 0xC2: 1, 0xE2: 1})


if __name__ == "__main__":
    unittest.main()
