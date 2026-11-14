"""
A9 (ancla estable): las filas de héroe no se mueven cuando los botones +NV cambian de azul a gris
(al gastar oro), ni por una mancha gris suelta. Imágenes sintéticas: sin juego.
"""
import os
import sys
import unittest

import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.utils.smart_vision import SmartVisionController

W, H = 2560, 1440
BLUE = (40, 150, 255)
GREY = (100, 100, 100)
ROWS = (0.455, 0.595, 0.735, 0.875)


def panel(colors, extra_grey_blob_y=None):
    frame = np.full((H, W, 3), (200, 170, 120), dtype=np.uint8)  # pergamino
    for row_y, color in zip(ROWS, colors):
        y1, y2 = int((row_y - 0.04) * H), int((row_y + 0.04) * H)
        frame[y1:y2, int(0.05 * W):int(0.14 * W)] = color
    if extra_grey_blob_y is not None:
        y1, y2 = int((extra_grey_blob_y - 0.04) * H), int((extra_grey_blob_y + 0.04) * H)
        frame[y1:y2, int(0.04 * W):int(0.15 * W)] = GREY
    return frame


class TestHeroRowsAnchor(unittest.TestCase):

    def setUp(self):
        self.sv = SmartVisionController()

    def assertRowsClose(self, a, b):
        self.assertEqual(len(a), len(b))
        for x, y in zip(a, b):
            self.assertAlmostEqual(x, y, delta=0.005)

    def test_rows_match_buttons(self):
        rows = self.sv.hero_rows_y(panel([BLUE, GREY, BLUE, GREY]))
        self.assertRowsClose(rows, list(ROWS))

    def test_rows_stable_when_buttons_turn_grey(self):
        before = self.sv.hero_rows_y(panel([GREY, BLUE, BLUE, GREY]))
        after = self.sv.hero_rows_y(panel([GREY, GREY, GREY, GREY]))  # se gastó el oro
        self.assertRowsClose(before, after)

    def test_stray_grey_blob_does_not_move_rows(self):
        clean = self.sv.hero_rows_y(panel([GREY, GREY, BLUE, GREY]))
        # Mancha gris entre la 2.ª y la 3.ª fila: antes podía ser el ancla si era el primer contorno
        noisy = self.sv.hero_rows_y(panel([GREY, GREY, BLUE, GREY], extra_grey_blob_y=0.66))
        self.assertRowsClose(clean, noisy)

    def test_no_buttons_uses_default_rows(self):
        frame = np.full((H, W, 3), (200, 170, 120), dtype=np.uint8)
        self.assertEqual(self.sv.hero_rows_y(frame), list(SmartVisionController.DEFAULT_HERO_ROWS))


if __name__ == "__main__":
    unittest.main()
