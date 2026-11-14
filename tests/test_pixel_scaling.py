"""
M11: los umbrales de píxeles se escalan con el tamaño de la ventana (ajustados a 2560x1440).
"""
import os
import sys
import unittest

import cv2
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.utils.smart_vision import px_area, px_len, SmartVisionController


class TestPixelScaling(unittest.TestCase):

    def test_reference_size_keeps_original_values(self):
        for value in (10, 18, 25, 30, 50, 90, 150, 800):
            self.assertEqual(px_area(value, 1440, 2560), value)
        self.assertEqual(px_len(15, 2560), 15)

    def test_half_size_scales(self):
        self.assertAlmostEqual(px_area(800, 720, 1280), 200)
        self.assertEqual(px_len(15, 1280), 8)

    def test_upgrade_button_found_at_both_sizes(self):
        """Un mismo botón azul, dibujado en proporción, se detecta a 2560x1440 y a 1280x720."""
        sv = SmartVisionController()
        for w, h in ((2560, 1440), (1280, 720)):
            frame = np.zeros((h, w, 3), dtype=np.uint8)
            x1, x2 = int(0.05 * w), int(0.14 * w)
            y1, y2 = int(0.45 * h), int(0.53 * h)
            frame[y1:y2, x1:x2] = (40, 150, 255)  # azul brillante en RGB
            found = sv.detect_buyable_upgrade_buttons(frame)
            self.assertEqual(len(found), 1, f"{w}x{h}")


if __name__ == "__main__":
    unittest.main()
