"""
M6: tope del multiplicador, scroll solo si el contenido se desplaza, y profundidad que no vuelve a 0 en vivo.
Imágenes sintéticas: sin juego.
"""
import os
import sys
import unittest

import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.utils.smart_vision import SmartVisionController
from src.environments.clicker_heroes_env import ClickerHeroesEnv
from src.utils.input_controller import InputController


def fake_panel(height=900, width=1000, seed=0):
    """Panel con 'filas de héroe' distintas entre sí (bloques de colores al azar)."""
    rng = np.random.default_rng(seed)
    img = np.zeros((height, width, 3), dtype=np.uint8)
    for top in range(0, height, 30):
        img[top:top + 30] = rng.integers(0, 255, size=(1, 1, 3))
        x = int(rng.integers(0, width - 200))
        img[top + 5:top + 25, x:x + 200] = rng.integers(0, 255, size=3)
    return img


class TestPanelShift(unittest.TestCase):

    def setUp(self):
        self.tall = fake_panel(height=1500)
        self.before = self.tall[:900]

    def test_scroll_down_detected(self):
        after = self.tall[240:1140]  # el contenido sube 240 filas
        shift = SmartVisionController.panel_vertical_shift(self.before, after)
        self.assertGreater(shift, 150)

    def test_scroll_up_detected(self):
        before = self.tall[240:1140]
        after = self.tall[:900]
        self.assertLess(SmartVisionController.panel_vertical_shift(before, after), -150)

    def test_button_color_change_is_not_scroll(self):
        after = self.before.copy()
        after[300:420, 50:350] = (40, 120, 255)  # un botón cambia de color
        self.assertEqual(SmartVisionController.panel_vertical_shift(self.before, after), 0)

    def test_identical_is_not_scroll(self):
        self.assertEqual(SmartVisionController.panel_vertical_shift(self.before, self.before.copy()), 0)


class TestUpgradeRewardCap(unittest.TestCase):

    def test_multiplier_has_cap(self):
        env = ClickerHeroesEnv(mock_mode=True)
        env.reset()
        self.assertEqual(env.max_rewarded_scroll_depth, 3)
        self.assertAlmostEqual(1.0 + min(14, env.max_rewarded_scroll_depth) * 1.5, 5.5)

    def test_scroll_depth_kept_across_live_reset(self):
        env = ClickerHeroesEnv(mock_mode=True)
        env.reset()
        env.scroll_depth = 4
        env.reset()
        self.assertEqual(env.scroll_depth, 0)  # mock: se reinicia
        env.mock_mode = False
        env.scroll_depth = 4
        env.screen_capture.capture_raw_rgb = lambda: np.zeros((720, 1280, 3), dtype=np.uint8)
        env.smart_vision.detect_zone_number_from_screen = lambda f: None
        env.smart_vision.is_auto_progression_off = lambda f: False
        env.reset()
        self.assertEqual(env.scroll_depth, 4)  # en vivo: la lista sigue donde estaba


if __name__ == "__main__":
    unittest.main()
