"""
M9: sin oro (todos los botones +NV grises) no es "pestaña incorrecta"; y el clic de vuelta solo
se hace si se ve varios pasos seguidos, con espera después. Imágenes sintéticas: sin juego.
"""
import os
import sys
import unittest
from unittest import mock

import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.environments import clicker_heroes_env as env_mod
from src.environments.clicker_heroes_env import ClickerHeroesEnv
from src.utils.input_controller import InputController
from src.utils.smart_vision import SmartVisionController

W, H = 2560, 1440


def panel_with_buttons(color):
    frame = np.full((H, W, 3), (200, 170, 120), dtype=np.uint8)  # pergamino
    for top in (0.42, 0.56, 0.70, 0.84):
        y1, y2 = int(top * H), int((top + 0.08) * H)
        frame[y1:y2, int(0.05 * W):int(0.14 * W)] = color
    return frame


class TestWrongTabDetection(unittest.TestCase):

    def setUp(self):
        self.sv = SmartVisionController()

    def test_blue_buttons_is_hero_tab(self):
        self.assertFalse(self.sv.is_on_wrong_tab(panel_with_buttons((40, 150, 255))))

    def test_grey_buttons_without_gold_is_hero_tab(self):
        self.assertFalse(self.sv.is_on_wrong_tab(panel_with_buttons((100, 100, 100))))

    def test_no_buttons_is_wrong_tab(self):
        frame = np.full((H, W, 3), (200, 170, 120), dtype=np.uint8)
        self.assertTrue(self.sv.is_on_wrong_tab(frame))


class TestWrongTabStreak(unittest.TestCase):

    def test_click_only_after_streak_then_cooldown(self):
        env = ClickerHeroesEnv(mock_mode=True)
        env.reset()
        env.mock_mode = False
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        env.last_raw_rgb = frame
        env.screen_capture.capture_raw_rgb = lambda: frame
        sv = env.smart_vision
        sv.find_popup_close_candidates = lambda f: []
        sv.is_on_wrong_tab = lambda f: True
        sv.detect_zone_number_from_screen = lambda f: None
        sv.is_auto_progression_off = lambda f: False
        sv.detect_boss_timer = lambda f: False
        env.reward_extractor.detect_monster_dead_text = lambda f: False
        env.input_controller.click = mock.Mock(return_value=(0, 0))
        env.input_controller.execute_action = mock.Mock(return_value=None)

        with mock.patch.object(env_mod, "save_debug_capture"), mock.patch.object(env_mod.time, "sleep"):
            clicks_per_step = []
            for _ in range(40):
                before = env.input_controller.click.call_count
                env.step(InputController.ACTION_NOOP)
                clicks_per_step.append(env.input_controller.click.call_count - before)

        self.assertEqual(clicks_per_step[:3], [0, 0, 1])  # actúa al tercer paso seguido
        self.assertEqual(sum(clicks_per_step), 2)        # y luego espera 30 pasos


if __name__ == "__main__":
    unittest.main()
