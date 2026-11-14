"""
A4: la ascensión forzada solo reinicia el estado si, tras la macro, el OCR lee zona <= 5. No da premio.
Todo simulado: el entorno se crea en mock y se fuerza la rama "en vivo" con funciones falsas.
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


def make_stuck_env():
    env = ClickerHeroesEnv(mock_mode=True)
    env.reset()
    env.mock_mode = False  # forzar la rama en vivo
    env.max_zone_reached = 140
    env.current_zone = 140
    env.global_steps_stuck = 400
    env.advance_locked = True
    env.upgrades_purchased_since_retreat = 3
    env.zone_detection_history = [140, 140, 140]
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    env.last_raw_rgb = frame
    env.screen_capture.capture_raw_rgb = lambda: frame
    sv = env.smart_vision
    sv.detect_popup_close_button = lambda f: None
    sv.is_on_wrong_tab = lambda f: False
    sv.detect_hero_souls_to_ascend = lambda f: 24
    sv.is_auto_progression_off = lambda f: False
    env.input_controller.force_ascension = mock.Mock()
    return env


class TestForcedAscension(unittest.TestCase):

    def test_confirmed_ascension_resets_state_without_bonus(self):
        env = make_stuck_env()
        env.smart_vision.detect_zone_number_from_screen = lambda f: 1
        with mock.patch.object(env_mod.time, "sleep"):
            _, reward, _, _, info = env.step(InputController.ACTION_NOOP)
        env.input_controller.force_ascension.assert_called_once()
        self.assertEqual(reward, 0.0)
        self.assertTrue(info["ascended"])
        self.assertEqual(env.max_zone_reached, 1)
        self.assertEqual(env.current_zone, 1)
        self.assertFalse(env.advance_locked)
        self.assertEqual(env.upgrades_purchased_since_retreat, 0)
        self.assertEqual(env.zone_detection_history, [])
        self.assertEqual(env.current_step, 1)

    def test_failed_ascension_keeps_state_and_waits(self):
        env = make_stuck_env()
        env.smart_vision.detect_zone_number_from_screen = lambda f: 140
        with mock.patch.object(env_mod.time, "sleep"):
            _, reward, _, _, info = env.step(InputController.ACTION_NOOP)
        self.assertEqual(reward, 0.0)
        self.assertFalse(info["ascended"])
        self.assertEqual(env.max_zone_reached, 140)  # no se paga otra vez como récord
        self.assertTrue(env.advance_locked)
        self.assertEqual(env.global_steps_stuck, 0)  # espera otros 300 pasos


if __name__ == "__main__":
    unittest.main()
