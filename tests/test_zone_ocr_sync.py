"""
M4: un OCR que se equivoca siempre igual no puede fijar una zona falsa, pagar un récord falso,
dejar la IA atascada ni activar el candado. Lecturas de OCR simuladas: sin juego.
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


def make_env(zone, alt_reading=None):
    env = ClickerHeroesEnv(mock_mode=True)
    env.reset()
    env.mock_mode = False
    env.current_zone = zone
    env.max_zone_reached = zone
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    env.last_raw_rgb = frame
    env.screen_capture.capture_raw_rgb = lambda: frame
    sv = env.smart_vision
    sv.find_popup_close_candidates = lambda f: []
    sv.is_on_wrong_tab = lambda f: False
    sv.is_auto_progression_off = lambda f: False
    sv.detect_boss_timer = lambda f: False
    sv.read_zone_number_alt = lambda f: alt_reading
    env.reward_extractor.detect_monster_dead_text = lambda f: False
    env.input_controller.click = mock.Mock(return_value=(0, 0))
    env.input_controller.execute_action = mock.Mock(return_value=None)
    return env


def feed(env, readings):
    """Da una lectura de OCR por paso; devuelve la suma de premios por zona (sin el resto)."""
    total = 0.0
    with mock.patch.object(env_mod.time, "sleep"):
        for value in readings:
            env.smart_vision.detect_zone_number_from_screen = lambda f, v=value: v
            env.current_step = 0  # que lea el OCR en este paso
            before = env.max_zone_reached
            _, reward, _, _, _ = env.step(InputController.ACTION_NOOP)
            if env.max_zone_reached != before or reward > 10:
                total += reward
    return total


class TestZoneOcrSync(unittest.TestCase):

    def test_small_advance_pays_record(self):
        env = make_env(20)
        paid = feed(env, [21, 21])
        self.assertEqual(env.current_zone, 21)
        self.assertEqual(env.max_zone_reached, 21)
        self.assertGreater(paid, 19)  # +20 (menos el castigo por paso)

    def test_stable_wrong_big_jump_is_ignored(self):
        env = make_env(20, alt_reading=14)  # la segunda lectura no coincide
        paid = feed(env, [140] * 8)
        self.assertEqual(env.current_zone, 20)
        self.assertEqual(env.max_zone_reached, 20)
        self.assertLess(paid, 10)

    def test_double_checked_big_jump_resyncs_without_reward(self):
        env = make_env(20, alt_reading=140)
        paid = feed(env, [140] * 4)
        self.assertEqual(env.current_zone, 140)
        self.assertEqual(env.max_zone_reached, 140)
        self.assertLess(paid, 10)  # sin +20/+200 por el salto

    def test_boss_failure_activates_lock(self):
        env = make_env(25)
        feed(env, [24, 24])
        self.assertEqual(env.current_zone, 24)
        self.assertTrue(env.advance_locked)

    def test_other_drop_from_boss_zone_is_not_boss_failure(self):
        env = make_env(25)  # antes: cualquier bajada desde zona de jefe activaba el candado
        feed(env, [21, 21])
        self.assertEqual(env.current_zone, 25)
        self.assertFalse(env.advance_locked)

    def test_false_zone_can_be_corrected_down(self):
        # Zona falsa 23 (no múltiplo de 5): antes las lecturas correctas menores se descartaban siempre
        env = make_env(23, alt_reading=7)
        feed(env, [7] * 4)
        self.assertEqual(env.current_zone, 7)
        self.assertEqual(env.max_zone_reached, 7)
        self.assertFalse(env.advance_locked)


if __name__ == "__main__":
    unittest.main()
