"""
A3: el detector de popups solo acepta una X blanca sobre un círculo rojo, fuera de las zonas con
botones fijos, y el entorno solo hace clic si la X sigue quieta en una segunda captura.
Imágenes sintéticas: sin juego.
"""
import os
import sys
import unittest
from unittest import mock

import cv2
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.environments import clicker_heroes_env as env_mod
from src.environments.clicker_heroes_env import ClickerHeroesEnv
from src.utils.input_controller import InputController
from src.utils.smart_vision import SmartVisionController

W, H = 2560, 1440
RED = (230, 30, 30)
WHITE = (255, 255, 255)


def background():
    return np.full((H, W, 3), (40, 60, 90), dtype=np.uint8)


def draw_close_button(frame, x_rel, y_rel, radius=30, symbol="x"):
    cx, cy = int(x_rel * W), int(y_rel * H)
    cv2.circle(frame, (cx, cy), radius, RED, -1)
    d = int(radius * 0.5)
    if symbol == "x":
        cv2.line(frame, (cx - d, cy - d), (cx + d, cy + d), WHITE, 6)
        cv2.line(frame, (cx - d, cy + d), (cx + d, cy - d), WHITE, 6)
    elif symbol == "+":
        cv2.line(frame, (cx - d, cy), (cx + d, cy), WHITE, 6)
        cv2.line(frame, (cx, cy - d), (cx, cy + d), WHITE, 6)
    elif symbol == "blob":
        cv2.circle(frame, (cx - d // 2, cy - d // 2), d // 2, WHITE, -1)  # brillo
    return frame


class TestPopupDetector(unittest.TestCase):

    def setUp(self):
        self.sv = SmartVisionController()

    def test_real_x_is_detected(self):
        found = self.sv.detect_popup_close_button(draw_close_button(background(), 0.79, 0.12))
        self.assertIsNotNone(found)
        self.assertAlmostEqual(found[0], 0.79, delta=0.01)
        self.assertAlmostEqual(found[1], 0.12, delta=0.01)

    def test_plus_sign_is_not_x(self):
        self.assertIsNone(self.sv.detect_popup_close_button(draw_close_button(background(), 0.6, 0.3, symbol="+")))

    def test_red_blob_with_highlight_is_not_x(self):
        self.assertIsNone(self.sv.detect_popup_close_button(draw_close_button(background(), 0.6, 0.3, symbol="blob")))

    def test_ascension_portal_column_is_excluded(self):
        self.assertIsNone(self.sv.detect_popup_close_button(draw_close_button(background(), 0.972, 0.355)))

    def test_lower_half_is_excluded(self):
        self.assertIsNone(self.sv.detect_popup_close_button(draw_close_button(background(), 0.6, 0.75)))


class TestPopupNeedsTwoFrames(unittest.TestCase):

    def make_env(self, frames):
        env = ClickerHeroesEnv(mock_mode=True)
        env.reset()
        env.mock_mode = False
        it = iter(frames)
        last = {"f": frames[-1]}

        def capture():
            try:
                last["f"] = next(it)
            except StopIteration:
                pass
            return last["f"]

        env.last_raw_rgb = capture()
        env.screen_capture.capture_raw_rgb = capture
        sv = env.smart_vision
        sv.is_on_wrong_tab = lambda f: False
        sv.detect_zone_number_from_screen = lambda f: None
        sv.is_auto_progression_off = lambda f: False
        sv.detect_boss_timer = lambda f: False
        env.reward_extractor.detect_monster_dead_text = lambda f: False
        env.input_controller.click = mock.Mock(return_value=(0, 0))
        env.input_controller.execute_action = mock.Mock(return_value=None)
        return env

    def run_step(self, env):
        with mock.patch.object(env_mod, "save_debug_capture"), mock.patch.object(env_mod.time, "sleep"):
            env.step(InputController.ACTION_NOOP)

    def test_still_popup_is_clicked(self):
        popup = draw_close_button(background(), 0.79, 0.12)
        env = self.make_env([popup, popup, background()])
        self.run_step(env)
        env.input_controller.click.assert_called_once()
        x, y = env.input_controller.click.call_args.args[:2]
        self.assertAlmostEqual(x, 0.79, delta=0.01)

    def test_moving_thing_is_not_clicked(self):
        env = self.make_env([draw_close_button(background(), 0.60, 0.30),
                             draw_close_button(background(), 0.66, 0.30),
                             background()])
        self.run_step(env)
        env.input_controller.click.assert_not_called()


if __name__ == "__main__":
    unittest.main()
