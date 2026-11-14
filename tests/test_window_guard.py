"""
A1: las entradas solo van al juego si Clicker Heroes es la ventana activa.
Todo simulado: no se mueve el ratón ni se pulsan teclas.
"""
import os
import sys
import unittest
from unittest import mock

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.utils import input_controller as ic
from src.utils.input_controller import InputController
from src.utils.safety import global_emergency_listener, EmergencyStopException


class TestWindowGuard(unittest.TestCase):

    def setUp(self):
        global_emergency_listener.reset()
        self.region = {"top": 0, "left": 0, "width": 1000, "height": 500}
        self.ctrl = InputController(region=self.region, action_delay=0, mock_mode=False)

    def tearDown(self):
        global_emergency_listener.reset()

    def test_waits_until_game_is_in_front(self):
        answers = [None, None, dict(self.region)]
        with mock.patch.object(ic, "get_foreground_game_rect", side_effect=answers), \
             mock.patch.object(ic.time, "sleep") as fake_sleep, \
             mock.patch.object(ic.pydirectinput, "keyUp"), \
             mock.patch.object(ic.pydirectinput, "press") as fake_press:
            self.ctrl._press("a")
        self.assertEqual(fake_sleep.call_count, 2)  # esperó dos veces
        fake_press.assert_called_once_with("a")     # y luego pulsó

    def test_no_input_if_stopped_while_waiting(self):
        def other_window_then_esc():
            global_emergency_listener.request_stop()
            return None
        with mock.patch.object(ic, "get_foreground_game_rect", side_effect=other_window_then_esc), \
             mock.patch.object(ic.time, "sleep"), \
             mock.patch.object(ic.pydirectinput, "keyUp"), \
             mock.patch.object(ic.pydirectinput, "press") as fake_press:
            with self.assertRaises(EmergencyStopException):
                self.ctrl._press("a")
                self.ctrl._press("a")
        fake_press.assert_not_called()

    def test_region_follows_moved_window(self):
        moved = {"top": 50, "left": 100, "width": 1000, "height": 500}
        with mock.patch.object(ic, "get_foreground_game_rect", return_value=moved), \
             mock.patch.object(ic.time, "sleep"), \
             mock.patch.object(ic.pydirectinput, "moveTo") as fake_move, \
             mock.patch.object(ic.pydirectinput, "mouseDown"), \
             mock.patch.object(ic.pydirectinput, "mouseUp"):
            coords = self.ctrl.click(0.5, 0.5)
        self.assertEqual(self.region, moved)  # mismo diccionario, compartido con la captura
        self.assertEqual(coords, (600, 300))
        fake_move.assert_called_with(600, 300)

    def test_mock_mode_never_checks(self):
        ctrl = InputController(region=dict(self.region), mock_mode=True)
        with mock.patch.object(ic, "get_foreground_game_rect") as fake_rect:
            ctrl.click(0.5, 0.5)
            ctrl.execute_action(InputController.ACTION_NEXT_ZONE_PROGRESS)
        fake_rect.assert_not_called()


if __name__ == "__main__":
    unittest.main()
