"""
A8: cada muerte se cuenta una sola vez, al reaparecer el monstruo. Sin juego: la vida se inyecta.
"""
import os
import sys
import unittest
from unittest import mock

import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.utils.reward_extractor import RewardExtractor

FRAME = np.zeros((720, 1280, 3), dtype=np.uint8)


def count_kills(hp_values, dead_text=None, is_boss_zone=False):
    """Pasa una serie de lecturas de vida por compute_reward (modo en vivo) y cuenta las muertes."""
    ext = RewardExtractor(mock_mode=False)
    ext.reset(initial_hp=hp_values[0])
    dead_text = dead_text or [False] * len(hp_values)
    kills = 0
    with mock.patch.object(ext, "extract_hp", side_effect=hp_values[1:]), \
         mock.patch.object(ext, "detect_monster_dead_text", side_effect=dead_text[1:]):
        for _ in hp_values[1:]:
            _, info = ext.compute_reward(FRAME, action=0, is_boss_zone=is_boss_zone)
            kills += int(info["monster_killed"])
    return kills


class TestKillCounting(unittest.TestCase):

    def test_zero_then_respawn_is_one_kill(self):
        # Antes: +5 al llegar a cero y +5 otra vez al reaparecer
        self.assertEqual(count_kills([1.0, 0.6, 0.2, 0.02, 1.0, 1.0]), 1)

    def test_two_monsters_two_kills(self):
        self.assertEqual(count_kills([1.0, 0.4, 0.01, 1.0, 0.5, 0.03, 0.0, 1.0]), 2)

    def test_death_between_captures_counts_once(self):
        self.assertEqual(count_kills([1.0, 0.6, 0.3, 1.0, 1.0]), 1)

    def test_flicker_from_mid_hp_is_not_a_kill(self):
        self.assertEqual(count_kills([1.0, 0.6, 0.95, 0.6, 0.95, 0.6]), 0)

    def test_boss_timeout_refill_is_not_a_kill(self):
        self.assertEqual(count_kills([1.0, 0.5, 0.3, 1.0], is_boss_zone=True), 0)

    def test_dead_text_seen_several_steps_pays_once(self):
        hp = [1.0, 0.5, 0.5, 0.5, 1.0, 1.0]
        dead = [False, True, True, True, False, False]
        self.assertEqual(count_kills(hp, dead_text=dead), 1)


if __name__ == "__main__":
    unittest.main()
