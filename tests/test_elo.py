"""Elo updates must match the real result and the strength a bot really plays at."""

from __future__ import annotations

import unittest

from skyjo_bot import get_bot_config, update_pairwise_elo
from skyjo_bot.skill_curriculum import difficulty_to_elo


class TestElo(unittest.TestCase):
    def test_result_counts_without_difficulties(self) -> None:
        lost = update_pairwise_elo(1000, my_score=105, opponent_scores=[40, 55, 60])
        won = update_pairwise_elo(1000, my_score=20, opponent_scores=[40, 55, 60])
        self.assertLess(lost["delta"], 0)
        self.assertGreater(won["delta"], 0)

    def test_mismatched_lists_are_an_error(self) -> None:
        with self.assertRaises(ValueError):
            update_pairwise_elo(1000, my_score=105, opponent_scores=[40, 55], opponent_difficulties=["profi"])

    def test_rating_matches_played_strength(self) -> None:
        for tag in ("easy", "medium", "tactician", "hard", "expert", "elo:900", "adaptive:1150",
                    "adaptive:0.0", "adaptive:0.3", "adaptive:0.7", "adaptive:1.0", "unknown"):
            with self.subTest(tag=tag):
                self.assertEqual(difficulty_to_elo(tag), get_bot_config(tag).elo)


if __name__ == "__main__":
    unittest.main()
