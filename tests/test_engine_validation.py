"""Invalid setups and moves are rejected instead of crashing or hanging a game."""

from __future__ import annotations

import random
import unittest

from skyjo_bot import Action, Phase, apply_action, create_game_state, start_new_round


def players(n: int) -> list[dict[str, str]]:
    return [{"id": f"p{i}"} for i in range(n)]


class TestEngineValidation(unittest.TestCase):
    def test_player_count_and_unique_ids(self) -> None:
        for n in (0, 1, 9, 13):
            with self.subTest(players=n), self.assertRaises(ValueError):
                create_game_state(players(n))
        for n in (2, 8):
            self.assertEqual(len(create_game_state(players(n)).players), n)
        with self.assertRaises(ValueError):
            create_game_state([{"id": "same"}, {"id": "same"}])

    def test_malformed_cell_index_is_rejected_in_every_phase(self) -> None:
        for phase, move in (
            (Phase.SETUP_FLIP, "setup_flip"),
            (Phase.PLACE_DISCARD, "swap_card"),
            (Phase.DECIDE_DRAWN, "swap_card"),
            (Phase.MUST_FLIP, "flip_card"),
        ):
            for bad in (None, -1, 12, 1.5, "1", True):
                with self.subTest(phase=phase, cell_index=bad):
                    state = create_game_state(players(2), rng=random.Random(1).random)
                    state.phase = phase
                    state.drawn_card = 5
                    self.assertFalse(apply_action(state, "p0", Action(move, bad))["ok"])
                    self.assertEqual(state.phase, phase)

    def test_new_round_only_after_round_over(self) -> None:
        state = create_game_state(players(2))
        for phase in (Phase.SETUP_FLIP, Phase.CHOOSE_DRAW, Phase.GAME_OVER):
            state.phase = phase
            with self.subTest(phase=phase), self.assertRaises(ValueError):
                start_new_round(state)
        state.phase = Phase.ROUND_OVER
        self.assertEqual(start_new_round(state).round_number, 2)


if __name__ == "__main__":
    unittest.main()
