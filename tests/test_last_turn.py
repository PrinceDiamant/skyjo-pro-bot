"""On the very last turn of a round only the own score counts."""

from __future__ import annotations

import random
import unittest

from skyjo_bot import Action, COLUMNS, DECK_EXPECTED_VALUE, Phase, choose_bot_action, create_game_state
from skyjo_bot.engine import clear_completed_columns


def expected_score(state, action: Action) -> float:
    board = state.players[0].board
    values = [0 if c.removed else c.value if c.revealed else DECK_EXPECTED_VALUE for c in board]
    known = [c.revealed for c in board]
    if action.type == "swap_card":
        values[action.cell_index] = state.drawn_card
        known[action.cell_index] = True
    total = sum(values)
    for col in COLUMNS:
        if all(known[i] for i in col) and len({values[i] for i in col}) == 1:
            total -= sum(values[i] for i in col)
    return total


class TestLastTurn(unittest.TestCase):
    def test_last_mover_always_minimises_own_score(self) -> None:
        rng = random.Random(3)
        for case in range(1000):
            state = create_game_state([{"id": "me"}, {"id": "opp"}], rng=rng.random)
            state.phase = Phase.DECIDE_DRAWN
            state.active_player_index = 0
            state.round_ender_index = 1
            state.final_turns_remaining = 1
            state.drawn_card = state.deck.pop()
            for cell in state.players[1].board:
                cell.revealed = True
            for cell in state.players[0].board:
                cell.revealed = rng.random() < 0.7
            clear_completed_columns(state, 0)
            board = state.players[0].board
            moves = [Action("swap_card", i) for i in range(12) if not board[i].removed]
            if any(not c.revealed for c in board):
                moves.append(Action("discard_drawn"))
            best = min(expected_score(state, m) for m in moves)
            for tier in ("profi", "godmode"):
                with self.subTest(case=case, tier=tier):
                    chosen = choose_bot_action(state, "me", tier)
                    self.assertAlmostEqual(expected_score(state, chosen), best)


if __name__ == "__main__":
    unittest.main()
