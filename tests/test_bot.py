"""Unit tests for the official Skyjo engine and Profi (D6+S4) / Godmode AI."""

from __future__ import annotations

import copy
import random
import unittest

from skyjo_bot import (
    Action,
    CARD_DISTRIBUTION,
    CardCell,
    PROFI_V4_FULL,
    Phase,
    TOTAL_DECK_CARDS,
    apply_action,
    choose_bot_action,
    create_deck,
    create_game_state,
    get_bot_config,
    sanitize_state_for_player,
    start_new_round,
    update_pairwise_elo,
)


class TestSkyjoEngineAndBot(unittest.TestCase):
    def test_official_150_card_deck(self) -> None:
        deck = create_deck(random.Random(42).random)
        self.assertEqual(len(deck), TOTAL_DECK_CARDS)
        for val, expected in CARD_DISTRIBUTION:
            self.assertEqual(deck.count(val), expected)

    def test_triple_discard_ordering(self) -> None:
        state = create_game_state(
            [{"id": "p1", "name": "A"}, {"id": "p2", "name": "B"}],
            {"end_mode": "points", "target_points": 100},
            random.Random(1).random,
        )
        state.phase = Phase.CHOOSE_DRAW
        state.active_player_index = 0
        state.players[0].setup_flips_done = 2
        state.players[1].setup_flips_done = 2
        for i in range(12):
            state.players[0].board[i] = CardCell(value=(i // 4) + 1, revealed=(i not in (8, 11)))
        state.players[0].board[0] = CardCell(value=9, revealed=True)
        state.players[0].board[4] = CardCell(value=9, revealed=True)
        state.players[0].board[8] = CardCell(value=5, revealed=False)
        state.discard_pile = [9]

        self.assertTrue(apply_action(state, "p1", Action("draw_discard"))["ok"])
        self.assertTrue(apply_action(state, "p1", Action("swap_card", 8))["ok"])

        for idx in (0, 4, 8):
            self.assertTrue(state.players[0].board[idx].removed)
        self.assertEqual(state.discard_pile[-4:], [5, 9, 9, 9])

    def test_doubling_rule_positive_vs_negative(self) -> None:
        # Positive tie -> ender MUST double
        s1 = create_game_state([{"id": "p1"}, {"id": "p2"}], rng=random.Random(2).random)
        s1.phase = Phase.MUST_FLIP
        s1.active_player_index = 0
        vals10 = [1, 1, 1, 1, 2, 2, 1, 1, 0, 0, 0, 0]
        for p in s1.players:
            p.board = [CardCell(value=v, revealed=(i != 11)) for i, v in enumerate(vals10)]
        self.assertTrue(apply_action(s1, "p1", Action("flip_card", 11))["ok"])
        s1.deck.append(12)
        self.assertTrue(apply_action(s1, "p2", Action("draw_deck"))["ok"])
        self.assertTrue(apply_action(s1, "p2", Action("discard_drawn"))["ok"])
        self.assertTrue(apply_action(s1, "p2", Action("flip_card", 11))["ok"])
        self.assertEqual(s1.phase, Phase.ROUND_OVER)
        self.assertTrue(s1.players[0].last_round_doubled)
        self.assertEqual(s1.players[0].last_round_score, 20)

        # Negative score -> NEVER double
        s2 = create_game_state([{"id": "p1"}, {"id": "p2"}], rng=random.Random(3).random)
        s2.phase = Phase.MUST_FLIP
        s2.active_player_index = 0
        s2.players[0].board = [CardCell(value=(-2 if i == 0 else 0), revealed=(i != 11), removed=(1 <= i <= 10)) for i in range(12)]
        s2.players[1].board = [CardCell(value=(-2 if i in (0, 1) else 0), revealed=(i != 11), removed=(2 <= i <= 10)) for i in range(12)]
        self.assertTrue(apply_action(s2, "p1", Action("flip_card", 11))["ok"])
        s2.deck.append(12)
        self.assertTrue(apply_action(s2, "p2", Action("draw_deck"))["ok"])
        self.assertTrue(apply_action(s2, "p2", Action("discard_drawn"))["ok"])
        self.assertTrue(apply_action(s2, "p2", Action("flip_card", 11))["ok"])
        self.assertFalse(s2.players[0].last_round_doubled)
        self.assertEqual(s2.players[0].last_round_score, -2)

    def test_profi_expectimax_d6_s4_and_fair_godmode(self) -> None:
        # 1. Expectimax: clean midgame board (4 hidden) takes 1 from discard; open 12 rejects 7 from discard
        s = create_game_state([{"id": "me"}, {"id": "opp"}], rng=random.Random(4).random)
        s.phase = Phase.CHOOSE_DRAW
        s.active_player_index = 0
        s.discard_pile = [1]
        s.players[0].board = [CardCell(value=v, revealed=(i < 8)) for i, v in enumerate([0, 1, 1, 2, 2, 0, 1, 2, 5, 4, 10, 11])]
        self.assertEqual(choose_bot_action(s, "me", "profi").type, "draw_discard")

        s.discard_pile = [7]
        s.players[0].board[0] = CardCell(value=12, revealed=True)
        self.assertEqual(choose_bot_action(s, "me", "profi").type, "draw_deck")

        # 2. Fair Godmode never peeks at hidden card values
        s_a = copy.deepcopy(s)
        s_b = copy.deepcopy(s)
        s_a.discard_pile = [4]
        s_b.discard_pile = [4]
        for i in range(8, 12):
            s_a.players[0].board[i].value = -2
            s_b.players[0].board[i].value = 12
        self.assertEqual(
            choose_bot_action(s_a, "me", "godmode", lambda: 0.5),
            choose_bot_action(s_b, "me", "godmode", lambda: 0.5),
        )
        # Also works identically on sanitized (hidden value=None) state!
        self.assertEqual(
            choose_bot_action(sanitize_state_for_player(s_a), "me", "godmode", lambda: 0.5),
            choose_bot_action(s_a, "me", "godmode", lambda: 0.5),
        )

        # 3. D6 Early-Game Tempo: open 10 & 1 with 10 hidden cards + drawn 8 -> discard & flip!
        early = create_game_state([{"id": "me"}, {"id": "opp"}], rng=random.Random(5).random)
        early.phase = Phase.DECIDE_DRAWN
        early.active_player_index = 0
        early.drawn_card = 8
        early.players[0].board = [CardCell(value=v, revealed=(i in (1, 7))) for i, v in enumerate([5, 10, 6, 4, 3, 7, 2, 1, 9, 8, 5, 4])]
        self.assertEqual(choose_bot_action(early, "me", "profi").type, "discard_drawn")

        # Late game (2 hidden left): 8 onto open 10 IS swapped!
        late = copy.deepcopy(early)
        late.players[0].board = [CardCell(value=v, revealed=(i < 10)) for i, v in enumerate([2, 10, 1, 3, 2, 0, 1, 1, 2, 0, 5, 4])]
        act_late = choose_bot_action(late, "me", "profi")
        self.assertEqual(act_late, Action("swap_card", 1))

        # 4. S4 High-Pair Building: [1,2,?,0, 7,2,8,?, ?,11,7,?] + drawn 8 -> swap onto open 7 (idx 10) for [?,8,8]!
        pair_s = create_game_state([{"id": "me"}, {"id": "opp"}], rng=random.Random(6).random)
        pair_s.phase = Phase.DECIDE_DRAWN
        pair_s.active_player_index = 0
        pair_s.drawn_card = 8
        pair_s.players[0].board = [
            CardCell(value=v, revealed=(i not in (2, 7, 8, 11)))
            for i, v in enumerate([1, 2, 5, 0, 7, 2, 8, 4, 3, 11, 7, 6])
        ]
        self.assertEqual(choose_bot_action(pair_s, "me", "profi"), Action("swap_card", 10))

    def test_4_tier_hierarchy_and_adaptive(self) -> None:
        rng = random.Random(123).random
        totals = {"easy": 0, "medium": 0, "profi": 0, "godmode": 0}
        games = 40
        for _ in range(games):
            st = create_game_state(
                [
                    {"id": "easy", "bot_difficulty": "easy"},
                    {"id": "medium", "bot_difficulty": "medium"},
                    {"id": "profi", "bot_difficulty": "profi"},
                    {"id": "godmode", "bot_difficulty": "godmode"},
                ],
                {"end_mode": "points", "target_points": 100},
                rng,
            )
            steps = 0
            while st.phase != Phase.GAME_OVER and steps < 5000:
                steps += 1
                if st.phase == Phase.ROUND_OVER:
                    start_new_round(st, rng)
                    continue
                actor = (
                    next(p for p in st.players if p.setup_flips_done < 2)
                    if st.phase == Phase.SETUP_FLIP
                    else st.players[st.active_player_index]
                )
                act = choose_bot_action(st, actor.id, actor.bot_difficulty, rng)
                self.assertIsNotNone(act)
                self.assertTrue(apply_action(st, actor.id, act, rng)["ok"])
            self.assertEqual(st.phase, Phase.GAME_OVER)
            for p in st.players:
                totals[p.id] += p.total_score

        self.assertLess(totals["profi"], totals["easy"])
        self.assertLess(totals["godmode"], totals["easy"])
        self.assertEqual(get_bot_config("adaptive:1.0").two_ply_weight, 0.80)
        self.assertEqual(get_bot_config("adaptive:1.0").three_ply_gamma, 0.15)
        self.assertTrue(get_bot_config("adaptive:1.0").use_exact_endgame)
        self.assertEqual(get_bot_config("adaptive:1.0").exact_denial_weight, 0.85)
        # Continuous 5-stage Taktik-Curriculum invariants
        cfg_600 = get_bot_config("elo:600")
        cfg_1150 = get_bot_config("elo:1150")
        cfg_1500 = get_bot_config("elo:1500")
        self.assertGreater(cfg_600.hidden_value_normal, 6.0)
        self.assertGreater(cfg_600.noise, 1.0)
        self.assertEqual(cfg_1150.noise, 0.0)
        self.assertEqual(cfg_1500.noise, 0.0)
        self.assertEqual(cfg_1500.early_high_card_discount, PROFI_V4_FULL.early_high_card_discount)
        self.assertEqual(cfg_1500.buffer_penalty_weight, PROFI_V4_FULL.buffer_penalty_weight)
        self.assertEqual(cfg_1500.denial_scale, 1.0)
        self.assertEqual(cfg_1500.expectimax_blend, 1.0)
        # Pairwise Elo update sanity check (win vs stronger raises Elo, loss vs weaker lowers Elo)
        win_res = update_pairwise_elo(1000, my_score=35, opponent_scores=[70, 82, 95], opponent_difficulties=["elo:1250", "elo:1250", "elo:1250"], games_played=10)
        loss_res = update_pairwise_elo(1000, my_score=105, opponent_scores=[40, 55, 60], opponent_difficulties=["elo:800", "elo:800", "elo:800"], games_played=10)
        self.assertGreater(win_res["delta"], 0)
        self.assertLess(loss_res["delta"], 0)


if __name__ == "__main__":
    unittest.main()
