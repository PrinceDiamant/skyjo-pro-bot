"""Reproducible mirrored-deck benchmark for Skyjo Bot AI (Profi D6+S4 & Godmode).

Usage:
    PYTHONPATH=src python3 benchmarks/benchmark.py --pairs 200 --players 2
    PYTHONPATH=src python3 benchmarks/benchmark.py --pairs 100 --players 4
"""

from __future__ import annotations

import argparse
import math
import random
import time

from skyjo_bot import (
    BotConfig,
    Phase,
    apply_action,
    choose_bot_action,
    create_game_state,
    get_bot_config,
    start_new_round,
)

# Classical textbook baseline (5.07 hidden threshold, static discard threshold, no D6/S4/Expectimax)
TEXTBOOK_BASELINE = BotConfig(
    id="textbook",
    label="Textbook 5.07 Baseline",
    hidden_value_normal=5.07,
    discard_min_gain=2.5,
    use_expectimax_draw=False,
    two_ply_weight=0.0,
    three_ply_gamma=0.0,
    use_exact_endgame=False,
    exact_denial_weight=0.0,
    use_smart_hidden_tactics=False,
    early_high_card_discount=0.0,
    early_high_card_cap=4,
    early_flip_bonus=0.0,
    high_pair_build_scale=0.0,
    high_pair_break_scale=0.0,
    pair_third_slot_rate=0.0,
    triple_awareness=1.0,
    avoid_negative_triple=True,
    use_endgame_control=True,
    casual_endgame_restraint=False,
    use_match_strategy="none",
    use_next_player_denial=False,
    use_pair_synergy=False,
    noise=0.0,
)


def run_mirrored_matchup(
    hero_cfg: BotConfig,
    opp_cfg: BotConfig,
    num_players: int,
    pairs: int,
    target_points: int = 100,
) -> tuple[float, float, float]:
    """Run ``pairs * num_players`` seat-rotated mirrored-deck matches."""
    hero_wins = 0.0
    score_diff_sum = 0.0
    total_games = 0

    for p in range(pairs):
        for hero_seat in range(num_players):
            rng = random.Random(100_000 + p * 7919).random
            players = [
                {
                    "id": "hero" if i == hero_seat else f"opp_{i}",
                    "name": f"P{i}",
                    "bot_difficulty": "hero" if i == hero_seat else "opp",
                }
                for i in range(num_players)
            ]
            state = create_game_state(players, {"end_mode": "points", "target_points": target_points}, rng)
            safety = 0
            while state.phase != Phase.GAME_OVER and safety < 6000:
                safety += 1
                if state.phase == Phase.ROUND_OVER:
                    start_new_round(state, rng)
                    continue
                actor = (
                    next(pl for pl in state.players if pl.setup_flips_done < 2)
                    if state.phase == Phase.SETUP_FLIP
                    else state.players[state.active_player_index]
                )
                cfg = hero_cfg if actor.id == "hero" else opp_cfg
                act = choose_bot_action(state, actor.id, cfg, rng)
                assert act is not None
                apply_action(state, actor.id, act, rng)

            total_games += 1
            hero_score = state.players[hero_seat].total_score
            opp_avg = sum(pl.total_score for i, pl in enumerate(state.players) if i != hero_seat) / (num_players - 1)
            score_diff_sum += hero_score - opp_avg
            if "hero" in state.winners:
                hero_wins += 1.0 / len(state.winners)

    win_rate = (hero_wins / total_games) * 100.0
    expected = 100.0 / num_players
    se = math.sqrt((expected * (100.0 - expected)) / total_games)
    z_score = (win_rate - expected) / se
    return win_rate, z_score, score_diff_sum / total_games


def main() -> None:
    parser = argparse.ArgumentParser(description="Mirrored-deck Skyjo AI benchmark")
    parser.add_argument("--pairs", type=int, default=150, help="Number of mirrored deck sets per matchup")
    parser.add_argument("--players", type=int, default=2, choices=[2, 4], help="Players per game (2 or 4)")
    args = parser.parse_args()

    t0 = time.perf_counter()
    profi = get_bot_config("profi")
    godmode = get_bot_config("godmode")
    medium = get_bot_config("medium")
    easy = get_bot_config("easy")

    total_games = args.pairs * args.players
    print(f"Skyjo Mirrored-Deck Benchmark ({args.players}P, {total_games} games per matchup, 100-pt target)\n")

    matchups = [
        ("Profi (D6+S4) vs. Easy", profi, easy),
        ("Profi (D6+S4) vs. Medium", profi, medium),
        ("Profi (D6+S4) vs. Textbook 5.07", profi, TEXTBOOK_BASELINE),
        ("Godmode v3 (3-Ply) vs. Profi", godmode, profi),
        ("Godmode v3 (3-Ply) vs. Textbook", godmode, TEXTBOOK_BASELINE),
    ]
    for label, hero, opp in matchups:
        wr, z, diff = run_mirrored_matchup(hero, opp, args.players, args.pairs)
        print(f"  {label:<34} | WR: {wr:6.2f}% (z={z:+5.2f}) | Avg Score Diff: {diff:+6.2f} pts")

    print(f"\nCompleted in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
