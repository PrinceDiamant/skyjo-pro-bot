"""Continuous 5-Stage Taktik-Curriculum & Empirical Pairwise Elo System for Skyjo.

Strictly separated from the pure Profi v4 core in `bot.py` so that:
- Pure Profi v4 (Elo 1500) remains 100% clean, readable, and bit-identical.
- Lower Elo bots progressively learn and smoothly blend real Skyjo tactics rather
  than simply injecting random noise onto Profi.
- Beginner imprecision (noise) exists ONLY below skill 0.38 (~1085 Elo) and drops
  strictly to 0.0 above that.
- Elo ratings are empirically calibrated via a 4-core Bradley-Terry tournament
  anchored at Profi v4 = 1500 (Naive <=4 beginner tactic ≈ 1065, Godmode v3.1 ≈ 1570).
"""

from __future__ import annotations

from dataclasses import replace
import math
from typing import TYPE_CHECKING, Optional, Sequence

if TYPE_CHECKING:
    from .bot import BotConfig

ELO_MIN: int = 600
ELO_PROFI: int = 1500
ELO_GODMODE: int = 1570
ELO_MAX_PLAYER: int = 1750
DEFAULT_PLAYER_ELO: int = 800

CALIBRATED_ELO_CURVE: tuple[tuple[float, float], ...] = (
    (0.0, 580.0),
    (0.1, 695.0),
    (0.2, 860.0),
    (0.3, 1010.0),
    (0.4, 1105.0),
    (0.5, 1245.0),
    (0.6, 1275.0),
    (0.7, 1365.0),
    (0.8, 1395.0),
    (0.9, 1473.0),
    (1.0, 1500.0),
)


def _clamp(x: float, lo: float, hi: float) -> float:
    if math.isnan(x) or math.isinf(x):
        return lo
    return max(lo, min(hi, float(x)))


def _clamp01(x: float) -> float:
    return _clamp(x, 0.0, 1.0)


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _ramp(skill: float, start: float, end: float) -> float:
    if end <= start:
        return 1.0 if skill >= end else 0.0
    return _clamp01((skill - start) / (end - start))


def clamp_curriculum_elo(raw_elo: float) -> int:
    return int(round(_clamp(raw_elo, float(ELO_MIN), float(ELO_PROFI))))


def clamp_player_elo(raw_elo: float) -> int:
    return int(round(_clamp(raw_elo, float(ELO_MIN), float(ELO_MAX_PLAYER))))


def elo_to_skill(raw_elo: float) -> float:
    elo = _clamp(raw_elo, CALIBRATED_ELO_CURVE[0][1], float(ELO_PROFI))
    for i in range(len(CALIBRATED_ELO_CURVE) - 1):
        sa, ea = CALIBRATED_ELO_CURVE[i]
        sb, eb = CALIBRATED_ELO_CURVE[i + 1]
        if elo <= eb:
            t = 0.0 if eb == ea else (elo - ea) / (eb - ea)
            return _clamp01(_lerp(sa, sb, t))
    return 1.0


def skill_to_elo(raw_skill: float) -> int:
    s = _clamp01(raw_skill)
    for i in range(len(CALIBRATED_ELO_CURVE) - 1):
        sa, ea = CALIBRATED_ELO_CURVE[i]
        sb, eb = CALIBRATED_ELO_CURVE[i + 1]
        if s <= sb:
            t = 0.0 if sb == sa else (s - sa) / (sb - sa)
            return int(round(_lerp(ea, eb, t)))
    return ELO_PROFI


def difficulty_to_elo(difficulty: str | BotConfig) -> int:
    if not isinstance(difficulty, str):
        if getattr(difficulty, "id", None) == "godmode" or getattr(difficulty, "id", None) == "expert":
            return ELO_GODMODE
        elo = getattr(difficulty, "elo", None)
        if isinstance(elo, (int, float)):
            return int(round(elo))
        sv = getattr(difficulty, "skill_value", None)
        if isinstance(sv, (int, float)):
            return skill_to_elo(sv)
        return ELO_PROFI

    if difficulty.startswith("elo:"):
        return clamp_curriculum_elo(float(difficulty[4:]))
    if difficulty.startswith("adaptive:"):
        val = float(difficulty[9:])
        if val <= 1.01:
            # Same legacy scale as create_adaptive_bot_config: 2/3 is full Profi, 1.0 is Godmode
            return ELO_GODMODE if val >= 0.999 else clamp_curriculum_elo(skill_to_elo(val * 1.5))
        return clamp_curriculum_elo(val)
    mapping = {
        "easy": 650,
        "medium": 1000,
        "tactician": 1250,
        "hard": ELO_PROFI,
        "profi": ELO_PROFI,
        "expert": ELO_GODMODE,
        "godmode": ELO_GODMODE,
    }
    return mapping.get(difficulty, ELO_PROFI)  # get_bot_config also falls back to Profi


def build_curriculum_bot_config(
    profi_full_cfg: BotConfig, raw_elo: float, *, adaptive: bool = False
) -> BotConfig:
    """Build a continuous curriculum BotConfig for any Elo in [600, 1500].

    At raw_elo >= 1500 (skill = 1.0), every parameter matches `profi_full_cfg` identically.
    """
    elo = clamp_curriculum_elo(raw_elo)
    s = elo_to_skill(elo)

    noise_fade = 1.0 - _ramp(s, 0.0, 0.38)
    noise = 2.35 * (noise_fade ** 1.55)

    eg_ramp = _ramp(s, 0.12, 0.78)
    pair_ramp = _ramp(s, 0.35, 0.75)
    exp_blend = _ramp(s, 0.52, 0.85)
    den_scale = _ramp(s, 0.58, 0.85)
    d6_ramp = _ramp(s, 0.68, 1.0)
    opfer_ramp = _ramp(s, 0.76, 1.0)
    buf_ramp = _ramp(s, 0.80, 1.0)

    return replace(
        profi_full_cfg,
        id="adaptive" if adaptive else f"elo:{elo}",
        label=f"Adaptive ({elo})" if adaptive else f"Curriculum ({elo} Elo)",
        elo=elo,
        skill_value=s,
        noise=noise,
        hidden_value_normal=_lerp(6.5, profi_full_cfg.hidden_value_normal, _ramp(s, 0.0, 0.80)),
        discard_min_gain=_lerp(0.45, 3.0, _ramp(s, 0.0, 0.62)),
        triple_awareness=_lerp(0.40, 1.0, _ramp(s, 0.0, 0.32)),
        avoid_negative_triple=s >= 0.25,
        spread_setup=s >= 0.20,
        casual_endgame_restraint=False,
        use_endgame_control=eg_ramp > 0.0,
        use_simple_endgame=eg_ramp > 0.0,
        simple_endgame_scale=eg_ramp,
        simple_endgame_opp_drop=_lerp(0.0, profi_full_cfg.simple_endgame_opp_drop, _ramp(s, 0.42, 0.78)),
        simple_endgame_match_logic=s >= 0.55,
        use_pair_synergy=s >= 0.32,
        high_pair_build_scale=_lerp(0.0, profi_full_cfg.high_pair_build_scale, pair_ramp),
        high_pair_break_scale=_lerp(0.0, profi_full_cfg.high_pair_break_scale, pair_ramp),
        use_smart_hidden_tactics=s >= 0.44,
        use_expectimax_draw=exp_blend > 0.0,
        expectimax_blend=exp_blend,
        use_next_player_denial=den_scale > 0.0,
        denial_scale=den_scale,
        early_high_card_discount=_lerp(0.0, profi_full_cfg.early_high_card_discount, d6_ramp),
        early_high_span=profi_full_cfg.early_high_span,
        early_flip_bonus=_lerp(0.0, profi_full_cfg.early_flip_bonus, d6_ramp),
        early_flip_span=profi_full_cfg.early_flip_span,
        pair_third_slot_rate=_lerp(0.0, profi_full_cfg.pair_third_slot_rate, opfer_ramp),
        buffer_penalty_weight=_lerp(0.0, profi_full_cfg.buffer_penalty_weight, buf_ramp),
        two_ply_weight=0.0,
        three_ply_gamma=0.0,
        use_exact_endgame=False,
        exact_denial_weight=0.0,
    )


def update_pairwise_elo(
    current_elo: float,
    *,
    my_score: Optional[int] = None,
    opponent_scores: Optional[Sequence[int]] = None,
    my_rank: float = 0.0,
    total_players: int = 2,
    opponent_difficulties: Sequence[str | BotConfig] = (),
    games_played: int = 0,
) -> dict[str, float | int]:
    """Chess.com-style Pairwise Elo rating update for 2-8 player Skyjo matches."""
    prev_elo = clamp_player_elo(current_elo)
    n_scores = len(opponent_scores) if opponent_scores is not None else total_players - 1
    opp_elos = (
        [difficulty_to_elo(d) for d in opponent_difficulties]
        if opponent_difficulties
        else [prev_elo] * max(1, n_scores)
    )
    n_opp = len(opp_elos)
    if opponent_scores is not None and len(opponent_scores) != n_opp:
        raise ValueError(f"Got {len(opponent_scores)} opponent scores but {n_opp} opponent difficulties.")
    actual_sum = 0.0
    expected_sum = 0.0

    if my_score is not None and opponent_scores is not None:
        for os_val, oe in zip(opponent_scores, opp_elos):
            actual_sum += 1.0 if my_score < os_val else (0.5 if my_score == os_val else 0.0)
            expected_sum += 1.0 / (1.0 + math.pow(10.0, (oe - prev_elo) / 400.0))
    else:
        n = max(2, total_players)
        rank = _clamp(my_rank, 0.0, float(n - 1))
        actual_sum = ((n - 1 - rank) / (n - 1)) * n_opp
        for oe in opp_elos:
            expected_sum += 1.0 / (1.0 + math.pow(10.0, (oe - prev_elo) / 400.0))

    avg_actual = actual_sum / n_opp
    avg_expected = expected_sum / n_opp
    k_factor = 44.0 if games_played < 5 else (30.0 if games_played < 15 else 22.0)
    raw_delta = int(round(k_factor * (avg_actual - avg_expected)))
    next_elo = clamp_player_elo(prev_elo + raw_delta)

    return {
        "prev_elo": prev_elo,
        "next_elo": next_elo,
        "delta": next_elo - prev_elo,
        "expected_score": avg_expected,
        "actual_score": avg_actual,
    }
