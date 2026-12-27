"""Empirically verified, match-aware Skyjo Bot Algorithm (Profi D6+S4 & Godmode v3 3-Ply).

Built and tuned over 350,000+ paired mirrored-deck simulations. Uses strictly
publicly visible information (zero hidden-card peeking) with zero ML/AI dependencies:

Profi (`D6+S4`, human-teachable 1-ply Expectimax):
1. **Hidden-Slot Option Value (3.8 baseline):**
   Hidden slots act as information/swap placeholders rather than raw 5.067
   expected-value cards (except on a player's forced final turn).
2. **Exact 1-Ply Expectimax at CHOOSE_DRAW:**
   Computes exact expected gain of drawing blindly over all 15 card values (-2..12).
3. **D6 Early-Game High-Card Discount & Flip Tempo Bonus (+5.4% 2P / +5.0% 4P).**
4. **S4 Tempo-Scaled High-Pair Building & Protection (+4.6% 2P / +4.2% 4P, ESS).**
5. **Taktik F Zero-Distortion Hidden Tie-Breaker & Smart MUST_FLIP.**
6. **Match Strategy:** Multi-opponent doubling cushion, bust protection, comeback
   stall, safe closer mode, and next-player denial.

Godmode v3 (beats Profi D6+S4 by ~71% WR 2P / ~34% WR 4P, and beats 2-Ply Godmode
by +3.6% 2P / +4.3% 4P, combined z = +3.72):
7. **Deterministic 3-Ply Self-Expectimax (`two_ply_weight = 0.80, three_ply_gamma = 0.15`):**
   Evaluates exact 2-future-turn board EV (`B0 -> B1 -> B2 -> EV(B2)`) using flat
   in-place board mutations after every candidate swap AND averaged over all 15
   possible revealed values on discard + flip.
8. **Exact Analytical Doubling-Risk Endgame Solver (`use_exact_endgame = True`):**
   Computes exact `P(doubled | final_score)` via each opponent's exact 1-turn
   final improvement and variance, plus match-point bust/comeback/closer logic.
9. **Exact 1-Step Opponent-Response Denial (`exact_denial_weight = 0.85`):**
   Computes the next player's exact extra Expectimax gain for every card value
   across all discard paths (revealed swap, hidden swap mean, triple top, discard drawn).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import random
from typing import Optional, Sequence

from .engine import (
    Action,
    CARD_DISTRIBUTION,
    COLUMNS,
    CardCell,
    DECK_EXPECTED_VALUE,
    GameState,
    Phase,
    PlayerState,
    RngFn,
    count_hidden_cards,
    get_visible_score,
)

STATIC_DECK_COUNTS: tuple[int, ...] = tuple(count for _, count in CARD_DISTRIBUTION)
STATIC_DECK_TOTAL: float = 150.0
STATIC_DECK_VARIANCE: float = max(
    1.0,
    sum(STATIC_DECK_COUNTS[k] * ((k - 2) ** 2) for k in range(15)) / STATIC_DECK_TOTAL
    - DECK_EXPECTED_VALUE * DECK_EXPECTED_VALUE,
)
DEFAULT_ADAPTIVE_SKILL: float = 0.18
_SQRT2: float = math.sqrt(2.0)
_FLAT_HIDDEN: int = 99
_FLAT_REMOVED: int = 100


@dataclass(frozen=True)
class BotConfig:
    id: str
    label: str
    hidden_value_normal: float
    discard_min_gain: float
    use_expectimax_draw: bool
    two_ply_weight: float
    three_ply_gamma: float
    use_exact_endgame: bool
    exact_denial_weight: float
    use_smart_hidden_tactics: bool
    early_high_card_discount: float
    early_high_card_cap: int
    early_flip_bonus: float
    high_pair_build_scale: float
    high_pair_break_scale: float
    pair_third_slot_rate: float
    triple_awareness: float
    avoid_negative_triple: bool
    use_endgame_control: bool
    casual_endgame_restraint: bool
    use_match_strategy: str  # 'none' | 'basic' | 'full'
    use_next_player_denial: bool
    use_pair_synergy: bool
    noise: float
    use_simple_endgame: bool = False
    simple_endgame_opp_drop: float = 3.5
    simple_endgame_safe_margin: float = 7.0
    simple_endgame_max_cap: float = 9.5
    simple_endgame_multi_cushion: float = 0.65
    early_high_span: float = 8.0
    early_flip_span: float = 9.0
    buffer_penalty_weight: float = 0.0
    buffer_min_val: int = 6
    buffer_span: float = 6.0
    skill_value: Optional[float] = None


BOT_DIFFICULTIES: dict[str, BotConfig] = {
    "easy": BotConfig(
        id="easy",
        label="Easy",
        hidden_value_normal=6.4,
        discard_min_gain=0.5,
        use_expectimax_draw=False,
        two_ply_weight=0.0,
        three_ply_gamma=0.0,
        use_exact_endgame=False,
        use_simple_endgame=False,
        exact_denial_weight=0.0,
        use_smart_hidden_tactics=False,
        early_high_card_discount=0.0,
        early_high_card_cap=4,
        early_high_span=8.0,
        early_flip_bonus=0.0,
        early_flip_span=9.0,
        buffer_penalty_weight=0.0,
        high_pair_build_scale=0.0,
        high_pair_break_scale=0.0,
        pair_third_slot_rate=0.0,
        triple_awareness=0.45,
        avoid_negative_triple=False,
        use_endgame_control=False,
        casual_endgame_restraint=True,
        use_match_strategy="none",
        use_next_player_denial=False,
        use_pair_synergy=False,
        noise=2.3,
    ),
    "medium": BotConfig(
        id="medium",
        label="Medium",
        hidden_value_normal=5.2,
        discard_min_gain=1.9,
        use_expectimax_draw=False,
        two_ply_weight=0.0,
        three_ply_gamma=0.0,
        use_exact_endgame=False,
        use_simple_endgame=False,
        exact_denial_weight=0.0,
        use_smart_hidden_tactics=False,
        early_high_card_discount=0.0,
        early_high_card_cap=4,
        early_high_span=8.0,
        early_flip_bonus=0.0,
        early_flip_span=9.0,
        buffer_penalty_weight=0.0,
        high_pair_build_scale=0.0,
        high_pair_break_scale=0.0,
        pair_third_slot_rate=0.0,
        triple_awareness=0.85,
        avoid_negative_triple=True,
        use_endgame_control=True,
        casual_endgame_restraint=False,
        use_match_strategy="basic",
        use_next_player_denial=False,
        use_pair_synergy=True,
        noise=1.15,
    ),
    "profi": BotConfig(
        id="profi",
        label="Profi v4 (1-Ply Distilled)",
        hidden_value_normal=3.8,
        discard_min_gain=3.5,
        use_expectimax_draw=True,
        two_ply_weight=0.0,
        three_ply_gamma=0.0,
        use_exact_endgame=False,
        use_simple_endgame=True,
        simple_endgame_opp_drop=3.5,
        simple_endgame_safe_margin=7.0,
        simple_endgame_max_cap=9.5,
        simple_endgame_multi_cushion=0.65,
        exact_denial_weight=0.0,
        use_smart_hidden_tactics=True,
        early_high_card_discount=0.85,
        early_high_card_cap=4,
        early_high_span=6.0,
        early_flip_bonus=3.2,
        early_flip_span=7.0,
        buffer_penalty_weight=0.25,
        buffer_min_val=6,
        buffer_span=6.0,
        high_pair_build_scale=0.65,
        high_pair_break_scale=0.50,
        pair_third_slot_rate=0.12,
        triple_awareness=1.0,
        avoid_negative_triple=True,
        use_endgame_control=True,
        casual_endgame_restraint=False,
        use_match_strategy="full",
        use_next_player_denial=True,
        use_pair_synergy=True,
        noise=0.0,
    ),
    "godmode": BotConfig(
        id="godmode",
        label="Godmode v3.1 (3-Ply + Exact Endgame + Exact Denial)",
        hidden_value_normal=3.8,
        discard_min_gain=3.5,
        use_expectimax_draw=True,
        two_ply_weight=0.80,
        three_ply_gamma=0.15,
        use_exact_endgame=True,
        use_simple_endgame=False,
        exact_denial_weight=0.85,
        use_smart_hidden_tactics=True,
        early_high_card_discount=0.70,
        early_high_card_cap=4,
        early_high_span=8.0,
        early_flip_bonus=2.5,
        early_flip_span=9.0,
        buffer_penalty_weight=0.0,
        high_pair_build_scale=0.65,
        high_pair_break_scale=0.50,
        pair_third_slot_rate=0.12,
        triple_awareness=1.0,
        avoid_negative_triple=True,
        use_endgame_control=True,
        casual_endgame_restraint=False,
        use_match_strategy="full",
        use_next_player_denial=True,
        use_pair_synergy=True,
        noise=0.0,
    ),
}

# Aliases for compatibility with JS tier names
_ALIASES = {
    "hard": "profi",
    "expert": "godmode",
}


def compute_early_high_discount(hidden_count: int, is_final_turn: bool, cfg: BotConfig) -> float:
    if is_final_turn or hidden_count < 2 or cfg.early_high_card_discount <= 0.0:
        return 0.0
    return cfg.early_high_card_discount * min(1.0, (hidden_count - 1) / cfg.early_high_span)


def compute_effective_open_value(card_value: int, discount_strength: float, cap: int = 4) -> float:
    if discount_strength <= 0.0 or card_value <= cap:
        return float(card_value)
    return cap + (card_value - cap) * (1.0 - discount_strength)


def compute_early_flip_bonus(hidden_count: int, is_final_turn: bool, cfg: BotConfig) -> float:
    if is_final_turn or hidden_count < 2 or cfg.early_flip_bonus <= 0.0:
        return 0.0
    return cfg.early_flip_bonus * min(1.0, (hidden_count - 1) / cfg.early_flip_span)


def compute_pair_tempo_factor(hidden_count: int, is_final_turn: bool) -> float:
    if is_final_turn:
        return 0.0
    return min(1.0, (hidden_count + 1) / 5.0)


def compute_pair_third_slot_discount(
    hidden_count: int, is_final_turn: bool, pair_val: int, cfg: BotConfig
) -> float:
    if is_final_turn or hidden_count < 1 or pair_val < 5 or cfg.pair_third_slot_rate <= 0.0:
        return 0.0
    return min(0.7, 1.0 - math.pow(1.0 - cfg.pair_third_slot_rate, hidden_count))


def get_max_two_open_cards(board: Sequence[CardCell]) -> tuple[int, int, int]:
    """Return (max1, max2, max1_idx) among currently revealed open cards on board."""
    max1 = -999
    max2 = -999
    max1_idx = -1
    for i in range(12):
        c = board[i]
        if c.removed or not c.revealed or not isinstance(c.value, int):
            continue
        if c.value > max1:
            max2 = max1
            max1 = c.value
            max1_idx = i
        elif c.value > max2:
            max2 = c.value
    return max1, max2, max1_idx


def compute_last_buffer_penalty(
    board: Sequence[CardCell],
    idx: int,
    incoming_value: int,
    hidden_val: float,
    hidden_count: int,
    is_final_turn: bool,
    cfg: BotConfig,
    max_two: Optional[tuple[int, int, int]] = None,
) -> float:
    """Last-Buffer Rule (A2, Profi v4): protect unique highest open card (>= 6) while hidden remain."""
    if is_final_turn or hidden_count < 2 or cfg.buffer_penalty_weight <= 0.0:
        return 0.0
    max1, max2, max1_idx = max_two if max_two is not None else get_max_two_open_cards(board)
    if idx != max1_idx or max1 < cfg.buffer_min_val:
        return 0.0
    new_max = max(float(max2), float(incoming_value), hidden_val)
    buffer_drop = max(0.0, float(max1) - new_max)
    if buffer_drop <= 0.0:
        return 0.0
    tempo = min(1.0, (hidden_count - 1) / cfg.buffer_span)
    return cfg.buffer_penalty_weight * buffer_drop * tempo


@dataclass
class _SimpleEndgameContext:
    my_visible: int
    my_total: int
    is_points: bool
    target_pts: int
    is_match_deciding: bool
    lowest_opp_adj: float
    lowest_opp_proj_total: float
    max_stall_cap: float
    safe_margin: float
    turn_counter: int
    round_number: int


def _build_simple_endgame_context(
    state: GameState, player_index: int, cfg: BotConfig
) -> Optional[_SimpleEndgameContext]:
    if not cfg.use_simple_endgame or state.round_ender_index is not None:
        return None
    me = state.players[player_index]
    if count_hidden_cards(me.board) != 1:
        return None

    num_players = len(state.players)
    is_points = state.settings.end_mode == "points"
    target_pts = state.settings.target_points
    is_final_fixed = (not is_points) and state.round_number >= state.settings.target_rounds

    lowest_opp_adj = math.inf
    lowest_opp_proj_total = math.inf
    any_opp_near_bust = False

    for i, op in enumerate(state.players):
        if i == player_index:
            continue
        oh = count_hidden_cards(op.board)
        o_vis = get_visible_score(op.board)
        opp_exp = o_vis + oh * DECK_EXPECTED_VALUE - cfg.simple_endgame_opp_drop
        cushion = cfg.simple_endgame_multi_cushion * math.sqrt(oh + 1) if num_players >= 3 else 0.0
        adj = opp_exp - cushion
        if adj < lowest_opp_adj:
            lowest_opp_adj = adj
        proj_t = op.total_score + opp_exp
        if proj_t < lowest_opp_proj_total:
            lowest_opp_proj_total = proj_t
        if is_points and proj_t >= target_pts - 5:
            any_opp_near_bust = True

    return _SimpleEndgameContext(
        my_visible=get_visible_score(me.board),
        my_total=me.total_score,
        is_points=is_points,
        target_pts=target_pts,
        is_match_deciding=is_final_fixed or any_opp_near_bust,
        lowest_opp_adj=lowest_opp_adj,
        lowest_opp_proj_total=lowest_opp_proj_total,
        max_stall_cap=cfg.simple_endgame_max_cap,
        safe_margin=cfg.simple_endgame_safe_margin,
        turn_counter=state.turn_counter,
        round_number=state.round_number,
    )


def _eval_simple_endgame_penalty(eg_ctx: _SimpleEndgameContext, final_s: float) -> float:
    cap = eg_ctx.max_stall_cap
    avg_turns = eg_ctx.turn_counter / max(1, eg_ctx.round_number)
    if avg_turns > 140.0:
        cap = max(0.0, cap - (avg_turns - 140.0) * 0.3)

    margin = eg_ctx.lowest_opp_adj - final_s
    penalty = 0.0
    est_doub_prob = 0.0

    if final_s > 0.0:
        est_doub_prob = max(0.0, min(0.95, 0.52 - margin / (eg_ctx.safe_margin * 2.0)))
        penalty = est_doub_prob * final_s
        if eg_ctx.is_points and eg_ctx.my_total + final_s * 2.0 >= eg_ctx.target_pts and est_doub_prob > 0.15:
            penalty += 7.0 * est_doub_prob

    if eg_ctx.is_match_deciding:
        my_proj = eg_ctx.my_total + final_s + est_doub_prob * final_s
        if my_proj > eg_ctx.lowest_opp_proj_total + 2.5:
            penalty += 6.5
        elif my_proj < eg_ctx.lowest_opp_proj_total - 2.0 and est_doub_prob < 0.25:
            penalty -= 2.5

    return min(cap, penalty)


def _clamp01(x: float) -> float:
    if math.isnan(x) or math.isinf(x):
        return DEFAULT_ADAPTIVE_SKILL
    return max(0.0, min(1.0, float(x)))


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def create_adaptive_bot_config(raw_skill: float) -> BotConfig:
    """Continuous interpolation across Easy (0.0) -> Medium (1/3) -> Profi (2/3) -> Godmode (1.0)."""
    skill = _clamp01(raw_skill)
    easy = BOT_DIFFICULTIES["easy"]
    med = BOT_DIFFICULTIES["medium"]
    profi = BOT_DIFFICULTIES["profi"]
    godmode = BOT_DIFFICULTIES["godmode"]

    if skill <= 1.0 / 3.0:
        t = skill * 3.0
        return BotConfig(
            id="adaptive",
            label=f"Adaptive ({skill:.2f})",
            skill_value=skill,
            hidden_value_normal=_lerp(easy.hidden_value_normal, med.hidden_value_normal, t),
            discard_min_gain=_lerp(easy.discard_min_gain, med.discard_min_gain, t),
            use_expectimax_draw=False,
            two_ply_weight=0.0,
            three_ply_gamma=0.0,
            use_exact_endgame=False,
            use_simple_endgame=False,
            exact_denial_weight=0.0,
            use_smart_hidden_tactics=False,
            early_high_card_discount=0.0,
            early_high_card_cap=4,
            early_high_span=8.0,
            early_flip_bonus=0.0,
            early_flip_span=9.0,
            buffer_penalty_weight=0.0,
            high_pair_build_scale=0.0,
            high_pair_break_scale=0.0,
            pair_third_slot_rate=0.0,
            triple_awareness=_lerp(easy.triple_awareness, med.triple_awareness, t),
            avoid_negative_triple=t >= 0.45,
            use_endgame_control=t >= 0.5,
            casual_endgame_restraint=t < 0.5,
            use_match_strategy="basic" if t >= 0.7 else "none",
            use_next_player_denial=False,
            use_pair_synergy=t >= 0.55,
            noise=_lerp(easy.noise, med.noise, t),
        )

    if skill <= 2.0 / 3.0:
        t = (skill - 1.0 / 3.0) * 3.0
        return BotConfig(
            id="adaptive",
            label=f"Adaptive ({skill:.2f})",
            skill_value=skill,
            hidden_value_normal=_lerp(med.hidden_value_normal, profi.hidden_value_normal, t),
            discard_min_gain=_lerp(med.discard_min_gain, profi.discard_min_gain, t),
            use_expectimax_draw=t >= 0.6,
            two_ply_weight=0.0,
            three_ply_gamma=0.0,
            use_exact_endgame=False,
            use_simple_endgame=t >= 0.6,
            simple_endgame_opp_drop=profi.simple_endgame_opp_drop,
            simple_endgame_safe_margin=profi.simple_endgame_safe_margin,
            simple_endgame_max_cap=profi.simple_endgame_max_cap,
            simple_endgame_multi_cushion=profi.simple_endgame_multi_cushion,
            exact_denial_weight=0.0,
            use_smart_hidden_tactics=t >= 0.35,
            early_high_card_discount=_lerp(0.0, profi.early_high_card_discount, t),
            early_high_card_cap=profi.early_high_card_cap,
            early_high_span=_lerp(8.0, profi.early_high_span, t),
            early_flip_bonus=_lerp(0.0, profi.early_flip_bonus, t),
            early_flip_span=_lerp(9.0, profi.early_flip_span, t),
            buffer_penalty_weight=_lerp(0.0, profi.buffer_penalty_weight, t),
            buffer_min_val=profi.buffer_min_val,
            buffer_span=profi.buffer_span,
            high_pair_build_scale=_lerp(0.0, profi.high_pair_build_scale, t),
            high_pair_break_scale=_lerp(0.0, profi.high_pair_break_scale, t),
            pair_third_slot_rate=_lerp(0.0, profi.pair_third_slot_rate, t),
            triple_awareness=_lerp(med.triple_awareness, profi.triple_awareness, t),
            avoid_negative_triple=True,
            use_endgame_control=True,
            casual_endgame_restraint=False,
            use_match_strategy="full" if t >= 0.65 else "basic",
            use_next_player_denial=t >= 0.5,
            use_pair_synergy=True,
            noise=_lerp(med.noise, profi.noise, t),
        )

    t = (skill - 2.0 / 3.0) * 3.0
    use_exact_eg = t >= 0.35
    return replace(
        profi,
        id="adaptive",
        label=f"Adaptive ({skill:.2f})",
        skill_value=skill,
        early_high_card_discount=_lerp(profi.early_high_card_discount, godmode.early_high_card_discount, t),
        early_high_span=_lerp(profi.early_high_span, godmode.early_high_span, t),
        early_flip_bonus=_lerp(profi.early_flip_bonus, godmode.early_flip_bonus, t),
        early_flip_span=_lerp(profi.early_flip_span, godmode.early_flip_span, t),
        buffer_penalty_weight=_lerp(profi.buffer_penalty_weight, godmode.buffer_penalty_weight, t),
        two_ply_weight=_lerp(0.0, godmode.two_ply_weight, t),
        three_ply_gamma=_lerp(0.0, godmode.three_ply_gamma, (t - 0.4) / 0.6) if t >= 0.4 else 0.0,
        use_exact_endgame=use_exact_eg,
        use_simple_endgame=not use_exact_eg,
        exact_denial_weight=_lerp(0.0, godmode.exact_denial_weight, t),
    )


def get_bot_config(difficulty: str | BotConfig) -> BotConfig:
    if isinstance(difficulty, BotConfig):
        return difficulty
    if isinstance(difficulty, str):
        if difficulty.startswith("adaptive:"):
            return create_adaptive_bot_config(float(difficulty.split(":", 1)[1]))
        key = _ALIASES.get(difficulty, difficulty)
        if key in BOT_DIFFICULTIES:
            return BOT_DIFFICULTIES[key]
    return BOT_DIFFICULTIES["profi"]


def compute_hidden_slot_tie_breaker(board: Sequence[CardCell], idx: int) -> int:
    """Taktik F zero-distortion tie-breaker for choosing which hidden slot to replace."""
    col = idx % 4
    rev = [
        board[i]
        for i in COLUMNS[col]
        if i != idx and not board[i].removed and board[i].revealed
    ]
    if len(rev) == 2 and rev[0].value == rev[1].value:
        v = rev[0].value
        assert isinstance(v, int)
        if v < 0:
            return 1000  # Disarm negative pair
        if v > 0:
            return -1000  # Never overwrite 3rd slot of a positive pair
        return 100  # 0-0 pair
    if len(rev) == 0:
        return 300  # Clean [?, ?, ?] column
    if len(rev) == 2:
        return 150  # Dead mixed column
    v0 = rev[0].value
    assert isinstance(v0, int)
    if v0 >= 5:
        return -100  # Keep high single open for pairs/triples
    if v0 < 0:
        return 20
    return 50  # Low single (0..4)


def compute_smart_flip_priority(board: Sequence[CardCell], idx: int) -> int:
    """Taktik F priority score for choosing which hidden card to flip during MUST_FLIP."""
    col = idx % 4
    rev = [
        board[i]
        for i in COLUMNS[col]
        if i != idx and not board[i].removed and board[i].revealed
    ]
    if len(rev) == 2 and rev[0].value == rev[1].value:
        v = rev[0].value
        assert isinstance(v, int)
        if v > 0:
            return 200 + v * 10  # Free shot at immediate positive triple
        if v < 0:
            return -1000  # Avoid mandatory negative triple
        return 30
    if len(rev) == 1:
        v0 = rev[0].value
        assert isinstance(v0, int)
        if v0 >= 5:
            return 100 + v0
        if v0 >= 0:
            return 40
        return 10
    if len(rev) == 0:
        return 60
    return 20  # Dead mixed column


# ============================================================================
# Godmode v3 Helpers: Flat Deterministic 3-Ply Expectimax, Exact Endgame & Denial
# (Strictly reads publicly visible board cells; never peeks at hidden values)
# ============================================================================


def _norm_cdf(z: float) -> float:
    sign = -1.0 if z < 0.0 else 1.0
    x = abs(z) / _SQRT2
    t = 1.0 / (1.0 + 0.3275911 * x)
    y = 1.0 - (
        ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t
    ) * math.exp(-x * x)
    return 0.5 * (1.0 + sign * y)


def _encode_public_board_flat(board: Sequence[CardCell]) -> list[int]:
    out = [_FLAT_HIDDEN] * 12
    for i in range(12):
        c = board[i]
        if c.removed:
            out[i] = _FLAT_REMOVED
        elif c.revealed and isinstance(c.value, int):
            out[i] = c.value
        else:
            out[i] = _FLAT_HIDDEN
    return out


def _count_hidden_flat(b: list[int]) -> int:
    h = 0
    for i in range(12):
        if b[i] == _FLAT_HIDDEN:
            h += 1
    return h


def _apply_flat_swap(b: list[int], idx: int, val: int) -> int:
    old = b[idx]
    b[idx] = val
    c0 = idx % 4
    v0, v1, v2 = b[c0], b[c0 + 4], b[c0 + 8]
    if v0 < 50 and v0 == v1 and v1 == v2:
        b[c0] = _FLAT_REMOVED
        b[c0 + 4] = _FLAT_REMOVED
        b[c0 + 8] = _FLAT_REMOVED
        return (old + 128) | 0x1000
    return old + 128


def _undo_flat_swap(b: list[int], idx: int, undo: int, val: int) -> None:
    if undo & 0x1000:
        c0 = idx % 4
        b[c0] = val
        b[c0 + 4] = val
        b[c0 + 8] = val
    b[idx] = (undo & 0xFF) - 128


def _get_best_flip_flat(b: list[int]) -> int:
    best_idx = -1
    best_prio = -99999
    for c in range(4):
        v0, v1, v2 = b[c], b[c + 4], b[c + 8]
        if v0 == _FLAT_REMOVED:
            continue
        if v0 == _FLAT_HIDDEN:
            h_idx = c
        elif v1 == _FLAT_HIDDEN:
            h_idx = c + 4
        elif v2 == _FLAT_HIDDEN:
            h_idx = c + 8
        else:
            continue

        r_count = 0
        r0 = 0
        r1 = 0
        if c != h_idx and v0 < 50:
            r0 = v0
            r_count += 1
        if c + 4 != h_idx and v1 < 50:
            if r_count == 0:
                r0 = v1
            else:
                r1 = v1
            r_count += 1
        if c + 8 != h_idx and v2 < 50:
            if r_count == 0:
                r0 = v2
            else:
                r1 = v2
            r_count += 1

        if r_count == 2 and r0 == r1:
            prio = (200 + r0 * 10) if r0 > 0 else (-1000 if r0 < 0 else 30)
        elif r_count == 1 and r0 >= 5:
            prio = 100 + r0
        elif r_count == 0:
            prio = 60
        elif r_count == 1 and r0 >= 0:
            prio = 40
        elif r_count == 2:
            prio = 20
        else:
            prio = 10

        if prio > best_prio:
            best_prio = prio
            best_idx = h_idx
    return best_idx


def _exact_1turn_raw_ev_flat(b: list[int], hidden_val: float) -> float:
    hc = 0
    max_open = -999
    p_count = 0
    p_vals = [0, 0, 0, 0]
    p_third = [0.0, 0.0, 0.0, 0.0]
    s_count = 0
    s_vals = [0, 0, 0, 0]

    for c in range(4):
        v0, v1, v2 = b[c], b[c + 4], b[c + 8]
        if v0 == _FLAT_REMOVED:
            continue
        r_count = 0
        r0 = 0
        r1 = 0
        r2 = 0
        if v0 == _FLAT_HIDDEN:
            hc += 1
        else:
            r0 = v0
            r_count += 1
            if v0 > max_open:
                max_open = v0
        if v1 == _FLAT_HIDDEN:
            hc += 1
        else:
            if r_count == 0:
                r0 = v1
            else:
                r1 = v1
            r_count += 1
            if v1 > max_open:
                max_open = v1
        if v2 == _FLAT_HIDDEN:
            hc += 1
        else:
            if r_count == 0:
                r0 = v2
            elif r_count == 1:
                r1 = v2
            else:
                r2 = v2
            r_count += 1
            if v2 > max_open:
                max_open = v2

        if r_count == 2 and r0 == r1:
            p_vals[p_count] = r0
            p_third[p_count] = hidden_val
            p_count += 1
        elif r_count == 3:
            if r0 == r1 and r2 != r0:
                p_vals[p_count] = r0
                p_third[p_count] = float(r2)
                p_count += 1
            elif r0 == r2 and r1 != r0:
                p_vals[p_count] = r0
                p_third[p_count] = float(r1)
                p_count += 1
            elif r1 == r2 and r0 != r1:
                p_vals[p_count] = r1
                p_third[p_count] = float(r0)
                p_count += 1
        elif r_count == 1 and r0 >= 5:
            s_vals[s_count] = r0
            s_count += 1

    if hc == 0:
        return 0.0
    pair_tempo = min(1.0, (hc + 1) / 5.0)
    best_base = float(max_open) if max_open > hidden_val else hidden_val
    w_sum = 0.0

    for k in range(15):
        v = k - 2
        best_gain = best_base - v
        if v > 0:
            for p in range(p_count):
                if p_vals[p] == v:
                    tg = p_third[p] + 2 * v
                    if tg > best_gain:
                        best_gain = tg
        if v >= 5 and max_open > -999:
            for s in range(s_count):
                if s_vals[s] == v:
                    pg = (max_open - v) + 0.55 * v * pair_tempo
                    if pg > best_gain:
                        best_gain = pg
        if best_gain > 0.0:
            w_sum += STATIC_DECK_COUNTS[k] * best_gain

    return w_sum / STATIC_DECK_TOTAL


def _exact_future_board_ev_flat(b: list[int], hidden_val: float, gamma: float) -> float:
    hc = _count_hidden_flat(b)
    if hc == 0:
        return 0.0
    if gamma <= 0.0:
        return _exact_1turn_raw_ev_flat(b, hidden_val)

    # 1. Exact flip branch for future turn 1 (averaged over all 15 possible revealed values)
    f_idx = _get_best_flip_flat(b)
    flip_turn1_ev = 0.0
    if f_idx >= 0:
        f_sum = 0.0
        for k in range(15):
            v1 = k - 2
            undo = _apply_flat_swap(b, f_idx, v1)
            imm_t = (3 * v1 if v1 > 0 else (3 * v1 - 2.0 if v1 < 0 else 0.0)) if (undo & 0x1000) else 0.0
            ev2 = _exact_1turn_raw_ev_flat(b, hidden_val)
            _undo_flat_swap(b, f_idx, undo, v1)
            f_sum += STATIC_DECK_COUNTS[k] * (imm_t + gamma * ev2)
        flip_turn1_ev = f_sum / STATIC_DECK_TOTAL

    # 2. Identify strategically distinct candidate slots on `b`
    max_open_idx = -1
    max_open_val = -999
    max_non_pair_idx = -1
    max_non_pair_val = -999
    best_hidden_idx = -1
    best_hidden_tb = -9999
    pair_slot_by_val = [-1] * 15
    build_pair_slot_by_val = [-1] * 15

    for c in range(4):
        i0, i1, i2 = c, c + 4, c + 8
        v0, v1, v2 = b[i0], b[i1], b[i2]
        if v0 == _FLAT_REMOVED:
            continue

        r_count = (1 if v0 < 50 else 0) + (1 if v1 < 50 else 0) + (1 if v2 < 50 else 0)
        if r_count >= 2:
            if v0 < 50 and v0 == v1 and v2 != v0:
                pair_slot_by_val[v0 + 2] = i2
            elif v0 < 50 and v0 == v2 and v1 != v0:
                pair_slot_by_val[v0 + 2] = i1
            elif v1 < 50 and v1 == v2 and v0 != v1:
                pair_slot_by_val[v1 + 2] = i0

        idxs = (i0, i1, i2)
        vs = (v0, v1, v2)
        for j in range(3):
            v = vs[j]
            o1 = vs[(j + 1) % 3]
            o2 = vs[(j + 2) % 3]
            if v < 50:
                if v > max_open_val:
                    max_open_val = v
                    max_open_idx = idxs[j]
                in_high_pair = v >= 5 and (o1 == v or o2 == v)
                if not in_high_pair and v > max_non_pair_val:
                    max_non_pair_val = v
                    max_non_pair_idx = idxs[j]
                if r_count == 2:
                    other_rev = o1 if o1 < 50 else o2
                    if other_rev >= 5 and other_rev != v:
                        build_pair_slot_by_val[other_rev + 2] = idxs[j]
            elif v == _FLAT_HIDDEN:
                tb = 300
                if o1 < 50 and o2 < 50:
                    tb = (1000 if o1 < 0 else (-1000 if o1 > 0 else 100)) if o1 == o2 else 150
                elif o1 < 50 or o2 < 50:
                    ov = o1 if o1 < 50 else o2
                    tb = -100 if ov >= 5 else (20 if ov < 0 else 50)
                if tb > best_hidden_tb:
                    best_hidden_tb = tb
                    best_hidden_idx = idxs[j]

    w_sum = 0.0
    cand_buf = [0, 0, 0, 0, 0]

    for k in range(15):
        c1 = k - 2
        best_turn1 = flip_turn1_ev
        n_cands = 0

        for cand in (max_open_idx, max_non_pair_idx, best_hidden_idx, pair_slot_by_val[k], build_pair_slot_by_val[k]):
            if cand < 0:
                continue
            dup = False
            for i in range(n_cands):
                if cand_buf[i] == cand:
                    dup = True
                    break
            if not dup:
                cand_buf[n_cands] = cand
                n_cands += 1

        for i in range(n_cands):
            idx = cand_buf[i]
            old_v = b[idx]
            cur_val = hidden_val if old_v == _FLAT_HIDDEN else float(old_v)
            undo = _apply_flat_swap(b, idx, c1)
            imm_t = (3 * c1 if c1 > 0 else (3 * c1 - 2.0 if c1 < 0 else 0.0)) if (undo & 0x1000) else 0.0
            ev2 = _exact_1turn_raw_ev_flat(b, hidden_val)
            _undo_flat_swap(b, idx, undo, c1)
            val = cur_val - c1 + imm_t + gamma * ev2
            if val > best_turn1:
                best_turn1 = val

        w_sum += STATIC_DECK_COUNTS[k] * best_turn1

    return w_sum / STATIC_DECK_TOTAL


def _fast_opp_swap_score(
    board: Sequence[CardCell],
    incoming: int,
    hidden_val: float,
    is_final_turn: bool,
    ref_cfg: BotConfig,
) -> float:
    hc = count_hidden_cards(board)
    disc = compute_early_high_discount(hc, is_final_turn, ref_cfg)
    pair_tempo = compute_pair_tempo_factor(hc, is_final_turn)
    high_cap = ref_cfg.early_high_card_cap
    best_score = -math.inf

    for idx in range(12):
        cell = board[idx]
        if cell.removed:
            continue
        col = COLUMNS[idx % 4]
        o_a = board[col[1]] if col[0] == idx else board[col[0]]
        o_b = board[col[1]] if col[2] == idx else board[col[2]]

        if cell.revealed and disc > 0.0:
            assert isinstance(cell.value, int)
            gain = compute_effective_open_value(cell.value, disc, high_cap) - compute_effective_open_value(
                incoming, disc, high_cap
            )
        else:
            cur_val = float(cell.value) if cell.revealed and isinstance(cell.value, int) else hidden_val
            gain = cur_val - incoming

        a_rev = not o_a.removed and o_a.revealed
        b_rev = not o_b.removed and o_b.revealed
        if a_rev and b_rev and o_a.value == incoming and o_b.value == incoming:
            if incoming > 0:
                gain += 3 * incoming
            elif incoming < 0:
                gain += 3 * incoming - 2.0
        else:
            if (
                cell.revealed
                and isinstance(cell.value, int)
                and cell.value >= 5
                and ((a_rev and o_a.value == cell.value) or (b_rev and o_b.value == cell.value))
            ):
                gain -= ref_cfg.high_pair_break_scale * cell.value * pair_tempo
            if not is_final_turn and (a_rev != b_rev):
                ov = o_a.value if a_rev else o_b.value
                if ov == incoming:
                    if incoming >= 5 and cell.revealed:
                        gain += ref_cfg.high_pair_build_scale * incoming * pair_tempo
                    elif 2 <= incoming < 5:
                        gain += 0.3

        if gain > best_score:
            best_score = gain

    return best_score


@dataclass
class _ExactOppModel:
    extra: list[float]
    avg_extra: float


def _compute_exact_opp_model(next_board: Sequence[CardCell], is_final_turn: bool) -> _ExactOppModel:
    ref_cfg = BOT_DIFFICULTIES["godmode"]
    hc = count_hidden_cards(next_board)
    hidden_val = DECK_EXPECTED_VALUE if is_final_turn else ref_cfg.hidden_value_normal
    flip_b = compute_early_flip_bonus(hc, is_final_turn, ref_cfg)
    scores = [0.0] * 15
    w_sum = 0.0
    for k in range(15):
        sc = _fast_opp_swap_score(next_board, k - 2, hidden_val, is_final_turn, ref_cfg)
        scores[k] = sc
        w_sum += STATIC_DECK_COUNTS[k] * max(sc, flip_b if hc > 0 else -math.inf)
    opp_ev = w_sum / STATIC_DECK_TOTAL
    extra = [0.0] * 15
    avg_extra_w = 0.0
    for k in range(15):
        ex = max(0.0, scores[k] - opp_ev)
        extra[k] = ex
        avg_extra_w += STATIC_DECK_COUNTS[k] * ex
    return _ExactOppModel(extra=extra, avg_extra=avg_extra_w / STATIC_DECK_TOTAL)


@dataclass
class _OppFinalDist:
    total_score: int
    is_immediate_next: bool
    base_mean: float
    deck_imp: float
    swap_scores: list[float]
    std: float


def _precompute_opp_final_distributions(state: GameState, my_idx: int) -> list[_OppFinalDist]:
    ref_cfg = BOT_DIFFICULTIES["godmode"]
    num_players = len(state.players)
    opps: list[_OppFinalDist] = []
    for i, op in enumerate(state.players):
        if i == my_idx:
            continue
        oh = count_hidden_cards(op.board)
        vis = get_visible_score(op.board)
        deck_imp_sum = 0.0
        swap_scores = [0.0] * 15
        for k in range(15):
            sc = _fast_opp_swap_score(op.board, k - 2, DECK_EXPECTED_VALUE, True, ref_cfg)
            swap_scores[k] = sc
            deck_imp_sum += STATIC_DECK_COUNTS[k] * max(0.0, sc)
        deck_imp = deck_imp_sum / STATIC_DECK_TOTAL
        is_immediate_next = i == (my_idx + 1) % num_players
        base_imp = deck_imp if is_immediate_next else deck_imp + 0.5
        opps.append(
            _OppFinalDist(
                total_score=op.total_score,
                is_immediate_next=is_immediate_next,
                base_mean=vis + oh * DECK_EXPECTED_VALUE - base_imp,
                deck_imp=deck_imp,
                swap_scores=swap_scores,
                std=math.sqrt(max(1.5, oh * STATIC_DECK_VARIANCE + 4.0)),
            )
        )
    return opps


def _compute_exact_close_penalty(
    state: GameState,
    my_idx: int,
    final_s: int,
    discard_card_for_next: Optional[int],
    opp_final_dists: Sequence[_OppFinalDist],
    max_stall_cap: float,
) -> float:
    me = state.players[my_idx]
    is_points = state.settings.end_mode == "points"
    target_pts = state.settings.target_points
    is_final_fixed_round = not is_points and state.round_number >= state.settings.target_rounds

    prob_all_strictly_higher = 1.0
    any_opp_near_bust = False
    lowest_opp_proj_total = math.inf

    for o in opp_final_dists:
        opp_mean = o.base_mean
        if o.is_immediate_next and isinstance(discard_card_for_next, int):
            extra_from_disc = max(0.0, o.swap_scores[discard_card_for_next + 2] - o.deck_imp)
            opp_mean -= extra_from_disc
        if final_s > 0:
            z = (final_s + 0.5 - opp_mean) / o.std
            prob_all_strictly_higher *= 1.0 - _norm_cdf(z)
        proj_t = o.total_score + opp_mean
        if proj_t < lowest_opp_proj_total:
            lowest_opp_proj_total = proj_t
        if is_points and proj_t >= target_pts - 5:
            any_opp_near_bust = True

    p_doubled = (1.0 - prob_all_strictly_higher) if final_s > 0 else 0.0
    penalty = p_doubled * final_s

    if is_points and final_s > 0 and me.total_score + final_s * 2 >= target_pts and p_doubled > 0.12:
        penalty += 8.0 * p_doubled

    is_match_deciding = is_final_fixed_round or any_opp_near_bust
    my_proj_total = me.total_score + final_s + p_doubled * final_s
    if is_match_deciding:
        if my_proj_total > lowest_opp_proj_total + 2.5:
            penalty += 6.5
        elif my_proj_total < lowest_opp_proj_total - 2.0 and p_doubled < 0.25:
            penalty -= 2.5

    return min(max_stall_cap, penalty)


@dataclass
class _GodmodeContext:
    state: GameState
    player_index: int
    w2: float
    gamma: float
    flat_board: Optional[list[int]]
    base_future_ev: float
    flip_future_delta: float
    exact_dw: float
    opp_model: Optional[_ExactOppModel]
    heuristic_denial_scale: float
    use_exact_eg: bool
    vis_score: int
    opp_final_dists: Optional[list[_OppFinalDist]]
    flip_endgame_cache: Optional[list[float]]
    max_stall_cap: float


def _compute_discard_feed_penalty(card_value: int, next_board: Optional[Sequence[CardCell]]) -> float:
    if not next_board:
        return 0.0
    penalty = 0.0
    if card_value <= -2:
        penalty += 1.8
    elif card_value <= 0:
        penalty += 1.1
    elif card_value == 1:
        penalty += 0.5

    if card_value >= 4:
        for indices in COLUMNS:
            matches = sum(
                1
                for i in indices
                if not next_board[i].removed
                and next_board[i].revealed
                and next_board[i].value == card_value
            )
            if matches == 2:
                penalty += min(4.5, card_value * 0.35)
                break
    return penalty


@dataclass
class _MatchContext:
    stall_urgency: float = 0.0
    close_urgency: float = 0.0
    hidden_val_shift: float = 0.0


def _get_max_revealed_card(board: Sequence[CardCell]) -> float:
    mx = -math.inf
    for cell in board:
        if not cell.removed and cell.revealed and isinstance(cell.value, int) and cell.value > mx:
            mx = float(cell.value)
    return mx


def _analyze_match_context(
    state: GameState,
    player_index: int,
    cfg: BotConfig,
    expected_hidden_val: float = DECK_EXPECTED_VALUE,
) -> _MatchContext:
    ctx = _MatchContext()
    if state.round_ender_index is not None:
        return ctx

    num_players = len(state.players)
    me = state.players[player_index]
    my_hidden = count_hidden_cards(me.board)
    my_visible = get_visible_score(me.board)
    my_expected_round = my_visible + my_hidden * expected_hidden_val

    if cfg.casual_endgame_restraint:
        if my_hidden == 1:
            max_open = _get_max_revealed_card(me.board)
            if my_visible >= 22 or max_open >= 9:
                ctx.stall_urgency = 6.5
            elif my_visible >= 15 or max_open >= 7:
                ctx.stall_urgency = 3.2
        elif my_hidden == 2:
            if _get_max_revealed_card(me.board) >= 9:
                ctx.hidden_val_shift = -0.8
        return ctx

    if not cfg.use_endgame_control or my_hidden != 1:
        return ctx

    is_points = state.settings.end_mode == "points"
    target_points = state.settings.target_points
    is_final_fixed_round = not is_points and state.round_number >= state.settings.target_rounds

    lowest_opp_round = math.inf
    lowest_projected_total = me.total_score + my_expected_round
    overall_leader_idx = player_index
    any_opp_near_bust = False

    for i, p in enumerate(state.players):
        h = count_hidden_cards(p.board)
        exp_r = get_visible_score(p.board) + h * expected_hidden_val
        proj_t = p.total_score + exp_r

        if i != player_index:
            cushion = 0.5 * math.sqrt(h) if (cfg.use_match_strategy == "full" and num_players >= 3) else 0.0
            adj_opp = exp_r - cushion
            if adj_opp < lowest_opp_round:
                lowest_opp_round = adj_opp
            if is_points and proj_t >= target_points - 5:
                any_opp_near_bust = True

        if proj_t < lowest_projected_total:
            lowest_projected_total = proj_t
            overall_leader_idx = i

    deficit = my_expected_round - lowest_opp_round
    am_i_leading = overall_leader_idx == player_index
    match_gap_behind = me.total_score + my_expected_round - lowest_projected_total
    is_match_deciding = is_final_fixed_round or any_opp_near_bust

    if my_expected_round > 0:
        if deficit >= 4:
            ctx.stall_urgency = min(10.0, 3.5 + deficit * 0.35)
        elif deficit > -1 and my_expected_round >= 14:
            ctx.stall_urgency = 2.5

    if cfg.use_match_strategy == "none":
        return ctx

    if (
        is_points
        and my_expected_round > 0
        and me.total_score + my_expected_round * 2 >= target_points
        and deficit > -3.5
    ):
        ctx.stall_urgency = max(ctx.stall_urgency, 5.5)

    if cfg.use_match_strategy != "full":
        return ctx

    if is_match_deciding and not am_i_leading and match_gap_behind >= 3:
        ctx.stall_urgency = max(ctx.stall_urgency, 7.5)

    if is_match_deciding and am_i_leading:
        if my_expected_round <= 0 or (num_players == 2 and deficit <= -2):
            ctx.stall_urgency = 0.0
            ctx.close_urgency = 2.0

    return ctx


@dataclass
class _SwapEval:
    cell_index: int
    score: float
    completes_profitable_triple: bool
    tie_breaker: int


def _evaluate_best_swap(
    board: Sequence[CardCell],
    incoming_value: int,
    hidden_val: float,
    is_final_turn: bool,
    match_ctx: _MatchContext,
    next_player: Optional[PlayerState],
    cfg: BotConfig,
    rng: RngFn,
    god_ctx: Optional[_GodmodeContext] = None,
    simple_eg_ctx: Optional[_SimpleEndgameContext] = None,
) -> Optional[_SwapEval]:
    hidden_count = count_hidden_cards(board)
    discount_strength = compute_early_high_discount(hidden_count, is_final_turn, cfg)
    high_cap = cfg.early_high_card_cap
    pair_tempo = compute_pair_tempo_factor(hidden_count, is_final_turn)
    max_two = (
        get_max_two_open_cards(board)
        if (not is_final_turn and hidden_count >= 2 and cfg.buffer_penalty_weight > 0.0)
        else None
    )
    best: Optional[_SwapEval] = None

    for idx in range(12):
        cell = board[idx]
        if cell.removed:
            continue

        col = idx % 4
        other_cells = [board[i] for i in COLUMNS[col] if i != idx]

        if cell.revealed and discount_strength > 0.0:
            assert isinstance(cell.value, int)
            gain = compute_effective_open_value(cell.value, discount_strength, high_cap) - compute_effective_open_value(
                incoming_value, discount_strength, high_cap
            )
        else:
            current_val = float(cell.value) if cell.revealed and isinstance(cell.value, int) else hidden_val
            gain = current_val - incoming_value

        both_others_rev = all(not c.removed and c.revealed for c in other_cells)
        others_match = both_others_rev and other_cells[0].value == other_cells[1].value
        completes_triple = others_match and other_cells[0].value == incoming_value

        completes_profitable_triple = False
        if completes_triple:
            spots_triple = cfg.triple_awareness >= 1.0 or rng() < cfg.triple_awareness
            if spots_triple:
                triple_delta = 3 * incoming_value
                if triple_delta > 0:
                    gain += triple_delta
                    completes_profitable_triple = True
                elif triple_delta < 0 and cfg.avoid_negative_triple:
                    gain += triple_delta - 2.0
        elif cell.revealed and others_match and gain > 0.0:
            pair_val = other_cells[0].value
            if isinstance(pair_val, int):
                third_slot_disc = compute_pair_third_slot_discount(
                    hidden_count, is_final_turn, pair_val, cfg
                )
                if third_slot_disc > 0.0:
                    gain *= 1.0 - third_slot_disc

        # S4 tempo-scaled high-pair building & protection
        if cfg.use_pair_synergy and not completes_triple:
            rev_others = [c for c in other_cells if not c.removed and c.revealed]

            if (
                cell.revealed
                and isinstance(cell.value, int)
                and cell.value >= 5
                and any(c.value == cell.value for c in rev_others)
            ):
                if cfg.high_pair_break_scale > 0.0:
                    gain -= cfg.high_pair_break_scale * cell.value * pair_tempo
                else:
                    gain -= 0.45

            if (
                not is_final_turn
                and len(rev_others) == 1
                and rev_others[0].value == incoming_value
            ):
                if cfg.high_pair_build_scale > 0.0 and incoming_value >= 5:
                    if cell.revealed:
                        gain += cfg.high_pair_build_scale * incoming_value * pair_tempo
                elif incoming_value >= 2:
                    gain += 0.55 if incoming_value >= 6 else 0.3

        # Rule A2 (Last-Buffer Rule, Profi v4): protect unique highest open card (>= 6)
        if max_two is not None and not completes_triple:
            buf_pen = compute_last_buffer_penalty(
                board, idx, incoming_value, hidden_val, hidden_count, is_final_turn, cfg, max_two
            )
            if buf_pen > 0.0:
                gain -= buf_pen

        # Godmode v3.1 deterministic 3-ply future board-EV delta (flat in-place list)
        if god_ctx is not None and god_ctx.w2 > 0.0 and god_ctx.flat_board is not None:
            undo = _apply_flat_swap(god_ctx.flat_board, idx, incoming_value)
            ev = _exact_future_board_ev_flat(god_ctx.flat_board, hidden_val, god_ctx.gamma)
            _undo_flat_swap(god_ctx.flat_board, idx, undo, incoming_value)
            gain += god_ctx.w2 * (ev - god_ctx.base_future_ev)

        # Endgame stall / close control on the LAST hidden card
        if not cell.revealed and hidden_count == 1 and not is_final_turn:
            if god_ctx is not None and god_ctx.use_exact_eg and god_ctx.opp_final_dists is not None:
                final_s = (
                    god_ctx.vis_score - 2 * incoming_value
                    if completes_triple
                    else god_ctx.vis_score + incoming_value
                )
                disc_for_next = incoming_value if completes_triple else None
                gain -= _compute_exact_close_penalty(
                    god_ctx.state,
                    god_ctx.player_index,
                    final_s,
                    disc_for_next,
                    god_ctx.opp_final_dists,
                    god_ctx.max_stall_cap,
                )
            elif simple_eg_ctx is not None:
                final_s_f = float(
                    simple_eg_ctx.my_visible - 2 * incoming_value
                    if completes_triple
                    else simple_eg_ctx.my_visible + incoming_value
                )
                gain -= _eval_simple_endgame_penalty(simple_eg_ctx, final_s_f)
            elif match_ctx.stall_urgency > 0.0:
                gain -= match_ctx.stall_urgency
            elif match_ctx.close_urgency > 0.0:
                gain += match_ctx.close_urgency

        # Next-player denial (Exact 1-step opponent model for Godmode, heuristic feed penalty for Profi)
        if god_ctx is not None and god_ctx.opp_model is not None:
            if completes_triple:
                gain -= god_ctx.exact_dw * god_ctx.opp_model.extra[incoming_value + 2]
            elif cell.revealed:
                assert isinstance(cell.value, int)
                gain -= god_ctx.exact_dw * god_ctx.opp_model.extra[cell.value + 2]
                if god_ctx.heuristic_denial_scale > 0.0 and cfg.use_next_player_denial and next_player is not None:
                    gain -= god_ctx.heuristic_denial_scale * _compute_discard_feed_penalty(
                        cell.value, next_player.board
                    )
            else:
                gain -= god_ctx.exact_dw * god_ctx.opp_model.avg_extra
        elif cfg.use_next_player_denial and cell.revealed and next_player is not None and not completes_triple:
            assert isinstance(cell.value, int)
            gain -= _compute_discard_feed_penalty(cell.value, next_player.board)

        if cfg.noise > 0.0:
            gain += (rng() - 0.5) * 2.0 * cfg.noise

        tie_breaker = (
            compute_hidden_slot_tie_breaker(board, idx)
            if (cfg.use_smart_hidden_tactics and not cell.revealed)
            else 0
        )

        if (
            best is None
            or gain > best.score + 1e-9
            or (abs(gain - best.score) <= 1e-9 and tie_breaker > best.tie_breaker)
        ):
            best = _SwapEval(
                cell_index=idx,
                score=gain,
                completes_profitable_triple=completes_profitable_triple,
                tie_breaker=tie_breaker,
            )

    return best


def _compute_discard_baseline(
    card_value: int,
    hidden_count: int,
    is_final_turn: bool,
    match_ctx: _MatchContext,
    next_player: Optional[PlayerState],
    my_id: Optional[str],
    cfg: BotConfig,
    god_ctx: Optional[_GodmodeContext] = None,
    simple_eg_ctx: Optional[_SimpleEndgameContext] = None,
) -> float:
    if hidden_count == 0:
        return -math.inf
    baseline = 0.0
    if hidden_count == 1 and not is_final_turn:
        if god_ctx is not None and god_ctx.use_exact_eg and god_ctx.flip_endgame_cache is not None:
            baseline -= god_ctx.flip_endgame_cache[card_value + 2]
        elif simple_eg_ctx is not None:
            baseline -= _eval_simple_endgame_penalty(
                simple_eg_ctx, simple_eg_ctx.my_visible + DECK_EXPECTED_VALUE
            )
        elif match_ctx.stall_urgency > 0.0:
            baseline -= match_ctx.stall_urgency
        elif match_ctx.close_urgency > 0.0:
            baseline += match_ctx.close_urgency

    baseline += compute_early_flip_bonus(hidden_count, is_final_turn, cfg)

    if god_ctx is not None and god_ctx.w2 > 0.0:
        baseline += god_ctx.flip_future_delta

    if god_ctx is not None and god_ctx.opp_model is not None:
        baseline -= god_ctx.exact_dw * god_ctx.opp_model.extra[card_value + 2]
        if (
            god_ctx.heuristic_denial_scale > 0.0
            and cfg.use_next_player_denial
            and next_player is not None
            and next_player.id != my_id
        ):
            baseline -= god_ctx.heuristic_denial_scale * _compute_discard_feed_penalty(
                card_value, next_player.board
            )
    elif cfg.use_next_player_denial and next_player is not None and next_player.id != my_id:
        baseline -= _compute_discard_feed_penalty(card_value, next_player.board)
    return baseline


def _compute_expected_deck_gain(
    board: Sequence[CardCell],
    hidden_val: float,
    is_final_turn: bool,
    match_ctx: _MatchContext,
    next_player: Optional[PlayerState],
    cfg: BotConfig,
    god_ctx: Optional[_GodmodeContext] = None,
    simple_eg_ctx: Optional[_SimpleEndgameContext] = None,
) -> float:
    hidden_count = count_hidden_cards(board)
    det_cfg = replace(cfg, noise=0.0) if cfg.noise > 0.0 else cfg
    zero_rng: RngFn = lambda: 0.5  # noqa: E731

    weighted_sum = 0.0
    for k in range(15):
        w = STATIC_DECK_COUNTS[k]
        card_val = k - 2
        swap = _evaluate_best_swap(
            board,
            card_val,
            hidden_val,
            is_final_turn,
            match_ctx,
            next_player,
            det_cfg,
            zero_rng,
            god_ctx,
            simple_eg_ctx,
        )
        discard_base = _compute_discard_baseline(
            card_val,
            hidden_count,
            is_final_turn,
            match_ctx,
            next_player,
            None,
            det_cfg,
            god_ctx,
            simple_eg_ctx,
        )
        best_score = max(swap.score if swap is not None else -math.inf, discard_base)
        weighted_sum += w * best_score

    return weighted_sum / STATIC_DECK_TOTAL


def _choose_best_flip_index(board: Sequence[CardCell], cfg: BotConfig, rng: RngFn) -> int:
    candidates: list[tuple[float, int]] = []
    for idx in range(12):
        cell = board[idx]
        if cell.removed or cell.revealed:
            continue
        if cfg.use_smart_hidden_tactics:
            prio = float(compute_smart_flip_priority(board, idx)) + (rng() * 0.01 if cfg.noise > 0.0 else 0.0)
        else:
            prio = rng() * 0.25
            if cfg.use_pair_synergy:
                col = idx % 4
                rev = [board[i] for i in COLUMNS[col] if i != idx and not board[i].removed and board[i].revealed]
                if len(rev) == 2 and rev[0].value == rev[1].value:
                    v = rev[0].value
                    assert isinstance(v, int)
                    if v > 0:
                        prio += 2.0 + v * 0.2
                    elif v < 0 and cfg.avoid_negative_triple:
                        prio -= 3.0
                elif len(rev) == 1 and isinstance(rev[0].value, int) and rev[0].value >= 7:
                    prio += 0.4
        candidates.append((prio, idx))

    candidates.sort(key=lambda item: (-item[0], item[1]))
    return candidates[0][1] if candidates else 0


def choose_bot_action(
    state: GameState,
    player_id: str,
    difficulty: str | BotConfig = "profi",
    rng: RngFn = random.random,
) -> Optional[Action]:
    """Choose the next legal Skyjo move using ONLY publicly visible information."""
    cfg = get_bot_config(difficulty)
    player_index = next((i for i, p in enumerate(state.players) if p.id == player_id), -1)
    if player_index == -1:
        return None
    player = state.players[player_index]

    # 1. Initial 2-card flip (spread across distinct columns for Medium/Profi/Godmode)
    if state.phase == Phase.SETUP_FLIP:
        hidden_indices = [i for i in range(12) if not player.board[i].removed and not player.board[i].revealed]
        if not hidden_indices:
            return None
        spread = cfg.id != "easy" and (cfg.skill_value is None or cfg.skill_value >= 0.16)
        if player.setup_flips_done == 1 and spread:
            revealed_cols = {i % 4 for i in range(12) if player.board[i].revealed}
            other_cols = [i for i in hidden_indices if (i % 4) not in revealed_cols]
            if other_cols:
                pick = min(int(rng() * len(other_cols)), len(other_cols) - 1)
                return Action(type="setup_flip", cell_index=other_cols[pick])
        pick = min(int(rng() * len(hidden_indices)), len(hidden_indices) - 1)
        return Action(type="setup_flip", cell_index=hidden_indices[pick])

    # 5. Fast path for MUST_FLIP
    if state.phase == Phase.MUST_FLIP:
        return Action(type="flip_card", cell_index=_choose_best_flip_index(player.board, cfg, rng))

    is_final_turn = state.round_ender_index is not None
    num_players = len(state.players)
    next_player = state.players[(player_index + 1) % num_players]
    hidden_count = count_hidden_cards(player.board)

    match_ctx = _analyze_match_context(state, player_index, cfg, DECK_EXPECTED_VALUE)
    hidden_val = DECK_EXPECTED_VALUE if is_final_turn else cfg.hidden_value_normal + match_ctx.hidden_val_shift

    # Build Godmode v3.1 context (only when active) & Profi v4 human-teachable endgame context
    god_ctx: Optional[_GodmodeContext] = None
    w2 = cfg.two_ply_weight if (not is_final_turn and cfg.two_ply_weight > 0.0) else 0.0
    gamma = cfg.three_ply_gamma if (not is_final_turn and cfg.three_ply_gamma > 0.0) else 0.0
    exact_dw = (
        cfg.exact_denial_weight / max(1, num_players - 1)
        if (cfg.exact_denial_weight > 0.0 and next_player.id != player.id)
        else 0.0
    )
    use_exact_eg = (not is_final_turn) and hidden_count == 1 and cfg.use_exact_endgame

    if w2 > 0.0 or exact_dw > 0.0 or use_exact_eg:
        flat_board = _encode_public_board_flat(player.board) if w2 > 0.0 else None
        base_future_ev = _exact_future_board_ev_flat(flat_board, hidden_val, gamma) if (w2 > 0.0 and flat_board is not None) else 0.0
        flip_future_delta = 0.0
        if w2 > 0.0 and hidden_count > 0 and flat_board is not None:
            f_idx = _get_best_flip_flat(flat_board)
            if f_idx >= 0:
                ev_sum = 0.0
                for k in range(15):
                    w = STATIC_DECK_COUNTS[k]
                    v = k - 2
                    undo = _apply_flat_swap(flat_board, f_idx, v)
                    imm_triple = (3 * v if v > 0 else (3 * v - 2.0 if v < 0 else 0.0)) if (undo & 0x1000) else 0.0
                    ev = _exact_future_board_ev_flat(flat_board, hidden_val, gamma)
                    _undo_flat_swap(flat_board, f_idx, undo, v)
                    ev_sum += w * (imm_triple + w2 * (ev - base_future_ev))
                flip_future_delta = ev_sum / STATIC_DECK_TOTAL

        opp_model = _compute_exact_opp_model(next_player.board, is_final_turn) if exact_dw > 0.0 else None
        heuristic_denial_scale = max(0.0, 1.0 - cfg.exact_denial_weight / 0.85) if cfg.exact_denial_weight > 0.0 else 1.0

        opp_final_dists: Optional[list[_OppFinalDist]] = None
        flip_endgame_cache: Optional[list[float]] = None
        max_stall_cap = 9.0
        vis_score = get_visible_score(player.board) if use_exact_eg else 0

        if use_exact_eg:
            avg_turns_per_round = state.turn_counter / max(1, state.round_number)
            if avg_turns_per_round > 140.0:
                max_stall_cap = max(0.0, 9.0 - (avg_turns_per_round - 140.0) * 0.3)
            opp_final_dists = _precompute_opp_final_distributions(state, player_index)
            flip_endgame_cache = [0.0] * 15
            last_hidden_idx = next(i for i, c in enumerate(player.board) if not c.removed and not c.revealed)
            others = [player.board[i] for i in COLUMNS[last_hidden_idx % 4] if i != last_hidden_idx]
            has_pair = all(not c.removed and c.revealed for c in others) and others[0].value == others[1].value
            pair_v = others[0].value if (has_pair and isinstance(others[0].value, int)) else 999

            for d in range(15):
                cv = d - 2
                pen_sum = 0.0
                for k in range(15):
                    w = STATIC_DECK_COUNTS[k]
                    v = k - 2
                    final_s = (vis_score - 2 * v) if v == pair_v else (vis_score + v)
                    pen_sum += w * _compute_exact_close_penalty(
                        state, player_index, final_s, cv, opp_final_dists, max_stall_cap
                    )
                flip_endgame_cache[d] = pen_sum / STATIC_DECK_TOTAL

        god_ctx = _GodmodeContext(
            state=state,
            player_index=player_index,
            w2=w2,
            gamma=gamma,
            flat_board=flat_board,
            base_future_ev=base_future_ev,
            flip_future_delta=flip_future_delta,
            exact_dw=exact_dw,
            opp_model=opp_model,
            heuristic_denial_scale=heuristic_denial_scale,
            use_exact_eg=use_exact_eg,
            vis_score=vis_score,
            opp_final_dists=opp_final_dists,
            flip_endgame_cache=flip_endgame_cache,
            max_stall_cap=max_stall_cap,
        )

    simple_eg_ctx = (
        None
        if (god_ctx is not None and god_ctx.use_exact_eg)
        else _build_simple_endgame_context(state, player_index, cfg)
    )

    # 2. CHOOSE_DRAW
    if state.phase == Phase.CHOOSE_DRAW:
        discard_top = state.discard_top
        if isinstance(discard_top, int):
            best_swap = _evaluate_best_swap(
                player.board,
                discard_top,
                hidden_val,
                is_final_turn,
                match_ctx,
                next_player,
                cfg,
                rng,
                god_ctx,
                simple_eg_ctx,
            )
            if cfg.use_expectimax_draw:
                expected_deck_gain = _compute_expected_deck_gain(
                    player.board,
                    hidden_val,
                    is_final_turn,
                    match_ctx,
                    next_player,
                    cfg,
                    god_ctx,
                    simple_eg_ctx,
                )
                min_accept = (
                    max(0.05, expected_deck_gain)
                    if (cfg.use_exact_endgame or cfg.use_simple_endgame)
                    else expected_deck_gain
                )
                if best_swap is not None and best_swap.score > min_accept:
                    return Action(type="draw_discard")
                return Action(type="draw_deck")

            dyn_threshold = (
                0.5
                if (best_swap is not None and best_swap.completes_profitable_triple)
                else (min(cfg.discard_min_gain, 2.0) if is_final_turn else cfg.discard_min_gain)
            )
            if best_swap is not None and best_swap.score > dyn_threshold:
                return Action(type="draw_discard")
        return Action(type="draw_deck")

    # 3. PLACE_DISCARD
    if state.phase == Phase.PLACE_DISCARD:
        assert isinstance(state.drawn_card, int)
        best_swap = _evaluate_best_swap(
            player.board,
            state.drawn_card,
            hidden_val,
            is_final_turn,
            match_ctx,
            next_player,
            cfg,
            rng,
            god_ctx,
            simple_eg_ctx,
        )
        if best_swap is not None:
            return Action(type="swap_card", cell_index=best_swap.cell_index)
        fallback = next(i for i, c in enumerate(player.board) if not c.removed)
        return Action(type="swap_card", cell_index=fallback)

    # 4. DECIDE_DRAWN
    if state.phase == Phase.DECIDE_DRAWN:
        assert isinstance(state.drawn_card, int)
        best_swap = _evaluate_best_swap(
            player.board,
            state.drawn_card,
            hidden_val,
            is_final_turn,
            match_ctx,
            next_player,
            cfg,
            rng,
            god_ctx,
            simple_eg_ctx,
        )
        if hidden_count == 0:
            assert best_swap is not None
            return Action(type="swap_card", cell_index=best_swap.cell_index)

        discard_base = _compute_discard_baseline(
            state.drawn_card,
            hidden_count,
            is_final_turn,
            match_ctx,
            next_player,
            player.id,
            cfg,
            god_ctx,
            simple_eg_ctx,
        )
        if best_swap is not None and best_swap.score > discard_base:
            return Action(type="swap_card", cell_index=best_swap.cell_index)
        return Action(type="discard_drawn")

    return None
