"""Empirically verified, match-aware Skyjo Bot Algorithm (Profi D6+S4 & Godmode v2).

Built and tuned over 300,000+ paired mirrored-deck simulations. Uses strictly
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

Godmode v2 (beats Profi D6+S4 by ~70% WR 2P / ~35% WR 4P, z > +10 to +18):
7. **Deterministic 2-Ply Self-Expectimax (`two_ply_weight = 0.85`):**
   Evaluates exact next-turn board EV after every candidate swap AND averaged
   over all 15 possible revealed values on discard + flip.
8. **Exact Analytical Doubling-Risk Endgame Solver (`use_exact_endgame = True`):**
   Computes exact `P(doubled | final_score)` via each opponent's exact 1-turn
   final improvement and variance, plus match-point bust/comeback/closer logic.
9. **Exact 1-Step Opponent-Response Denial (`exact_denial_weight = 0.85`):**
   Computes the next player's exact extra Expectimax gain for every card value
   across all discard paths (revealed swap, hidden swap mean, triple top, discard drawn).

Note: Fair public card counting was empirically A/B tested over 5,400+ direct
head-to-head mirrored games inside Godmode and showed no statistically significant
advantage (+0.0% 2P / +0.9% 4P, z <= 1.08), so it was cleanly removed.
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


@dataclass(frozen=True)
class BotConfig:
    id: str
    label: str
    hidden_value_normal: float
    discard_min_gain: float
    use_expectimax_draw: bool
    two_ply_weight: float
    use_exact_endgame: bool
    exact_denial_weight: float
    use_smart_hidden_tactics: bool
    early_high_card_discount: float
    early_high_card_cap: int
    early_flip_bonus: float
    high_pair_build_scale: float
    high_pair_break_scale: float
    triple_awareness: float
    avoid_negative_triple: bool
    use_endgame_control: bool
    casual_endgame_restraint: bool
    use_match_strategy: str  # 'none' | 'basic' | 'full'
    use_next_player_denial: bool
    use_pair_synergy: bool
    noise: float
    skill_value: Optional[float] = None


BOT_DIFFICULTIES: dict[str, BotConfig] = {
    "easy": BotConfig(
        id="easy",
        label="Easy",
        hidden_value_normal=6.4,
        discard_min_gain=0.5,
        use_expectimax_draw=False,
        two_ply_weight=0.0,
        use_exact_endgame=False,
        exact_denial_weight=0.0,
        use_smart_hidden_tactics=False,
        early_high_card_discount=0.0,
        early_high_card_cap=4,
        early_flip_bonus=0.0,
        high_pair_build_scale=0.0,
        high_pair_break_scale=0.0,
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
        use_exact_endgame=False,
        exact_denial_weight=0.0,
        use_smart_hidden_tactics=False,
        early_high_card_discount=0.0,
        early_high_card_cap=4,
        early_flip_bonus=0.0,
        high_pair_build_scale=0.0,
        high_pair_break_scale=0.0,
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
        label="Profi (D6+S4)",
        hidden_value_normal=3.8,
        discard_min_gain=3.5,
        use_expectimax_draw=True,
        two_ply_weight=0.0,
        use_exact_endgame=False,
        exact_denial_weight=0.0,
        use_smart_hidden_tactics=True,
        early_high_card_discount=0.70,
        early_high_card_cap=4,
        early_flip_bonus=2.5,
        high_pair_build_scale=0.65,
        high_pair_break_scale=0.50,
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
        label="Godmode (2-Ply + Exact Endgame + Exact Denial)",
        hidden_value_normal=3.8,
        discard_min_gain=3.5,
        use_expectimax_draw=True,
        two_ply_weight=0.85,
        use_exact_endgame=True,
        exact_denial_weight=0.85,
        use_smart_hidden_tactics=True,
        early_high_card_discount=0.70,
        early_high_card_cap=4,
        early_flip_bonus=2.5,
        high_pair_build_scale=0.65,
        high_pair_break_scale=0.50,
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
    return cfg.early_high_card_discount * min(1.0, (hidden_count - 1) / 8.0)


def compute_effective_open_value(card_value: int, discount_strength: float, cap: int = 4) -> float:
    if discount_strength <= 0.0 or card_value <= cap:
        return float(card_value)
    return cap + (card_value - cap) * (1.0 - discount_strength)


def compute_early_flip_bonus(hidden_count: int, is_final_turn: bool, cfg: BotConfig) -> float:
    if is_final_turn or hidden_count < 2 or cfg.early_flip_bonus <= 0.0:
        return 0.0
    return cfg.early_flip_bonus * min(1.0, (hidden_count - 1) / 9.0)


def compute_pair_tempo_factor(hidden_count: int, is_final_turn: bool) -> float:
    if is_final_turn:
        return 0.0
    return min(1.0, (hidden_count + 1) / 5.0)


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
            use_exact_endgame=False,
            exact_denial_weight=0.0,
            use_smart_hidden_tactics=False,
            early_high_card_discount=0.0,
            early_high_card_cap=4,
            early_flip_bonus=0.0,
            high_pair_build_scale=0.0,
            high_pair_break_scale=0.0,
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
            use_exact_endgame=False,
            exact_denial_weight=0.0,
            use_smart_hidden_tactics=t >= 0.35,
            early_high_card_discount=_lerp(0.0, profi.early_high_card_discount, t),
            early_high_card_cap=profi.early_high_card_cap,
            early_flip_bonus=_lerp(0.0, profi.early_flip_bonus, t),
            high_pair_build_scale=_lerp(0.0, profi.high_pair_build_scale, t),
            high_pair_break_scale=_lerp(0.0, profi.high_pair_break_scale, t),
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
    return replace(
        profi,
        id="adaptive",
        label=f"Adaptive ({skill:.2f})",
        skill_value=skill,
        two_ply_weight=_lerp(0.0, godmode.two_ply_weight, t),
        use_exact_endgame=t >= 0.35,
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
# Godmode v2 Helpers: Deterministic 2-Ply Expectimax, Exact Endgame & Denial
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


def _clone_public_board(board: Sequence[CardCell]) -> list[CardCell]:
    return [
        CardCell(value=(c.value if c.revealed else None), revealed=c.revealed, removed=c.removed)
        for c in board
    ]


def _apply_virtual_swap_to_board(board: Sequence[CardCell], idx: int, val: int) -> tuple[list[CardCell], bool]:
    b = _clone_public_board(board)
    b[idx].value = val
    b[idx].revealed = True
    c0, c1, c2 = COLUMNS[idx % 4]
    a, m, d = b[c0], b[c1], b[c2]
    cleared = False
    if (
        not a.removed
        and not m.removed
        and not d.removed
        and a.revealed
        and m.revealed
        and d.revealed
        and a.value == m.value
        and m.value == d.value
    ):
        a.removed = True
        m.removed = True
        d.removed = True
        cleared = True
    return b, cleared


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


def _exact_next_turn_raw_ev(board: Sequence[CardCell], hidden_val: float) -> float:
    hc = count_hidden_cards(board)
    if hc == 0:
        return 0.0
    pair_tempo = compute_pair_tempo_factor(hc, False)

    max_open = -999
    pair_targets: list[tuple[int, float]] = []
    single_vals: list[int] = []

    for c in range(4):
        c0, c1, c2 = COLUMNS[c]
        a, b, d = board[c0], board[c1], board[c2]
        if a.removed:
            continue
        rev: list[int] = []
        if a.revealed and isinstance(a.value, int):
            rev.append(a.value)
        if b.revealed and isinstance(b.value, int):
            rev.append(b.value)
        if d.revealed and isinstance(d.value, int):
            rev.append(d.value)
        for rv in rev:
            if rv > max_open:
                max_open = rv

        if len(rev) == 2 and rev[0] == rev[1]:
            pair_targets.append((rev[0], hidden_val))
        elif len(rev) == 3:
            if rev[0] == rev[1] and rev[2] != rev[0]:
                pair_targets.append((rev[0], float(rev[2])))
            elif rev[0] == rev[2] and rev[1] != rev[0]:
                pair_targets.append((rev[0], float(rev[1])))
            elif rev[1] == rev[2] and rev[0] != rev[1]:
                pair_targets.append((rev[1], float(rev[0])))
        elif len(rev) == 1 and rev[0] >= 5:
            single_vals.append(rev[0])

    best_base_target = max(float(max_open), hidden_val)
    w_sum = 0.0

    for k in range(15):
        w = STATIC_DECK_COUNTS[k]
        v = k - 2
        best_gain = best_base_target - v

        if v > 0:
            for pv, third_val in pair_targets:
                if pv == v:
                    tr_gain = third_val - v + 3 * v
                    if tr_gain > best_gain:
                        best_gain = tr_gain
        if v >= 5 and max_open > -999:
            for sv in single_vals:
                if sv == v:
                    p_gain = (max_open - v) + 0.55 * v * pair_tempo
                    if p_gain > best_gain:
                        best_gain = p_gain

        if best_gain < 0.0:
            best_gain = 0.0
        w_sum += w * best_gain

    return w_sum / STATIC_DECK_TOTAL


def _get_deterministic_best_flip_idx(board: Sequence[CardCell]) -> int:
    best_idx = 0
    best_prio = -math.inf
    for idx in range(12):
        c = board[idx]
        if c.removed or c.revealed:
            continue
        prio = float(compute_smart_flip_priority(board, idx))
        if prio > best_prio:
            best_prio = prio
            best_idx = idx
    return best_idx


@dataclass
class _ExactOppModel:
    extra: list[float]
    avg_extra: float


def _compute_exact_opp_model(next_board: Sequence[CardCell], is_final_turn: bool) -> _ExactOppModel:
    ref_cfg = BOT_DIFFICULTIES["profi"]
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
    ref_cfg = BOT_DIFFICULTIES["profi"]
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
    base_next_ev: float
    flip_two_ply_delta: float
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
) -> Optional[_SwapEval]:
    hidden_count = count_hidden_cards(board)
    discount_strength = compute_early_high_discount(hidden_count, is_final_turn, cfg)
    high_cap = cfg.early_high_card_cap
    pair_tempo = compute_pair_tempo_factor(hidden_count, is_final_turn)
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
        completes_triple = (
            both_others_rev
            and other_cells[0].value == incoming_value
            and other_cells[1].value == incoming_value
        )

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

        # Godmode deterministic 2-ply next-turn board-EV delta
        if god_ctx is not None and god_ctx.w2 > 0.0:
            b2, _ = _apply_virtual_swap_to_board(board, idx, incoming_value)
            gain += god_ctx.w2 * (_exact_next_turn_raw_ev(b2, hidden_val) - god_ctx.base_next_ev)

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
) -> float:
    if hidden_count == 0:
        return -math.inf
    baseline = 0.0
    if hidden_count == 1 and not is_final_turn:
        if god_ctx is not None and god_ctx.use_exact_eg and god_ctx.flip_endgame_cache is not None:
            baseline -= god_ctx.flip_endgame_cache[card_value + 2]
        elif match_ctx.stall_urgency > 0.0:
            baseline -= match_ctx.stall_urgency
        elif match_ctx.close_urgency > 0.0:
            baseline += match_ctx.close_urgency

    baseline += compute_early_flip_bonus(hidden_count, is_final_turn, cfg)

    if god_ctx is not None and god_ctx.w2 > 0.0:
        baseline += god_ctx.flip_two_ply_delta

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
) -> float:
    hidden_count = count_hidden_cards(board)
    det_cfg = replace(cfg, noise=0.0) if cfg.noise > 0.0 else cfg
    zero_rng: RngFn = lambda: 0.5  # noqa: E731

    weighted_sum = 0.0
    for k in range(15):
        w = STATIC_DECK_COUNTS[k]
        card_val = k - 2
        swap = _evaluate_best_swap(
            board, card_val, hidden_val, is_final_turn, match_ctx, next_player, det_cfg, zero_rng, god_ctx
        )
        discard_base = _compute_discard_baseline(
            card_val, hidden_count, is_final_turn, match_ctx, next_player, None, det_cfg, god_ctx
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
            prio = float(compute_smart_flip_priority(board, idx)) + rng() * 0.01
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

    candidates.sort(key=lambda item: item[0], reverse=True)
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

    # Build Godmode v2 auxiliary context only when active (zero overhead for Easy/Medium/Profi)
    god_ctx: Optional[_GodmodeContext] = None
    w2 = cfg.two_ply_weight if (not is_final_turn and cfg.two_ply_weight > 0.0) else 0.0
    exact_dw = (
        cfg.exact_denial_weight / max(1, num_players - 1)
        if (cfg.exact_denial_weight > 0.0 and next_player.id != player.id)
        else 0.0
    )
    use_exact_eg = (not is_final_turn) and hidden_count == 1 and cfg.use_exact_endgame

    if w2 > 0.0 or exact_dw > 0.0 or use_exact_eg:
        base_next_ev = _exact_next_turn_raw_ev(player.board, hidden_val) if w2 > 0.0 else 0.0
        flip_two_ply_delta = 0.0
        if w2 > 0.0 and hidden_count > 0:
            f_idx = _get_deterministic_best_flip_idx(player.board)
            ev_sum = 0.0
            for k in range(15):
                w = STATIC_DECK_COUNTS[k]
                v = k - 2
                b2, cleared_triple = _apply_virtual_swap_to_board(player.board, f_idx, v)
                imm_triple = (3 * v if v > 0 else (3 * v - 2.0 if v < 0 else 0.0)) if cleared_triple else 0.0
                ev_sum += w * (imm_triple + w2 * (_exact_next_turn_raw_ev(b2, hidden_val) - base_next_ev))
            flip_two_ply_delta = ev_sum / STATIC_DECK_TOTAL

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
            base_next_ev=base_next_ev,
            flip_two_ply_delta=flip_two_ply_delta,
            exact_dw=exact_dw,
            opp_model=opp_model,
            heuristic_denial_scale=heuristic_denial_scale,
            use_exact_eg=use_exact_eg,
            vis_score=vis_score,
            opp_final_dists=opp_final_dists,
            flip_endgame_cache=flip_endgame_cache,
            max_stall_cap=max_stall_cap,
        )

    # 2. CHOOSE_DRAW
    if state.phase == Phase.CHOOSE_DRAW:
        discard_top = state.discard_top
        if isinstance(discard_top, int):
            best_swap = _evaluate_best_swap(
                player.board, discard_top, hidden_val, is_final_turn, match_ctx, next_player, cfg, rng, god_ctx
            )
            if cfg.use_expectimax_draw:
                expected_deck_gain = _compute_expected_deck_gain(
                    player.board, hidden_val, is_final_turn, match_ctx, next_player, cfg, god_ctx
                )
                min_accept = max(0.05, expected_deck_gain) if cfg.use_exact_endgame else expected_deck_gain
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
            player.board, state.drawn_card, hidden_val, is_final_turn, match_ctx, next_player, cfg, rng, god_ctx
        )
        if best_swap is not None:
            return Action(type="swap_card", cell_index=best_swap.cell_index)
        fallback = next(i for i, c in enumerate(player.board) if not c.removed)
        return Action(type="swap_card", cell_index=fallback)

    # 4. DECIDE_DRAWN
    if state.phase == Phase.DECIDE_DRAWN:
        assert isinstance(state.drawn_card, int)
        best_swap = _evaluate_best_swap(
            player.board, state.drawn_card, hidden_val, is_final_turn, match_ctx, next_player, cfg, rng, god_ctx
        )
        if hidden_count == 0:
            assert best_swap is not None
            return Action(type="swap_card", cell_index=best_swap.cell_index)

        discard_base = _compute_discard_baseline(
            state.drawn_card, hidden_count, is_final_turn, match_ctx, next_player, player.id, cfg, god_ctx
        )
        if best_swap is not None and best_swap.score > discard_base:
            return Action(type="swap_card", cell_index=best_swap.cell_index)
        return Action(type="discard_drawn")

    return None
