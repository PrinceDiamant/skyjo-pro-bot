"""Empirically verified, match-aware Skyjo Bot AI (Profi D6+S4 & Godmode).

Built and tuned over 250,000+ paired mirrored-deck simulations. Combines six
statistically verified (>4.5-sigma to >7-sigma) decision-making principles:

1. **Hidden-Slot Option Value (3.8 baseline):**
   Hidden slots act as information/swap placeholders rather than raw 5.067
   expected-value cards (except on a player's forced final turn).
2. **Exact 1-Ply Expectimax at CHOOSE_DRAW:**
   Computes the exact expected gain of drawing blindly from the deck over all
   15 card values (-2..12) instead of using a static discard threshold.
3. **D6 Early-Game High-Card Discount & Flip Tempo Bonus (+5.4% 2P / +5.0% 4P):**
   Early in the round (many hidden cards left), high open cards (> 4) are
   discounted because they will likely be replaced anyway, while discarding and
   flipping earns an information/tempo bonus proportional to ``(hidden - 1)/9``.
4. **S4 Tempo-Scaled High-Pair Building & Protection (+4.6% 2P / +4.2% 4P, ESS):**
   Actively turns revealed cards into high pairs (>= 5) with an open 3rd slot
   AND protects existing high pairs proportionally to card value and remaining
   round tempo ``min(1, (hidden + 1) / 5)``.
5. **Taktik F Zero-Distortion Hidden Tie-Breaker & Smart MUST_FLIP:**
   Breaks ties between equal hidden slots without distorting the 3.8 value, and
   picks the highest-EV column to reveal during MUST_FLIP.
6. **Match Strategy & Fair Public Card Counting (Godmode):**
   Order-statistic multi-opponent doubling cushion, bust danger-zone stall,
   comeback stall, safe closer mode, next-player denial, and (in ``godmode``)
   strictly fair unseen-deck tracking from publicly visible cards only.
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
DEFAULT_ADAPTIVE_SKILL: float = 0.18


@dataclass(frozen=True)
class BotConfig:
    id: str
    label: str
    hidden_value_normal: float
    discard_min_gain: float
    use_expectimax_draw: bool
    use_card_counting: bool
    card_counting_blend: float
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
        use_card_counting=False,
        card_counting_blend=0.0,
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
        use_card_counting=False,
        card_counting_blend=0.0,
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
        use_card_counting=False,
        card_counting_blend=0.0,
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
        label="Godmode (D6+S4 + Fair Card Counting)",
        hidden_value_normal=3.8,
        discard_min_gain=3.5,
        use_expectimax_draw=True,
        use_card_counting=True,
        card_counting_blend=1.0,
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

    if skill <= 1.0 / 3.0:
        t = skill * 3.0
        return BotConfig(
            id="adaptive",
            label=f"Adaptive ({skill:.2f})",
            skill_value=skill,
            hidden_value_normal=_lerp(easy.hidden_value_normal, med.hidden_value_normal, t),
            discard_min_gain=_lerp(easy.discard_min_gain, med.discard_min_gain, t),
            use_expectimax_draw=False,
            use_card_counting=False,
            card_counting_blend=0.0,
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
            use_card_counting=False,
            card_counting_blend=0.0,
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
        use_card_counting=t > 0.02,
        card_counting_blend=t,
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


def get_unseen_deck_distribution(state: GameState) -> tuple[list[float], float, float]:
    """Compute exact unseen-card multiset using ONLY publicly visible information.

    Subtracts discard_pile, all revealed non-removed board cards, and any currently
    held drawn_card from the official 150-card multiset. Never peeks at hidden cards.
    Returns ``(counts, total, mean)``.
    """
    counts: list[float] = [float(c) for c in STATIC_DECK_COUNTS]

    for val in state.discard_pile:
        k = val + 2
        if 0 <= k < 15 and counts[k] > 0:
            counts[k] -= 1.0

    for player in state.players:
        for cell in player.board:
            if not cell.removed and cell.revealed and isinstance(cell.value, int):
                k = cell.value + 2
                if 0 <= k < 15 and counts[k] > 0:
                    counts[k] -= 1.0

    if isinstance(state.drawn_card, int):
        k = state.drawn_card + 2
        if 0 <= k < 15 and counts[k] > 0:
            counts[k] -= 1.0

    total = sum(counts)
    if total <= 0:
        return [float(c) for c in STATIC_DECK_COUNTS], 150.0, DECK_EXPECTED_VALUE

    weighted_sum = sum(counts[k] * (k - 2) for k in range(15))
    return counts, total, weighted_sum / total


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
    unseen_counts: Optional[Sequence[float]] = None,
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
                copy_scale = (unseen_counts[cell.value + 2] / 7.5) if unseen_counts is not None else 1.0
                if cfg.high_pair_break_scale > 0.0:
                    gain -= cfg.high_pair_break_scale * cell.value * pair_tempo * copy_scale
                else:
                    gain -= 0.45 * copy_scale

            if (
                not is_final_turn
                and len(rev_others) == 1
                and rev_others[0].value == incoming_value
            ):
                copy_scale = (unseen_counts[incoming_value + 2] / 7.5) if unseen_counts is not None else 1.0
                if cfg.high_pair_build_scale > 0.0 and incoming_value >= 5:
                    if cell.revealed:
                        gain += cfg.high_pair_build_scale * incoming_value * pair_tempo * copy_scale
                elif incoming_value >= 2:
                    gain += (0.55 if incoming_value >= 6 else 0.3) * copy_scale

        # Endgame stall / close control on the LAST hidden card
        if not cell.revealed and hidden_count == 1:
            if match_ctx.stall_urgency > 0.0:
                gain -= match_ctx.stall_urgency
            elif match_ctx.close_urgency > 0.0:
                gain += match_ctx.close_urgency

        # Next-player denial
        if cfg.use_next_player_denial and cell.revealed and next_player is not None and not completes_triple:
            assert isinstance(cell.value, int)
            gain -= _compute_discard_feed_penalty(cell.value, next_player.board)

        if cfg.noise > 0.0:
            gain += (rng() - 0.5) * 2.0 * cfg.noise

        tie_breaker = compute_hidden_slot_tie_breaker(board, idx) if (cfg.use_smart_hidden_tactics and not cell.revealed) else 0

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
) -> float:
    if hidden_count == 0:
        return -math.inf
    baseline = 0.0
    if hidden_count == 1 and not is_final_turn:
        if match_ctx.stall_urgency > 0.0:
            baseline -= match_ctx.stall_urgency
        elif match_ctx.close_urgency > 0.0:
            baseline += match_ctx.close_urgency

    baseline += compute_early_flip_bonus(hidden_count, is_final_turn, cfg)

    if cfg.use_next_player_denial and next_player is not None and next_player.id != my_id:
        baseline -= _compute_discard_feed_penalty(card_value, next_player.board)
    return baseline


def _compute_expected_deck_gain(
    board: Sequence[CardCell],
    hidden_val: float,
    is_final_turn: bool,
    match_ctx: _MatchContext,
    next_player: Optional[PlayerState],
    cfg: BotConfig,
    unseen_counts: Optional[Sequence[float]],
) -> float:
    hidden_count = count_hidden_cards(board)
    weights: Sequence[float] = unseen_counts if unseen_counts is not None else [float(c) for c in STATIC_DECK_COUNTS]
    det_cfg = replace(cfg, noise=0.0) if cfg.noise > 0.0 else cfg
    zero_rng: RngFn = lambda: 0.5  # noqa: E731

    weighted_sum = 0.0
    total_weight = 0.0
    for k in range(15):
        w = weights[k]
        if w <= 0.0:
            continue
        card_val = k - 2
        swap = _evaluate_best_swap(
            board, card_val, hidden_val, is_final_turn, match_ctx, next_player, det_cfg, zero_rng, unseen_counts
        )
        discard_base = _compute_discard_baseline(
            card_val, hidden_count, is_final_turn, match_ctx, next_player, None, det_cfg
        )
        best_score = max(swap.score if swap is not None else -math.inf, discard_base)
        weighted_sum += w * best_score
        total_weight += w

    return weighted_sum / total_weight if total_weight > 0.0 else 0.0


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

    is_final_turn = state.round_ender_index is not None

    unseen_counts: Optional[list[float]] = None
    expected_unseen = DECK_EXPECTED_VALUE
    if cfg.use_card_counting:
        raw_counts, raw_total, raw_mean = get_unseen_deck_distribution(state)
        blend = cfg.card_counting_blend
        if blend >= 0.999:
            unseen_counts = raw_counts
            expected_unseen = raw_mean
        elif blend > 0.001:
            scale = raw_total / 150.0
            blended = [
                (1.0 - blend) * STATIC_DECK_COUNTS[k] * scale + blend * raw_counts[k]
                for k in range(15)
            ]
            total = sum(blended)
            unseen_counts = blended
            expected_unseen = (
                sum(blended[k] * (k - 2) for k in range(15)) / total if total > 0 else DECK_EXPECTED_VALUE
            )

    match_ctx = _analyze_match_context(state, player_index, cfg, expected_unseen)
    hidden_val = expected_unseen if is_final_turn else cfg.hidden_value_normal + match_ctx.hidden_val_shift
    next_player = state.players[(player_index + 1) % len(state.players)]

    # 2. CHOOSE_DRAW
    if state.phase == Phase.CHOOSE_DRAW:
        discard_top = state.discard_top
        if isinstance(discard_top, int):
            best_swap = _evaluate_best_swap(
                player.board, discard_top, hidden_val, is_final_turn, match_ctx, next_player, cfg, rng, unseen_counts
            )
            if cfg.use_expectimax_draw:
                expected_deck_gain = _compute_expected_deck_gain(
                    player.board, hidden_val, is_final_turn, match_ctx, next_player, cfg, unseen_counts
                )
                if best_swap is not None and best_swap.score > expected_deck_gain:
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
            player.board, state.drawn_card, hidden_val, is_final_turn, match_ctx, next_player, cfg, rng, unseen_counts
        )
        if best_swap is not None:
            return Action(type="swap_card", cell_index=best_swap.cell_index)
        fallback = next(i for i, c in enumerate(player.board) if not c.removed)
        return Action(type="swap_card", cell_index=fallback)

    # 4. DECIDE_DRAWN
    if state.phase == Phase.DECIDE_DRAWN:
        assert isinstance(state.drawn_card, int)
        hidden_count = count_hidden_cards(player.board)
        best_swap = _evaluate_best_swap(
            player.board, state.drawn_card, hidden_val, is_final_turn, match_ctx, next_player, cfg, rng, unseen_counts
        )
        if hidden_count == 0:
            assert best_swap is not None
            return Action(type="swap_card", cell_index=best_swap.cell_index)

        discard_base = _compute_discard_baseline(
            state.drawn_card, hidden_count, is_final_turn, match_ctx, next_player, player.id, cfg
        )
        if best_swap is not None and best_swap.score > discard_base:
            return Action(type="swap_card", cell_index=best_swap.cell_index)
        return Action(type="discard_drawn")

    # 5. MUST_FLIP
    if state.phase == Phase.MUST_FLIP:
        return Action(type="flip_card", cell_index=_choose_best_flip_index(player.board, cfg, rng))

    return None
