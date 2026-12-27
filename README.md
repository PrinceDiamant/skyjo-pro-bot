# skyjo-pro-bot — Profi v4 (`1-Ply`), Godmode v3.1 (`3-Ply`) & Continuous Elo Curriculum (Python)

An empirically optimized, **zero-dependency** Python bot algorithm for **Skyjo** — combining:
- **`Profi v4`** (`1500 Elo`): A pure, deterministic, **human-teachable 1-Ply Expectimax** bot distilled directly from 213,000+ Godmode decisions (`92.1%` agreement with 3-Ply Godmode).
- **`Godmode v3.1`** (`1570 Elo`): A deterministic **3-Ply Expectimax** endboss with an exact analytical doubling-risk endgame solver and exact 1-step opponent-response denial (`~0.55 ms/move` in JS, zero Monte Carlo noise).
- **Continuous 5-Stage Taktik-Curriculum & Pairwise Elo** (`600 – 1500 Elo`): Cleanly separated in [`skill_curriculum.py`](src/skyjo_bot/skill_curriculum.py) so `PROFI_V4_FULL` stays 100% readable at full potential while lower ratings learn tactics step-by-step (with zero random noise above `~1085 Elo`).

Developed and validated across **450,000+ paired mirrored-deck simulations** (2-player & 4-player, 100-point & fixed-round modes). Every strategic rule was isolated, stress-tested for evolutionary stability (`1 vs. 3` and `3 vs. 1`), and verified at high statistical significance.

---

## Core Algorithm (`Profi v4` & `Godmode v3.1`)

All tiers use **strictly publicly visible information** (never peek at face-down cards or deck order).

### Profi v4 (Distilled Human-Teachable 1-Ply Expectimax — `1500 Elo`)
Cleanly defined as `PROFI_V4_FULL` in [`src/skyjo_bot/bot.py`](src/skyjo_bot/bot.py):

1. **Hidden-Slot Option Value (`3.8` Baseline):** Valuing hidden slots at `3.8` (instead of raw deck mean `760 / 150 = 5.067`) preserves placeholder option value, switching to `5.067` only on a forced final turn.
2. **Exact 1-Ply Expectimax at `CHOOSE_DRAW`:** Evaluates $\mathbb{E}[\text{draw\_deck}] = \sum_{c=-2}^{12} P(c) \cdot \max(\text{bestSwap}(c),\; \text{discardBaseline}(c))$ across all 15 card values instead of a static discard threshold.
3. **`D6 v4` Early-Game Tempo & High-Card Discount:** Compresses open cards `> 4` (`early_high_card_discount = 0.85`, `span = 6`) and awards an early flip tempo bonus (`early_flip_bonus = 3.2`, `span = 7`) proportional to remaining hidden cards.
4. **`S4` High-Pair Synergy + Opfer-Slot (`pair_third_slot_rate = 0.12`):** Builds high pairs (`≥ 5`) onto revealed slots (`+0.65 · v · τ`), protects existing high pairs (`−0.50 · v · τ`), and discounts the 3rd card of a high-pair column (`[v, v, x]`) because a single matching `v` wipes the entire column (`30+` points at once).
5. **Distilled Rule `B3` Endgame Doubling Heuristic:** On the 1-hidden closing turn, models every opponent's expected last-turn improvement (`−3.5` pts), uses exact post-move `finalS`, and applies a smooth linear doubling-risk ramp combined with match-point bust/comeback/closer logic.
6. **Distilled Rule `A2` Last-Buffer (`buffer_penalty_weight = 0.25`, `span = 6`):** Penalizes eliminating the last open high-card buffer early so future awkward draws still have a safe sink.
7. **`Taktik F` Zero-Distortion Tie-Break & Deterministic `MUST_FLIP`:** Breaks ties cleanly among hidden slots without distorting the `3.8` EV threshold, prioritizes high-EV columns during `MUST_FLIP`, and resolves exact visual ties deterministically **top-row first, then leftmost**.

### Godmode v3.1 (Deterministic 3-Ply Expectimax Endboss — `1570 Elo`)
Builds directly on `Profi v4` with three deterministic upgrades:

1. **Deterministic 3-Ply Self-Expectimax (`two_ply_weight = 0.80`, `three_ply_gamma = 0.15`):**
   Using flat in-place board mutation, simulates **two full future turns** ($B_0 \to B_1 \to B_2 \to \text{EV}(B_2)$) for every candidate swap — and for `discard_drawn + flip` averaged exactly over all 15 possible revealed values `v ∈ [-2..12]`.
2. **Exact Analytical Doubling-Risk Endgame Solver (`use_exact_endgame = True`):**
   When holding 1 hidden card (`!is_final_turn`), computes each opponent's exact 1-turn final improvement (including the exact card handed to the immediate next player on the discard pile) and unseen-card variance, then calculates the exact doubling probability $P(\text{doubled} \mid S_{\text{final}}) = 1 - \prod_i P(S_{\text{opp},i} > S_{\text{final}})$ separately for every closing swap vs. 15-way hidden flip.
3. **Exact 1-Step Opponent-Response Denial (`exact_denial_weight = 0.85 / (N - 1)`):**
   Computes the immediate next player's exact extra Expectimax gain $\max(0, \text{oppSwap}(c) - \text{oppDeckEV})$ for all 15 card values across every discard path.

> **Why 3-Ply (and neither 4-Ply/5-Ply nor Card Counting)?**
> - **Search depth ceiling:** Testing 1-ply through 5-ply empirically showed **3-ply (`γ = 0.15`)** is the global optimum — beating 2-ply by **`+3.6%` (2P) / `+4.3%` (4P)** (`combined z = +3.72`), while 4-ply and 5-ply over-plan self-turns without intervening opponent turns.
> - **Card counting verdict:** Fair public card counting was A/B tested over **5,400+ direct head-to-head mirrored games** (`2P: 49.82%, z = -0.20`; `4P: 25.96%, z = +1.08`). With ~80–110 unseen cards remaining in a 150-card deck, the signal does not beat static exact Expectimax, so card counting was removed.

---

## Continuous 5-Stage Taktik-Curriculum & Pairwise Elo

Instead of adding random noise on top of a strong bot, [`src/skyjo_bot/skill_curriculum.py`](src/skyjo_bot/skill_curriculum.py) constructs any strength from **`600` to `1500` Elo** by gradually unlocking and blending real Skyjo tactics along an **empirically calibrated Bradley-Terry Elo curve** (10/10 strictly monotonic steps):

| Elo Range | Rank / Preset | Active Tactics | Beginner Noise |
| ---: | :--- | :--- | :---: |
| **`600 – 650`** | **Anfänger** (`"easy"` / `"elo:650"`) | Random setup flips, coarse swap threshold, misses triples | Light beginner noise |
| **`1000`** | **Freizeit** (`"medium"` / `"elo:1000"`) | Spread setup, triple awareness, gentle endgame restraint | Near-zero |
| **`~1065`** | *(Baseline: Naive `≤ 4` human tactic)* | Take `≤ 4`, swap highest open or hidden | — |
| **`1150 – 1250`** | **Taktiker** (`"tactician"` / `"elo:1250"`) | **Zero noise** (`noise = 0` from `~1085 Elo` upward), S4 high pairs, Taktik F, B3 endgame, early Expectimax & denial | **`0.0`** |
| **`1500`** | **Profi v4** (`"profi"` / `"elo:1500"`) | Full `PROFI_V4_FULL` (`D6 v4` tempo, Opfer-Slot, Last-Buffer `A2`, full Expectimax & denial) | **`0.0`** |
| **`1570`** | **Godmode v3.1** (`"godmode"` / `"expert"`) | Separate 3-Ply Expectimax endboss | **`0.0`** |

Includes [`update_pairwise_elo()`](src/skyjo_bot/skill_curriculum.py) for fair Chess.com-style **2–8 player Pairwise Elo** updates.

---

## Empirical Progression (Mirrored-Deck Benchmarks)

Every upgrade was validated on seat-rotated identical decks:

| Upgrade Step | 2P Win Rate *(base 50%)* | 4P Win Rate *(base 25%)* | Notes |
| :--- | :---: | :---: | :--- |
| **1-Ply Expectimax + Taktik F** vs. Static Profi v3 | **55.48%** | **29.81%** | `z = +6.0` / `+6.3` |
| **+ `D6` Early-Game Tempo & High-Card Discount** | **55.38%** *(−6.6 pts)* | **29.98%** *(−6.0 pts)* | `z = +5.27` / `+5.14` |
| **+ `S4` High-Pair Building & Protection** *(1v3)* | **54.60%** *(−5.3 pts)* | **29.15%** *(−3.9 pts)* | `z = +4.51` / `+4.29` |
| **Godmode v3 (3-Ply)** vs. **Godmode v2 (2-Ply)** | **53.58%** *(−4.5 pts)* | **29.25%** *(−3.2 pts)* | `comb. z = +3.72` |
| **Profi v4 (Distilled 1-Ply)** vs. **Profi v3.1 (`D6+S4`)** | **66.8%** | **33.6%** *(1v3)* / **83.1%** *(3v1)* | Closes >70% of gap to Godmode |
| **Godmode v3.1 (3-Ply)** vs. **Profi v4 (1-Ply)** | **58.0%** *(−8.6 pts)* | **~29%** | `1570` vs. `1500` Elo |

---

## Quickstart

Requires **Python 3.10+** (zero external dependencies).

```bash
git clone https://github.com/Sciddie/skyjo-pro-bot.git
cd skyjo-pro-bot
pip install -e .
```

### Play, Query by Elo, or Rate Matches

```python
from skyjo_bot import (
    Phase,
    apply_action,
    choose_bot_action,
    create_game_state,
    sanitize_state_for_player,
    start_new_round,
    update_pairwise_elo,
)

state = create_game_state(
    players=[
        {"id": "tactician", "name": "Taktiker 1250", "bot_difficulty": "elo:1250"},
        {"id": "profi", "name": "Profi v4", "bot_difficulty": "profi"},
        {"id": "godmode", "name": "Godmode", "bot_difficulty": "godmode"},
    ],
    settings={"end_mode": "points", "target_points": 100},
)

while state.phase != Phase.GAME_OVER:
    if state.phase == Phase.ROUND_OVER:
        start_new_round(state)
        continue
    actor = (
        next(p for p in state.players if p.setup_flips_done < 2)
        if state.phase == Phase.SETUP_FLIP
        else state.players[state.active_player_index]
    )
    # Fair public view: all hidden cards are None and deck is hidden
    public_view = sanitize_state_for_player(state)
    action = choose_bot_action(public_view, actor.id, actor.bot_difficulty)
    apply_action(state, actor.id, action)

print("Winners:", state.winners)
for p in state.players:
    print(f"  {p.name}: {p.total_score} pts")

# Chess.com-style 2-8 player Pairwise Elo update
rating = update_pairwise_elo(
    current_elo=1100,
    my_score=state.players[0].total_score,
    opponent_scores=[p.total_score for p in state.players[1:]],
    opponent_difficulties=["profi", "godmode"],
    games_played=12,
)
print("New Elo:", rating["next_elo"], f"({rating['delta']:+d})")
```

### Available Difficulty Identifiers

- `"elo:<600..1500>"` — Continuous 5-stage Taktik-Curriculum at any calibrated Elo rating (e.g. `"elo:650"`, `"elo:1000"`, `"elo:1250"`, `"elo:1500"`)
- `"easy"` (`650`), `"medium"` (`1000`), `"tactician"` (`1250`), `"profi"` / `"hard"` (`1500` — pure `PROFI_V4_FULL`)
- `"godmode"` / `"expert"` (`1570` — separate 3-Ply Expectimax endboss)
- `"adaptive:<elo_or_0..1>"` — Adaptive difficulty (accepts calibrated Elo `600..1500` or legacy `0.0..1.0`)

---

## Run Tests & Benchmarks

```bash
# Run unit tests (official rules, Profi v4, Godmode v3.1, Elo curriculum & Pairwise Elo)
PYTHONPATH=src python3 -m unittest discover -s tests -v

# Run reproducible mirrored-deck tournament
PYTHONPATH=src python3 benchmarks/benchmark.py --pairs 150 --players 2
PYTHONPATH=src python3 benchmarks/benchmark.py --pairs 100 --players 4
```

## License

MIT — see [LICENSE](LICENSE).
