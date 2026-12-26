# skyjo-pro-bot — Profi (`D6+S4`) & Godmode v3 (`3-Ply`) (Python)

An empirically optimized, **zero-dependency** Python bot algorithm for **Skyjo** — built with **deterministic 3-ply Expectimax**, an **exact analytical doubling-risk endgame solver**, and a clean, fully explainable evaluation function (no neural network or ML framework required).

Developed and validated across **350,000+ paired mirrored-deck simulations** (2-player & 4-player, 100-point & fixed-round modes). Every strategic layer — from 1-ply through 5-ply — was isolated, stress-tested for evolutionary stability (`1 vs. 3` and `3 vs. 1`), and verified at high statistical significance.

---

## Core Algorithm (`Profi D6+S4` & `Godmode v3`)

Both tiers use **strictly publicly visible information** (never peek at face-down cards or deck order).

### Profi (`D6+S4` — Human-Teachable 1-Ply Expectimax)
1. **Hidden-Slot Option Value (`3.8` Baseline):** Valuing hidden slots at `3.8` (instead of raw deck mean `760 / 150 = 5.067`) preserves placeholder option value, switching to `5.067` only on a forced final turn.
2. **Exact 1-Ply Expectimax at `CHOOSE_DRAW`:** Evaluates $\mathbb{E}[\text{draw\_deck}] = \sum_{c=-2}^{12} P(c) \cdot \max(\text{bestSwap}(c),\; \text{discardBaseline}(c))$ across all 15 card values instead of a static discard threshold.
3. **`D6` Early-Game High-Card Discount & Flip Tempo Bonus (+5.4% 2P / +5.0% 4P, `z > 5.1`):** Compresses open cards `> 4` early and awards a flip tempo bonus proportional to remaining hidden cards.
4. **`S4` Tempo-Scaled High-Pair Building & Protection (+4.6% 2P / +4.2% 4P, ESS `z > 4.7`):** Builds high pairs (`≥ 5`) onto revealed slots (`+0.65 · v · τ`) and protects existing high pairs (`−0.50 · v · τ`) with $\tau = \min(1, \tfrac{h + 1}{5})$.
5. **`Taktik F` Zero-Distortion Hidden Tie-Breaker & Smart `MUST_FLIP`:** Breaks ties cleanly among hidden slots without distorting the `3.8` EV threshold, and prioritizes high-EV columns during `MUST_FLIP`.
6. **Match Strategy:** Multi-opponent doubling cushion (`0.5 · √h`), bust danger-zone stall, comeback stall, safe closer mode, and next-player feed denial.

### Godmode v3 (Deterministic 3-Ply Expectimax + Exact Doubling Endgame + Exact Denial)
Builds directly on `Profi (D6+S4)` with three deterministic upgrades (`~0.55 ms/move` in JS, zero Monte Carlo noise):

1. **Deterministic 3-Ply Self-Expectimax (`two_ply_weight = 0.80`, `three_ply_gamma = 0.15`):**
   Using flat in-place board mutation, simulates **two full future turns** ($B_0 \to B_1 \to B_2 \to \text{EV}(B_2)$) for every candidate swap — and for `discard_drawn + flip` averaged exactly over all 15 possible revealed values `v ∈ [-2..12]`. Captures queued high-card portfolios (`[12, 11, 10]` vs. `[12, 1, 1]`), two-step pair→triple sequences, `[v, v, ?]` / `[v, v, open]` triple jackpots, and the true opportunity cost of closing early.
2. **Exact Analytical Doubling-Risk Endgame Solver (`use_exact_endgame = True`):**
   When holding 1 hidden card (`!is_final_turn`), computes each opponent's exact 1-turn final improvement (including the exact card handed to the immediate next player on the discard pile) and unseen-card variance, then calculates the exact doubling probability $P(\text{doubled} \mid S_{\text{final}}) = 1 - \prod_i P(S_{\text{opp},i} > S_{\text{final}})$ separately for every closing swap vs. 15-way hidden flip, combined with match-point bust/comeback/closer logic.
3. **Exact 1-Step Opponent-Response Denial (`exact_denial_weight = 0.85 / (N - 1)`):**
   Computes the immediate next player's exact extra Expectimax gain $\max(0, \text{oppSwap}(c) - \text{oppDeckEV})$ for all 15 card values across **every** discard path (revealed swap, hidden swap expectation, triple top card, and discarded drawn card).

> **Why 3-Ply (and neither 4-Ply/5-Ply nor Card Counting)?**
> - **Search depth ceiling:** Testing 1-ply through 5-ply empirically showed **3-ply (`γ = 0.15`)** is the global optimum — beating 2-ply by **`+3.6%` (2P) / `+4.3%` (4P)** (`combined z = +3.72`), while 4-ply and 5-ply over-plan self-turns without intervening opponent turns (3×–30× slower and weaker against Profi).
> - **Card counting verdict:** Fair public card counting was A/B tested over **5,400+ direct head-to-head mirrored games** inside Godmode (`2P: 49.82%, z = -0.20`; `4P: 25.96%, z = +1.08`). With ~80–110 unseen cards remaining in a 150-card deck, the signal is too small to beat static exact Expectimax, so card counting was cleanly removed.

---

## Empirical Progression (Mirrored-Deck Benchmarks)

Every upgrade was validated on seat-rotated identical decks:

| Upgrade Step | 2P Win Rate *(base 50%)* | 4P Win Rate *(base 25%)* | Significance |
| :--- | :---: | :---: | :---: |
| **1-Ply Expectimax + Taktik F** vs. Static Profi v3 | **55.48%** | **29.81%** | `z = +6.0` / `+6.3` |
| **+ `D6` Early-Game Tempo & High-Card Discount** | **55.38%** *(−6.6 pts)* | **29.98%** *(−6.0 pts)* | `z = +5.27` / `+5.14` |
| **+ `S4` High-Pair Building & Protection** *(1v3)* | **54.60%** *(−5.3 pts)* | **29.15%** *(−3.9 pts)* | `z = +4.51` / `+4.29` |
| **Godmode v2 (2-Ply)** vs. **Profi (`D6+S4`)** | **70.70%** *(−21.4 pts)* | **34.75%** *(−8.8 pts)* | `z = +18.51` / `+10.07` |
| **Godmode v3 (3-Ply)** vs. **Godmode v2 (2-Ply)** | **53.58%** *(−4.5 pts)* | **29.25%** *(−3.2 pts)* | `z = +2.48` / `+2.78` *(comb. `+3.72`)* |
| **Godmode v3 (3-Ply)** vs. **Profi (`D6+S4`)** | **70.88%** *(−21.2 pts)* | **34.10%** *(−8.5 pts)* | `z = +14.46` / `+6.65` |

---

## Quickstart

Requires **Python 3.10+** (zero external dependencies).

```bash
git clone https://github.com/Sciddie/skyjo-pro-bot.git
cd skyjo-pro-bot
pip install -e .
```

### Play or Query the Bot

```python
from skyjo_bot import (
    Phase,
    apply_action,
    choose_bot_action,
    create_game_state,
    sanitize_state_for_player,
    start_new_round,
)

state = create_game_state(
    players=[
        {"id": "profi", "name": "Profi", "bot_difficulty": "profi"},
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
```

### Available Difficulty Tiers

- `"easy"` — Beginner-friendly casual bot
- `"medium"` — Solid recreational player
- `"profi"` *(alias `"hard"`)* — **Profi `D6+S4`** (1-ply Expectimax, human-teachable)
- `"godmode"` *(alias `"expert"`)* — **Godmode v3** (3-ply Expectimax + exact doubling endgame + exact denial)
- `"adaptive:<0.0..1.0>"` — Smooth continuous interpolation from `easy` (`0.0`) → `medium` (`0.33`) → `profi` (`0.67`) → `godmode` (`1.0`)

---

## Run Tests & Benchmarks

```bash
# Run unit tests (official rules, Expectimax, D6, S4, fair no-peeking invariants)
PYTHONPATH=src python3 -m unittest discover -s tests -v

# Run reproducible mirrored-deck tournament
PYTHONPATH=src python3 benchmarks/benchmark.py --pairs 150 --players 2
PYTHONPATH=src python3 benchmarks/benchmark.py --pairs 100 --players 4
```

## License

MIT — see [LICENSE](LICENSE).
