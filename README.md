# skyjo-pro-bot — Profi (`D6+S4`) & Godmode (Python)

An empirically optimized, **zero-dependency** Python bot algorithm for **Skyjo** — built with **exact 1-ply Expectimax** and a clean, fully explainable heuristic evaluation function (no neural network or ML framework required).

Developed and validated across **250,000+ paired mirrored-deck simulations** (2-player & 4-player, 100-point & fixed-round modes). Every major strategic component was isolated, stress-tested for evolutionary stability (both `1 vs. 3` and `3 vs. 1`), and verified at **4.5σ to 8.0σ statistical significance** against textbook heuristics, published Skyjo bots, and flat PIMC rollouts.

---

## Core Algorithm (`Profi D6+S4` & `Godmode`)

The bot uses **strictly publicly visible information** (never peeks at face-down cards or deck order) and combines six synergistic mechanisms:

### 1. Hidden-Slot Option Value (`3.8` Baseline)
Although the official 150-card Skyjo deck has an exact mean of **`760 / 150 = 5.067`**, treating a face-down slot as `5.07` is significantly suboptimal. A hidden slot also carries **placeholder option value** (allowing you to reveal and later replace high cards cleanly). Valuing hidden slots at **`3.8`** normally — and switching to exact expected unseen card value only on a player's **forced final turn** — beats `5.07` baselines decisively.

### 2. Exact 1-Ply Expectimax at `CHOOSE_DRAW`
Instead of a static discard threshold, `Profi` computes the exact expected gain of drawing blindly from the draw pile across all 15 card values (`-2..12`):

$$\mathbb{E}[\text{draw\_deck}] = \sum_{c=-2}^{12} P(c) \cdot \max\Big(\text{bestSwap}(c),\; \text{discardBaseline}(c)\Big)$$

- On a **clean board** (all open cards `≤ 2`), deck EV is low (`~1.3`), so taking a `1` from discard (`+2.8`) clearly beats drawing.
- With an **open `12`**, deck EV is high (`~6.9`), so taking a `7` from discard (`+5.0`) is strictly worse than drawing!

### 3. `D6` Early-Game High-Card Discount & Flip Tempo Bonus (+5.4% 2P / +5.0% 4P, `z > 5.1`)
Early in a round (many hidden cards remaining), high open cards (`> 4`) are very likely to be replaced later anyway, while discarding and flipping a face-down card yields crucial **information & tempo**:
- Effective open-card compression for values `v > 4`:
  $$\text{eff}(v) = 4 + (v - 4)\cdot\big(1 - 0.70 \cdot \min(1, \tfrac{h - 1}{8})\big)$$
- Flip information/tempo bonus in `discardBaseline`:
  $$\text{flipBonus}(h) = 2.5 \cdot \min\Big(1, \tfrac{h - 1}{9}\Big)$$
- **Consequence:** Early on (e.g., 10 hidden cards, open `10` or `12`), the bot refuses low-value swaps like `10 → 8` or even `12 → 4` and flips instead — then smoothly switches back to direct point swaps as `h → 1` or on the final turn.

### 4. `S4` Tempo-Scaled High-Pair Building & Protection (+4.6% 2P / +4.2% 4P, ESS `z > 4.7`)
Building high pairs without protecting them loses games; protecting without building has minimal impact. Combining **both**, tapered by remaining tempo $\tau = \min(1, \tfrac{h + 1}{5})$ (and `0` on the final turn):
- **Build bonus (`+0.65 · v · τ`):** Actively turns a revealed card into a high pair (`v ≥ 5`) when the column's 3rd slot is still hidden (e.g., turning `[?, 8, 7]` into `[?, 8, 8]` unlocks a `−24` pt triple jackpot!).
- **Break protection (`−0.50 · v · τ`):** Protects existing high pairs (`≥ 5`) from being broken for minor 1–2 pt gains while turns remain.

### 5. `Taktik F` Zero-Distortion Hidden Tie-Breaker & Smart `MUST_FLIP`
Breaks ties between equal face-down slots without distorting the `3.8` EV threshold (disarm negative pairs `> clean [?,?,?] > dead mixed > low single > high single > never overwrite positive pairs`), and flips columns in priority order (`positive pair > high single ≥ 5 > clean [?,?,?] > low single > dead mixed > negative single > avoid negative pair`).

### 6. Match Strategy & Fair Public Card Counting (`Godmode`)
- **Multi-opponent doubling cushion:** Adjusts opponent expected scores by `0.5 · √h` in 3+ player games to reflect order-statistic variance of `min(opponents)`.
- **Bust danger-zone stall, comeback stall & safe closer mode:** Uses match standings (`total_score` vs. `target_points` / `target_rounds`) when holding the final hidden card.
- **Next-player denial:** Penalizes feeding low cards (`-2..1`) or completing a triple for the immediate next player.
- **`Godmode` tier:** Uses strictly fair public card counting (`discard_pile` + all revealed board cards subtracted from the 150-card multiset) to weight Expectimax probabilities, final-turn unseen mean, and remaining-copy pair synergy.

---

## Empirical Progression (Mirrored-Deck Benchmarks)

Every upgrade was validated on seat-rotated identical decks:

| Upgrade Step | 2P Win Rate *(base 50%)* | 4P Win Rate *(base 25%)* | Significance |
| :--- | :---: | :---: | :---: |
| **1-Ply Expectimax + Taktik F** vs. Static Profi v3 | **55.48%** | **29.81%** | `z = +6.0` / `+6.3` |
| **+ `D6` Early-Game Tempo & High-Card Discount** | **55.38%** *(−6.6 pts)* | **29.98%** *(−6.0 pts)* | `z = +5.27` / `+5.14` |
| **+ `S4` High-Pair Building & Protection** *(1v3)* | **54.60%** *(−5.3 pts)* | **29.15%** *(−3.9 pts)* | `z = +4.51` / `+4.29` |
| **Evolutionary Stability Check** *(3× `S4` vs. 1× `D6`)* | — | **Old drops to 20.39%** *(18.78% in 5R)* | `z = +4.76` / `+4.98` |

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
- `"profi"` *(alias `"hard"`)* — **Profi `D6+S4`** (no card counting, human-teachable)
- `"godmode"` *(alias `"expert"`)* — **Profi `D6+S4` + Fair Public Card Counting**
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
