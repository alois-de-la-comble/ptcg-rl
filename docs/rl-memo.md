# Memo for the reinforcement learning phase

This memo is for whoever implements phase 5 of [PLAN.md](../PLAN.md): an agent trained in self-play that should beat the heuristic over 60 % of 10,000 games. It doesn't say how to build that agent. It lists what phases 1 to 4 already provide, what each piece is good for, and the traps found along the way. The walkthrough ([docs/index.html](index.html)) shows the same pieces in action.

## 1. The environment

**The decision loop is the whole interface.** `ptcg_rl/engine/game.py`:

```python
game = Game(seed=seed, keep_log=False)     # keep_log=False for speed
while not game.done:
    decision = game.pending                # Decision(player, kind, prompt, options)
    observation = observe(game, decision.player)
    game.step(index)                       # index into decision.options
game.winner, game.end_reason               # winner None on a draw
```

- **Actions are option indices.** The option list changes size at every decision. Decisions with a single option are resolved by the engine (`auto_resolve=True`), so every decision an agent sees is a real choice.
- **Each option is described** by `kind`, `label` (human readable), `card` (the card it's about) and `target` (`(owner, position)`, where position 0 is the Active and i+1 is Bench i). See `ptcg_rl/engine/decisions.py`.
  - Option kinds: `play_basic`, `evolve`, `attach`, `play_trainer`, `use`, `retreat`, `attack`, `end_turn`, `card`, `target`, `count`, `skip`.
  - Decision kinds: `main`, `setup_active`, `setup_bench`, `promote`, `use_power`, `search`, `choose_card`, `choose_target`, `discard`, `discard_bench`, `discard_energy`, `choose_count`.
- **Game ends** (`end_reason`): `all prizes taken`, `no Pokémon left` and `deck out` have a winner. `turn limit` (`max_turns=200`) and a simultaneous win are draws.

**The observation hides what a player can't see,** and adds what a careful player knows (`ptcg_rl/engine/observe.py`; the fields are explained in [heuristic.md](heuristic.md), section 1):
- `me.hand` is the full hand. `opponent.known_hand` holds the cards they were seen to put in their hand.
- `unseen_cards` on each side counts the cards the viewer can't locate, as `{name: count}`. It is never a list, which would leak the deck order.
- `me.prize_cards` is known once the deck has been searched.
- The flags of each side's last turn: `energy_attached`, `supporter_played`, `stadium_played`, `retreated`, `powers_locked`.
- Per Pokémon: damage, energies, stack, condition, `protected`, `turn_played`, `turn_evolved`.
- `observation["decision"]` is the pending question, without the engine-internal option payload.

**Cards.** `data/deck_destiny.json` is the 60-card list: 26 distinct cards, the same for both players. `data/cards.json` has the card text, and `card_db()` gives the definitions: HP, type, Weakness, attacks with costs, and Poké-Power or Poké-Body. Card names identify the cards.

**Reproducibility.**
- A game depends only on its seed and the answers.
- `game.history` lists the answers. `Game.clone()` replays seed and history.
- `clone()` knows the true deck order, so it can't serve as a search model from a player's point of view. A search would need to rebuild a game with the hidden cards sampled from `unseen_cards`. That isn't implemented ([heuristic.md](heuristic.md), section 5).

**Trust and speed.**
- The rules are covered by unit tests per card (`tests/`), a fuzzer that checks invariants before every decision (`scripts/fuzz.py`), and the rulings with their sources ([rulings.md](rulings.md)).
- Throughput with random answers and an observation at every decision is about 250 games per second per core (`scripts/bench.py --mode training`). PLAN.md set a Rust port as the fallback if collection ever falls below about 200 games per second per core.

## 2. Opponents and benchmarks

**Agents** implement `ptcg_rl/agents/base.py`: `start_game(player, seed)`, then `choose(observation) -> index`. A trained policy wrapped as an `Agent` plugs into everything below. It can also be played in the browser (`scripts/play.py --agent <name>` once it's registered in `AGENTS`). The owner's games against the heuristic were the main source of improvements.

| Agent spec | What it is | Cost (CPU, on a busy machine) |
|---|---|---|
| `random` | Uniform over the options | Negligible |
| `greedy` | The heuristic, current default (`plan_depth=1`) | About 3 s per game for one side |
| `greedy:plan_depth=0` | The heuristic without the turn plan, a little weaker | About 0.6 s per game for one side |
| `greedy_v2`, `greedy_v1` | Frozen earlier heuristics, the reference opponents | Similar to greedy |

- **Where the heuristic stands:** about 86 % against random, 91 % against `greedy_v1`, and 55 % against `greedy_v2`.
- **The target** "beat the heuristic over 60 %" presumably means the current `greedy` at its default.
- **Settings** are passed as `greedy:name=value,...`. They are listed with their defaults in `ptcg_rl/heuristic/settings.py`, and an unknown name is rejected. This gives cheap variations of the opponent, for example a weaker opponent early in training, or a pool of opponents.

**Matches.** `ptcg_rl/arena.py`:
- `play_match([a, b], games, workers, first_seed)` plays the games in parallel and swaps seats every other game. `summarize` prints win rate with its 95 % margin, prizes, turns and deck outs.
- The margin is about ±2.2 points at 2000 games and ±3.1 at 1000, near 50 %.
- `scripts/sweep_mirror.py` compares variants against a fixed opponent on the same seeds. Its protocol is described in [heuristic.md](heuristic.md) ("A second reference opponent").

## 3. The heuristic as a teacher and a source of features

The heuristic was built in layers that only read the observation, so that each one carries over to learning ([heuristic.md](heuristic.md), "Why this shape").

| Piece | Where | What it gives |
|---|---|---|
| `evaluate(observation)` | `ptcg_rl/heuristic/evaluation.py` | `Evaluation(phi, components, values)` |
| `features(observation)` | `ptcg_rl/heuristic/evaluation.py` | Φ, its components, the raw values behind them, and attack facts per side |
| `GreedyAgent.option_scores(observation)` | `ptcg_rl/agents/greedy.py` | One score per option |
| `position_from_observation` | `ptcg_rl/heuristic/position.py` | A light model of the position, cheap to copy, with `content_key()` for caching |
| forward model, planner, reply | `ptcg_rl/heuristic/forward.py`, `planner.py`, `reply.py` | Apply an option, plan the rest of the turn, simulate the opponent's next attack |

### Φ

- **Properties:**
  - Φ is antisymmetric: my Φ is minus the opponent's.
  - A finished game is ±100 (`PHI_GAME_OVER`).
  - An ongoing position is typically within a few units of 0.
  - One evaluation costs about 0.3 ms.
- **Uses foreseen in heuristic.md:** reward shaping γ·Φ(s′) − Φ(s), and pre-training a value head.
- **How well it predicts the winner.** The fit in [heuristic.md](heuristic.md) ("Fitted weights") was made at the start of each turn of greedy self-play. Rescaled, Φ predicts the winner with log-loss 0.644 and 66 % accuracy. Weights fitted for prediction played worse. The hand component predicts winning, but pursuing a big hand means compulsive drawing and deck outs. Φ is a decent but noisy value estimate.

### Option scores

`option_scores` was written to be reused for behaviour cloning. The scale is not uniform across decision kinds:
- **Decisions the forward model handles** (main actions, targets, searches, powers) score the best end-of-turn Φ, plus 10⁻⁶ × Φ right after the option.
- **The owner's rules shift some scores.**
  - "Attach before ending the turn" puts the turn-ending options exactly 1 below the best attachment.
  - Holding Absol ex and Jolteon ★ in hand pushes their bench option below ending the turn.
  - A free-retreat promote gets +100.
- **Setup decisions** use rule scores, not Φ.
- **`choose_count`** scores −|n − target|.
- **Decisions the model doesn't know** score "unchanged position". They are counted in `agent.unhandled`.

A softmax over these scores needs a temperature per decision kind, or a rank-based target.

### Self-play data

`scripts/fit_weights.py` already plays greedy games and records the components of Φ at the start of each turn with the final outcome. It is a working example of collecting labelled positions.

## 4. Traps found so far

- **Python hash randomization.** The heuristic iterates over sets of card names in a few places, and string hashing differs per process. So two processes can break ties differently, and the same seed can give a different game. Fix `PYTHONHASHSEED` when exact replays matter. Worker processes in a pool each get their own hash seed.
- **Deck outs.** Drawing always looks good to a value function that counts cards in hand. The heuristic's first version lost all its games to deck outs ([heuristic.md](heuristic.md), "Greedy agent"). Expect a learned policy to meet the same temptation.
- **Same seeds for every variant.** A comparison on different seeds needs several times more games for the same margin.
- **Cost of the heuristic as an opponent.** A game takes the engine a few milliseconds and greedy a few seconds, so collection against greedy is bound by the opponent, not by the engine. Without the plan, greedy is about 5 times faster than with it and only a little weaker.
- **The forward model is approximate.** `attacks.py` ignores effects beyond damage (paralysis, discarded energy, the power lock). It can't stand in for the engine as a simulator.

## 5. Friction points you may hit

The architecture review of 05/12/2026 flagged these for the moment they are needed. None was changed in advance.

- **Greedy identifies decisions by their prompt text** and parses some labels. Structured fields (the source card, the attack name, the zone a card comes from) could be added to `observe`'s decision view if an encoder needs them. Adding keys doesn't affect the frozen agents.
- **The translation from a decision to its outcomes** (`_outcomes`, `_main_action`, `_target`, `_power`, `_choose_card` in `greedy.py`) lives in the agent. It could move into `ptcg_rl/heuristic/`, if a learner needs the heuristic's outcomes without its policy.
- **`arena.play_game` has no per-decision hook.** `fit_weights.py` copies the game loop to record samples, and trajectory collection would need the same.
- **Deck-specific data** is spread over several heuristic modules (card values, powers, search Trainers), and a few rule constants are spread over the engine and the heuristic. This matters for other decks and other years' rules, not for this phase.
