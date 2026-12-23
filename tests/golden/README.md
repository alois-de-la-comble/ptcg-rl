# Golden replays

**English** / [Français](README.fr.md)

Recorded games that must replay identically. They are the safety net of the refactor that makes room for more decks (`MORE_DECKS_IMPLEMENTATION_PLAN.md`, Phase 0): moving card rules out of the engine's core and card knowledge out of the heuristic must not change a single decision.

## Why

A refactor that changes a decision by accident doesn't crash anything. Absolutions would still play, a little worse, and we would only see it weeks later as a drop in win rate nobody can explain. With the recordings, such a change shows up at the first decision it touches. As long as they replay, everything measured on the current code still holds: the published model and its win rate against greedy, the sweeps in `docs/heuristic.md` and `docs/rl-memo.md`.

## What is recorded

`replays.json`, written by `ptcg_rl/golden.py`:

| Suite | Games | What it covers |
|---|---|---|
| `random-mirror` | random vs random, seeds 0–999 | The engine, through every kind of decision random play reaches |
| `greedy-mirror` | greedy vs greedy, seeds 0–199 | The heuristic as it plays today, turn planner included |
| `greedy-fast-vs-greedy` | `greedy:plan_depth=0` vs greedy, seeds 0–49, seats swapped every other game | The fast variant used as a training opponent |
| `frozen-v1-vs-v2` | `greedy_v1` vs `greedy_v2`, seeds 0–19, seats swapped | The frozen references, which keep their own heuristic but use the engine |

For every game, the file stores:
- the outcome: winner, how the game ended, turns, number of decisions;
- `trace`, a digest of every decision: who decides, the question, each option (kind, label, card, target) and the answer;
- `choices`, the answers themselves, for the heuristic suites. With them, the check can name the first decision that changed.

`encoder` holds a digest of the arrays the network reads, for every decision of `random-mirror`'s games 0–199. The published models must keep seeing exactly the same inputs.

## How to use it

```bash
uv run python scripts/golden.py check            # every game, on every core (~5 min on an M5)
uv run python scripts/golden.py check --quick    # the subset pytest replays
uv run pytest tests/test_golden.py               # the same subset, with the test suite
PTCG_GOLDEN=full uv run pytest tests/test_golden.py   # every game, on one core (~25 min)
```

Run the full check before merging each refactor step. When it fails, it says which game changed and how:
- **an answer changed**: the first decision answered differently, with its question and options;
- **the decisions changed but not the answers**: a question, a label or the order of the options moved. Print the game on both commits and diff them:

  ```bash
  uv run python scripts/golden.py show greedy-mirror 7 > after.txt
  ```

## When to record again

Only when a change is *meant* to change behaviour: a new rule, a heuristic improvement, a new option. Record in a commit of its own, whose message says why the games changed:

```bash
uv run python scripts/golden.py record
```

Never record again to make a failing check pass during a refactor: the failure is the point.

## Determinism

The recordings rely on every game depending only on its seed:
- **Not on the process.** Building them showed the heuristic was not deterministic: it iterated over `set(hand)`, whose order changes with Python's per-process string hashing (`PYTHONHASHSEED`), and broke ties in that order. It now iterates over the hand in its own order (`dict.fromkeys`). Iterating over a set of strings where the order matters brings the problem back. The check reports it as "the agents answer differently from one run to the next".
- **Maybe on the system.** Φ uses `math.log`, whose last bit can differ between C libraries (macOS and Linux). The file says where it was recorded. A difference that only appears on another system may come from there and not from the code.

## Speed baseline

Measured on 2026-12-15 on the M5 (10 cores), before the refactor, one process each. A refactor step must not make greedy more than 5 % slower.

| What | Command | Result |
|---|---|---|
| Engine, random choices, `observe()` at every decision | `uv run python scripts/bench.py --games 2000` | 383 games/s, 68,690 decisions/s |
| Self-play collection, untrained network on CPU | `uv run python scripts/bench_rl.py --games 200` | 37.5 games/s, 6,640 decisions/s (network 54 % of the time) |
| greedy vs greedy, `greedy-mirror` seeds 0–9 | `golden.play` on each game | 6.20 s/game, 52.7 ms/decision |
| `greedy:plan_depth=0` vs greedy, `greedy-fast-vs-greedy` seeds 0–9 | `golden.play` on each game | 4.05 s/game, 32.8 ms/decision |

The greedy timings use recorded games on purpose: as long as the games replay identically, before and after play exactly the same decisions, so the comparison is exact.

```bash
uv run python -c "
import time
from ptcg_rl import golden
for name in ('greedy-mirror', 'greedy-fast-vs-greedy'):
    suite, start, decisions = golden.SUITES_BY_NAME[name], time.perf_counter(), 0
    for seed in range(10):
        decisions += golden.play(suite, seed)['decisions']
    elapsed = time.perf_counter() - start
    print(f'{name}: {elapsed / 10:.2f} s/game, {1000 * elapsed / decisions:.1f} ms/decision')
"
```
