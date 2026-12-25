# Technical note · Which Greedy should teach Absolutions?

**English** / [Français](README.fr.md)

**Depth 1 won 127 of 200 games against depth 0** with both discard shortcuts enabled on both sides. In the Absolutions mirror alone, depth 1 won 30/50. Looking one action ahead improved the teacher’s play on this panel. How much the network retains after cloning and PPO remains an open question.

## Why separate planning depth from the discard decision?

At `plan_depth=0`, Greedy simulates the candidate card, then compares attacking against ending the turn. At `plan_depth=1`, it can also simulate an intermediate action. For example, it can see that attaching the Castform fetched by Holon Mentor unlocks an attack. Both depths use the same multi-turn threat schedule.

For Mentor, full search evaluates every distinct discard with every legal combination of zero to three Pokémon. On one expensive turn, the decisions before and after Transceiver involved (9 + 10) × 60 = 1,140 positions. Greedy eventually played Adventurer.

- `priority_discards` applies the [matchup priorities](../../docs/heuristic.md#36-two-independent-collection-options), which can single out Espeon ex for discard.
- `fast_mentor_discard` chooses the remaining discard with the highest immediate Φ. It protects the last legal attachment, then single copies of Evolutions when possible. Hand order breaks ties. Greedy still checks all Pokémon combinations for that single discard, reducing the example to 120 positions. It can miss a synergy that emerges only after the search.

The switches are independent and off by default. All three recipes below enable both for collection. We dropped the variant that forced a Supporter decision first. At depth 1, adding it to both shortcuts increased mean time per game from 9.66 to 16.54 seconds on the small panel.

## Greedy results

Each column counts wins for the first agent in 50 games per row. D1 and D0 use the indicated depth with both shortcuts enabled. The baseline uses the corresponding depth with both shortcuts off. The first deck belongs to the first agent.

| Deck 1 / deck 2 | D1 vs D0 | D1 vs baseline D1 | D0 vs baseline D0 |
|---|---:|---:|---:|
| Absolutions / Absolutions | 30 | 27 | 25 |
| Absolutions / Flygon | 42 | 31 | 37 |
| Flygon / Absolutions | 21 | 17 | 13 |
| Flygon / Flygon | 34 | 23 | 24 |
| **Wins in 200 games** | **127 (63.5%)** | **98 (49%)** | **99 (49.5%)** |
| 95% interval | 57.5–69.5% | 45–53% | 45.5–53.5% |

D1 won 63 of 100 games across both cross-matchup directions against D0. D1 won both games on 36 deals, D0 swept 9 and the agents split 55. The two-sided exact sign test on 45 decisive deals gives p ≈ 0.000066. None of the 200 games ended by deck-out. The other two comparisons remain compatible with a small loss or gain from the shortcuts.

**Protocol.** All three contests use the same 100 deals. Play seeds 3,000,000 through 3,000,099 twice each, swapping only the agents. The first 25 deals are Absolutions mirrors, the next 25 Flygon mirrors, then the deck order alternates. Each agent starts 100 times. In [deals.csv](deals.csv), `seat_0` or `seat_1` identifies the first agent’s seat, and 1 denotes its win. There were no draws. Intervals use the 2.5th and 97.5th percentiles of a deal-level bootstrap, preserving both games and 25 deals per deck order. They describe variation across deals on these decks.

**Cost.** In the direct contest, choosing an action took 85.7 ms CPU on average for D1 (11,288 decisions) and 14.1 ms for D0 (10,096), on different positions. A separate self-play recording benchmark on Mac used two deals per matchup. Per-game time includes simulation, encoding and writing to disk, excluding process startup.

| Depth | No shortcuts | Both shortcuts | Time saved |
|---|---:|---:|---:|
| 0 | 6.49 s | 3.19 s | 50.9% |
| 1 | 32.74 s | 9.66 s | 70.5% |

On 194 identical start-of-turn positions, the shortcuts reduced CPU time by 43.1% at depth 0 and 65.8% at depth 1. Machine load and game trajectories affect recording times. Eight games per configuration give only a rough estimate.

## Absolutions mirror runs to launch

- [ ] [D1 · 10,000 games](d1-10k.json) — shared reference.
- [ ] [D1 · 5,000 games](d1-5k.json) — halve the recording budget at fixed depth.
- [ ] [D0 · 10,000 games](d0-10k.json) — change depth at fixed game count.
- [ ] Compare the clones and the three policies after 5,450 PPO iterations on the same deals. Record collection time and decision count. Report the champion separately.

The budgets come from the [Absolutions recipe at commit 0aaae1b](https://github.com/alois-de-la-comble/ptcg-rl/blob/0aaae1b5c9ebf7e2fcbf8d232d2138996481a920/configs/absolutions-mirror.json). The smaller dataset uses the first 5,000 seeds of the reference. One game in 20 is held out (250 or 500). Keeping 8 epochs means that less data also gives fewer clone updates. Changing depth may change game trajectories and decision counts. The comparisons control game count or depth and allow CPU time to vary.

PPO targets 65,536 decisions per iteration, with 80% self-play and 20% snapshots once available. The clone is the initial champion. The 55% promotion threshold over 400 games every 50 iterations comes from the recipe without further calibration. Champions diverge across runs, so internal promotion scores cannot rank the runs on a common scale.

From the repository root, inspect settings with `--print-config`, then run each command separately. Each recipe writes its own data and checkpoints under `runs/absolutions-clone/`.

```bash
uv run python scripts/train_end_to_end.py --config configs/absolutions-clone/d1-10k.json
uv run python scripts/train_end_to_end.py --config configs/absolutions-clone/d1-5k.json
uv run python scripts/train_end_to_end.py --config configs/absolutions-clone/d0-10k.json
```

**Common evaluation.** Compare each clone and final policy against `alois-destiny-mirror-v1` on the same 2,000 deals, giving 4,000 games per checkpoint with seats swapped. The [script](../../scripts/compare_absolutions.py) uses the reference experiment’s evaluation budget and seeds, starting at 4 × 10¹⁵. It may download the model on first use. A draw earns half a point. The 95% interval uses the mean score per deal and 1.96 standard errors. A single training seed cannot measure variation across training runs.

```bash
for variant in d1-10k d1-5k d0-10k; do
  run="runs/absolutions-clone/$variant"
  for checkpoint in clone/latest ppo/iteration_005450 ppo/champion; do
    uv run python scripts/compare_absolutions.py "$run/$checkpoint.pt" > "$run/$checkpoint-vs-main.json"
  done
done
```
