# Training on several matchups

## One network for Absolutions and Flygon ex

Run this from the repository root to record greedy games, fit a single policy and value network, then initialize PPO from that clone.

```bash
uv run python scripts/train_matchups.py --config configs/absolutions-flygon.json --run runs/absolutions-flygon
```

For a CPU pipeline check, add `--smoke` and use a separate directory such as `--run runs/af-smoke`. This preset uses 12 games so that the default seeds cover all four ordered matchups after game zero is held out. It uses three recording workers, one game per shard, width 32, one layer, one clone epoch, one PPO iteration (16 games in flight, 2,048 target decisions, one epoch, minibatches of 256) and two evaluation games per matchup per stage. These small budgets check the pipeline only.

### Sampling and budgets

[absolutions-flygon.json](absolutions-flygon.json) assigns equal weights to the two mirrors and both directions of the cross-deck matchup. Each row has a 25% chance per new game in both stages. This is an untuned baseline. The table shows the deterministic recording draw for the default 10,000 games starting at seed `2 × 10¹⁵`. PPO samples independently.

| First deck | Second deck | Recorded games | Held out | Fit |
| --- | --- | ---: | ---: | ---: |
| Absolutions | Absolutions | 2,467 | 130 | 2,337 |
| Absolutions | Flygon ex | 2,411 | 107 | 2,304 |
| Flygon ex | Absolutions | 2,516 | 128 | 2,388 |
| Flygon ex | Flygon ex | 2,606 | 135 | 2,471 |

Both seats use `greedy:plan_depth=1`, the current greedy default. All decisions from both players in a game share the same train/validation split. Long games contribute more labels. Depth 2 remains a [separate teacher experiment](../docs/rl-memo.md#planning-depth-for-the-teacher).

The full run uses the repository defaults. Device selection is automatic (CUDA when available, otherwise CPU). For explicit device selection, use the separate stages below with `--device` on fit and PPO.

- **Recording and fit** use 8 workers for recording and evaluation, shards of 100 games, 8 clone epochs, width 128, 3 layers, minibatches of 1,024 and a cosine learning rate starting at 0.001.
- **PPO** starts from `clone/latest.pt` and inherits its matchup list. The KL anchor starts at 0.5 and fades to zero over 200 iterations. The budget is 1,000 iterations targeting 65,536 decisions each. Opponents are 75% self-play, 20% past snapshots and 5% `greedy:plan_depth=0`. Until the first snapshot, self-play receives 95%. Both seats train in self-play.
- **Evaluation** plays 400 games against `greedy:plan_depth=0` for each ordered pair after cloning and every 50 PPO iterations. Compare each row separately in `clone/evaluations.jsonl` and `ppo/evaluations.jsonl`. Check the resolved opponent mix in `ppo/matchups.json`.

### Restarting

Repeat the original command to reuse completed recording shards with unchanged settings and teacher code. The launcher stops if a clone or PPO checkpoint already exists. Clone checkpoints are saved after each epoch. Check the last epoch in `clone/clone.jsonl` before using one. A partial fit can be restarted with `scripts/clone.py fit` using the existing games and a fresh output directory.

```bash
# Start PPO once the clone is complete, if PPO has no checkpoint yet.
uv run python scripts/train.py --init runs/absolutions-flygon/clone/latest.pt --run runs/absolutions-flygon/ppo
# Continue an existing PPO checkpoint to a total of 1,000 iterations.
uv run python scripts/train.py --resume --run runs/absolutions-flygon/ppo --iterations 1000
```

Keep the clone at its original path for the anchor. Use a fresh run directory if you change the teacher or switch between the smoke test and full training.

## Custom matchups and separate stages

Edit [matchups.json](matchups.json) and pass it once. Run these commands from the repository root.

```bash
uv run python scripts/clone.py record --config configs/matchups.json --data runs/mixed-games
uv run python scripts/clone.py fit --data runs/mixed-games --run runs/mixed-clone
uv run python scripts/train.py --init runs/mixed-clone/latest.pt --run runs/mixed
uv run python scripts/train.py --resume --run runs/mixed --iterations 2000
```

For PPO from scratch, use `uv run python scripts/train.py --config configs/matchups.json --run runs/scratch`.

## What goes in the list

Give each ordered matchup one teacher and one PPO mix. For a specialist, set `"teacher": "policy:checkpoint=runs/specialist/latest.pt"` or use `policy:model=<id>` for a published model. A published teacher must support both sides in self-play according to `data/models.json`. If it plays only the first deck, set `"opponent": "greedy"` to record just the specialist's decisions. Local checkpoints have no declared sides.

| Field | Meaning |
| --- | --- |
| `matchup` | Required. In `flygon_ex:absolutions`, the teacher or PPO learner plays Flygon EX. Each player keeps their deck when seats swap. Add `absolutions:flygon_ex` to evaluate the other direction. |
| `weight` | Positive relative weight per game, default `1`. Both recording and PPO draw one row per new game. Weights of 2 and 1 give probabilities of 2/3 and 1/3. Actual game counts fluctuate and longer games contribute more decisions. |
| `teacher` | Agent to imitate, default `greedy`. Use e.g. `greedy:plan_depth=2` to set the planning depth. |
| `opponent` | Recording opponent, defaults to the teacher. Identical agent specs record both players. With different specs only the teacher's actions become labels. |
| `mix` | PPO opponent weights for this row. Omit the whole field to inherit global CLI settings, initially 75% self-play, 20% past snapshots and 5% `greedy:plan_depth=0`. Within an explicit mix, omitted categories have zero weight. For pure self-play use `{"self_play": 1}`. Until the first snapshot its share goes to self-play. Self-play trains both seats. |
| `eval_opponents` | Agent specs for evaluation after cloning and during PPO. Defaults to the stage's `--eval-opponent` options. Use `[]` to skip this row. Each distinct ordered matchup and opponent gets its own `--eval-games` budget, rounded up to a multiple of the worker count. |

The example's equal weights illustrate the format. They have not been tuned. With no list or checkpoint, the original Absolutions mirror remains the default.

## Files and precedence

- Recording writes `record.json` and `matchups.json` alongside the shards. A game's seed fixes its draw even if workers change. Keep the same list and order when continuing a recording. The older `--matchup` and `--teacher` options still work for a single entry.
- Fit reads `record.json` automatically. An optional `--config` must match the recording. Both fit and PPO save the list in `matchups.json`, `config.json` and `latest.pt`. The PPO list includes resolved opponent weights and evaluation opponents. It can be passed back to `--config`.
- PPO takes the first available list from an explicit `--config`, the resumed checkpoint, or the `--init` checkpoint. Row settings take priority over global defaults. On resume, `--eval-opponent` replaces the global evaluation list. Supplying any of `--self-play`, `--snapshot-share` or `--opponent` builds a new global mix from the CLI defaults and these flags. Both changes apply only to rows that inherit those settings. To replace the list itself, pass the edited file with `--config`. Keep the original clone checkpoint available for the PPO anchor.
- Check `evaluations.jsonl` for the matchup and opponent on each line. TensorBoard separates these pairs under `eval/win_rate/`. The Absolutions mirror keeps its original tag.
