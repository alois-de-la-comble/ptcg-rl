# Training on several matchups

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
