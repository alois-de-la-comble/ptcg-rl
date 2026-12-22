# One experiment file for recording, cloning and PPO

**English** / [Français](README.fr.md)

Use **the same [absolutions-flygon.json](absolutions-flygon.json) file** with all three scripts. From the repository root, run the entire experiment with one command.

```bash
uv run python scripts/train_end_to_end.py --config configs/absolutions-flygon.json
```

Or run the identical stages separately. The file supplies all paths, network sizes, budgets, opponent mixes and learning rates.

```bash
uv run python scripts/clone.py record --config configs/absolutions-flygon.json
uv run python scripts/clone.py fit    --config configs/absolutions-flygon.json
uv run python scripts/train_ppo.py    --config configs/absolutions-flygon.json
```

| JSON setting | Used by | Derived path under `run` |
| --- | --- | --- |
| `matchups` | All stages | Same ordered decks, teachers, sampling weights and opponent overrides |
| `record` | `clone.py record` | `record.data_dir` defaults to `games/` |
| `clone` | `clone.py fit` | `clone.data_dir` follows recording, `clone.run_dir` defaults to `clone/` |
| `train` | `train_ppo.py` | `train.run_dir` defaults to `ppo/`, `train.init` to `clone/latest.pt` |

The launcher saves the complete resolved file at `<run>/config.json`. Pass this file to any command to reproduce the settings. The files inside `games/`, `clone/` and `ppo/` describe individual stages. Keep the clone checkpoint available for the PPO anchor. Set `train.init` to an external checkpoint to start PPO from another model, or to JSON `null` to train from scratch. Both cases skip recording and fitting in the launcher. For a fresh network, configure `train.net`. When starting from a checkpoint, the checkpoint determines the network dimensions.

## Inspect or override the configuration

Append `--print-config` to any command to see the resolved JSON without creating directories or playing games. The order of precedence is explicit CLI options, the smoke preset if enabled, JSON settings, saved settings on PPO resume, then repository defaults. An option changes only its own field. Lists of evaluation opponents and maps of agent weights are replaced as a whole. A matchup's explicit `mix` or `eval_opponents` always takes priority over stage defaults.

The launcher prefixes the standalone flags with `--record-`, `--clone-` and `--train-`. Its unprefixed `--run` moves the entire experiment, including derived paths. On a standalone command `--run` still names that stage's output directory. Use `--help` for the CLI flags and their JSON fields.

```bash
uv run python scripts/train_end_to_end.py --config configs/absolutions-flygon.json \
  --run runs/af-test --record-workers 4 --clone-epochs 3 --train-epochs 2 \
  --train-device cuda --train-lr-scheduler constant --print-config
```

For a CPU pipeline check, use a separate directory.

```bash
uv run python scripts/train_end_to_end.py --config configs/absolutions-flygon.json --smoke --run runs/af-smoke
```

The smoke preset uses 12 games so that the default seeds cover all four ordered matchups after game zero is held out. It uses three recording workers, one game per shard, width 32, one layer, one clone epoch, one PPO iteration (16 games in flight, 2,048 target decisions, one epoch, minibatches of 256) and two evaluation games per matchup per stage. These budgets check the pipeline only.

## Learning rates

Set `clone.learning_rate` and `train.ppo.learning_rate` independently. Choose `constant`, `cosine` or `plateau` in each stage's `scheduler.kind`. The Absolutions and Flygon example uses `cosine` for cloning and `plateau` for PPO. To keep the PPO rate fixed, pass `--train-lr-scheduler constant` to the launcher or `--lr-scheduler constant` to `train_ppo.py`. PPO still defaults to `constant` when no scheduler is configured.

| Scheduler | Clone | PPO |
| --- | --- | --- |
| `constant` | Fixed LR | Fixed LR |
| `cosine` | From initial LR to `min_lr` over all minibatches | From initial LR to `min_lr` over all iterations. Extending `iterations` recomputes the curve at the resumed iteration. |
| `plateau` | Minimize held-out policy cross-entropy after each epoch | Maximize mean win rate after each evaluation, including the final one. Requires evaluation games and at least one opponent. |

PPO averages exact wins divided by games across opponents within each matchup, then gives each evaluated matchup equal weight. This keeps the score independent of training weights and the number of opponents per matchup. A draw counts as zero wins. The score is logged as `eval_mean_win_rate`. Both stages log `learning_rate` at the start of the epoch or iteration and `next_learning_rate` after the scheduler runs.

The preset exposes PyTorch's `ReduceLROnPlateau` defaults. They have not been tuned on these games. The first measurement establishes a baseline. With `patience=10`, the 11th consecutive measurement without improvement multiplies the LR by `factor=0.1`. At the default 50-iteration evaluation interval, the earliest reduction on a regular evaluation is iteration 600. With only 8 clone epochs, use a shorter patience for a reduction to affect fitting.

- `threshold_mode="rel"` and `threshold=0.0001` require a relative improvement strictly greater than 0.01%. Choose `"abs"` for an absolute difference in loss or win rate.
- `cooldown=0` skips no measurements after a reduction. `min_lr=0` sets the floor. `eps=1e-8` suppresses changes no larger than that amount.
- The PPO checkpoint includes the current rate, best score, patience and cooldown counters. An unchanged scheduler and initial LR continue from that state. Changing either starts a new schedule. For a different evaluation panel, use a fresh run to keep scores comparable.

## Resume PPO

```bash
uv run python scripts/train_ppo.py --config runs/absolutions-flygon/config.json --resume --iterations 2000
# Equivalent via the launcher
uv run python scripts/train_end_to_end.py --config runs/absolutions-flygon/config.json --train-resume --train-iterations 2000
```

Both commands target 2,000 total iterations. You can also use `scripts/train_ppo.py --run runs/absolutions-flygon/ppo --resume --iterations 2000` to reuse the last stage settings. A missing checkpoint is an error. Repeating the launcher without resume reuses completed recording shards and stops if a target checkpoint already exists. To restart an interrupted fit, point `clone.py fit` at the same data and a fresh output directory.

## Sampling and budgets

[absolutions-flygon.json](absolutions-flygon.json) assigns equal weights to the two mirrors and both directions of the cross-deck matchup. Each row has a 25% chance per new game in both stages. This is an untuned baseline. The table shows the deterministic recording draw for the default 10,000 games starting at seed `2 × 10¹⁵`. PPO samples independently.

| First deck | Second deck | Recorded games | Held out | Fit |
| --- | --- | ---: | ---: | ---: |
| Absolutions | Absolutions | 2,467 | 130 | 2,337 |
| Absolutions | Flygon ex | 2,411 | 107 | 2,304 |
| Flygon ex | Absolutions | 2,516 | 128 | 2,388 |
| Flygon ex | Flygon ex | 2,606 | 135 | 2,471 |

Both seats use `greedy:plan_depth=1`, the current greedy default. All decisions from both players in a game share the same train/validation split. Long games contribute more labels. Depth 2 remains a [separate teacher experiment](../docs/rl-memo.md#planning-depth-for-the-teacher).

Device selection is automatic (CUDA when available, otherwise CPU). Set `clone.device` and `train.device` to choose devices explicitly.

- **Recording and fit** use 8 workers for recording and evaluation, shards of 100 games, 8 clone epochs, width 128, 3 layers, minibatches of 1,024 and a cosine learning rate starting at 0.001.
- **PPO** starts from `clone/latest.pt` and inherits its matchup list. Its learning rate starts at 0.0003. The KL anchor starts at 0.5 and fades to zero over 200 iterations. The budget is 1,000 iterations targeting 65,536 decisions each. Opponents are 75% self-play, 20% past snapshots and 5% `greedy:plan_depth=0`. Until the first snapshot, self-play receives 95%. Both seats train in self-play.
- **Evaluation** plays 400 games against `greedy:plan_depth=0` for each ordered pair after cloning and every 50 PPO iterations. Compare each row separately in `clone/evaluations.jsonl` and `ppo/evaluations.jsonl`. Check the resolved opponent mix in `ppo/matchups.json`.

## Tracking matchups in TensorBoard

Run `uv run tensorboard --logdir runs` and filter tags by `absolutions:absolutions` to follow the mirror in both stages.

| Tag | Measurement |
| --- | --- |
| `clone/accuracy/<matchup>` | Fraction of held-out decisions where the network's top action matches the teacher, after each epoch |
| `clone/decisions/<matchup>` | Number of held-out decisions behind that accuracy |
| `eval/win_rate/<matchup>/<opponent>` | Fraction of games won against a fixed opponent at each clone or PPO evaluation |

By default, `clone.eval_every` is `0` and only the final epoch gets a win rate. Set it to a positive interval in epochs with `--clone-eval-every N` on the launcher or `--eval-every N` on `clone.py fit`. The last epoch is always evaluated once unless evaluation is disabled with `clone.eval_games=0` or empty opponent lists. Each evaluation reuses the same seeds. With four matchups, one opponent and 400 games per pair, evaluating every epoch costs 12,800 games over eight epochs versus 1,600 for the final epoch alone. The clone scheduler still uses held-out policy loss.

Clone validation groups decisions by the ordered matchup drawn for the recorded game. When both seats use the same teacher, both players' decisions count toward that row. Each decision counts once in the overall `clone/accuracy`. The breakdown reuses the validation pass, including when `clone.eval_games` is zero. It requires the original `record.json` for mixed recordings. A matchup with no validation decisions has no accuracy point. The default smoke run holds out only game zero.

The same values are in `clone/clone.jsonl` and the two stages' `evaluations.jsonl` files. Older runs logged the Absolutions mirror as `eval/win_rate/<opponent>`. On PPO resume, earlier points remain under the old tag and new ones use the explicit matchup.

## Legacy matchup lists

A bare JSON array like [matchups.json](matchups.json) still works. It only supplies the matchup list. Set paths and other options explicitly.

```bash
uv run python scripts/clone.py record --config configs/matchups.json --data runs/mixed-games
uv run python scripts/clone.py fit --data runs/mixed-games --run runs/mixed-clone
uv run python scripts/train_ppo.py --init runs/mixed-clone/latest.pt --run runs/mixed
uv run python scripts/train_ppo.py --resume --run runs/mixed --iterations 2000
```

For PPO from scratch, use `uv run python scripts/train_ppo.py --config configs/matchups.json --run runs/scratch`.

## What goes in the list

Give each ordered matchup one teacher and one PPO mix. For a specialist, set `"teacher": "policy:checkpoint=runs/specialist/latest.pt"` or use `policy:model=<id>` for a published model. A published teacher must support both sides in self-play according to `data/models.json`. If it plays only the first deck, set `"opponent": "greedy"` to record just the specialist's decisions. Local checkpoints have no declared sides.

| Field | Meaning |
| --- | --- |
| `matchup` | Required. In `flygon_ex:absolutions`, the teacher or PPO learner plays Flygon EX. Each player keeps their deck when seats swap. Add `absolutions:flygon_ex` to evaluate the other direction. |
| `weight` | Positive relative weight per game, default `1`. Both recording and PPO draw one row per new game. Weights of 2 and 1 give probabilities of 2/3 and 1/3. Actual game counts fluctuate and longer games contribute more decisions. |
| `teacher` | Agent to imitate, default `greedy`. Use e.g. `greedy:plan_depth=2` to set the planning depth. |
| `opponent` | Recording opponent, defaults to the teacher. Identical agent specs record both players. With different specs only the teacher's actions become labels. |
| `mix` | PPO opponent weights for this row. Omit the whole field to inherit global CLI settings, initially 75% self-play, 20% past snapshots and 5% `greedy:plan_depth=0`. Within an explicit mix, omitted categories have zero weight. For pure self-play use `{"self_play": 1}`. Until the first snapshot its share goes to self-play. Self-play trains both seats. |
| `eval_opponents` | Agent specs for clone and PPO evaluations. Defaults to the stage's `--eval-opponent` options. Use `[]` to skip this row. Each distinct ordered matchup and opponent gets its own `--eval-games` budget per evaluation, rounded up to a multiple of the worker count. |

The example's equal weights illustrate the format. They have not been tuned. With no list or checkpoint, the original Absolutions mirror remains the default.

## Files and precedence

- Recording writes `record.json` and `matchups.json` alongside the shards. A game's seed fixes its draw even if workers change. Keep the same list and order when continuing a recording. The older `--matchup` and `--teacher` options still work for a single entry.
- Fit reads `record.json` automatically. An optional `--config` must contain the same matchup list as the recording. Both fit and PPO save the list in `matchups.json`, `config.json` and `latest.pt`. The PPO list includes resolved opponent weights and evaluation opponents. It can be passed back to `--config`.
- PPO takes the first available list from an explicit `--config`, the resumed checkpoint, or the `--init` checkpoint. Row settings take priority over global defaults. To replace the list itself, pass the edited file with `--config`. Keep the original clone checkpoint available for the PPO anchor.

## Compare printed card attributes on Flygon ex

Use two output directories and one new recording directory. Run these commands in order so the second run reuses the first run's shards. Recordings made without the six Pokémon and five option features lack those columns and must be recorded again.

```bash
uv run python scripts/train_end_to_end.py --config configs/absolutions-flygon.json \
  --record-data runs/af-shared-games --run runs/af-without --no-clone-card-attributes
uv run python scripts/train_end_to_end.py --config configs/absolutions-flygon.json \
  --record-data runs/af-shared-games --run runs/af-with --clone-card-attributes
```

| JSON setting | Default | What the network receives when enabled |
|---|---|---|
| `clone.net.computed_features` | `true` | The heuristic's estimates of damage, Knock Outs and Energy needs |
| `clone.net.card_attributes` | `false` | A learned projection of printed attributes added to each card embedding |

Both commands keep the heuristic inputs enabled. To isolate printed attributes without the heuristic, add `--no-clone-computed-features` to **both** commands. To compare both additions together against neither, add it only to the first command. The encoder records the same columns either way. The model masks disabled heuristic inputs to zero. A warm-started PPO run inherits both switches from its clone checkpoint. For PPO from scratch set the switches under `train.net`.

Compare held-out clone accuracy and cross-entropy on the same decisions, then evaluation win rates separately by matchup. The recipe uses one training seed and asynchronous PPO collection. Repeat with paired seeds to estimate variability. Add `--train-reproducible` to both commands for fixed worker quotas. PPO trajectories can still differ once the policies differ.
