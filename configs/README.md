# One experiment file for recording, cloning and PPO

**English** / [Français](README.fr.md)

To compare Greedy depth and clone game count in the Absolutions mirror, see the [technical note and three recipes](absolutions-clone/README.md).

To compare the new PPO recipe with the published `main` model, follow the [Absolutions mirror protocol](absolutions-mirror.md).

To train or reuse mirror specialists and distil them before all-pairs PPO, see [mirror training](mirrors.md).

The [proposal for shared cloning and mixtures of experts](../docs/multi-deck-moe.md) explains how to test deck specialization and transfer to unseen matchups.

Once the metagame decks and candidates are implemented, use the [transfer experiment across variants](../docs/deck-search.md) to plan the search budget for new lists.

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

`record.shard_games` sets the maximum number of games per shard. The recorder writes `ceil(record.games / record.shard_games)` shards and reports both numbers at startup. For example, 10,000 games at 50 games per shard produce 200 files. Use a fresh recording directory when changing the shard size.

Each worker processes a whole shard. With eight workers, the first eight shards can finish seconds apart, followed by a gap of several minutes before the ninth. Each line reports time since recording started (`min elapsed`) and the duration of the shard that just finished (`shard_… took`). When each worker plays one game at a time, the line also gives the duration and seed of the slowest game in that shard.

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

The smoke preset uses 12 games so that the default seeds cover all four ordered matchups after game zero is held out. It uses three recording workers, one game per shard, width 32, one layer, one clone epoch, one PPO iteration (16 games in flight, 2,048 target decisions, one epoch, minibatches of 256) and two evaluation games per matchup in PPO. These budgets check the pipeline only.

## Learning rates

Set `clone.learning_rate` and `train.ppo.learning_rate` independently. Choose `constant`, `cosine` or `plateau` in each stage's `scheduler.kind`. The Absolutions and Flygon example uses `cosine` for cloning and `plateau` for PPO. To keep the PPO rate fixed, pass `--train-lr-scheduler constant` to the launcher or `--lr-scheduler constant` to `train_ppo.py`. PPO still defaults to `constant` when no scheduler is configured.

| Scheduler | Clone | PPO |
| --- | --- | --- |
| `constant` | Fixed LR | Fixed LR |
| `cosine` | From initial LR to `min_lr` over all minibatches | From initial LR to `min_lr` over all iterations. Extending `iterations` recomputes the curve at the resumed iteration. |
| `plateau` | Minimize held-out policy cross-entropy after each epoch | Track champion promotions. With fixed opponents, track mean win rate. |

### Champion duels

With `train.eval_opponents=["champion"]`, the initial policy becomes the iteration 0 champion. The first duel runs at iteration 50, then every 50 iterations and at the final iteration. Both networks use argmax. Each deal is played twice with the same decks in the same seats and the policies swapped. Each duel uses fresh seeds starting from `eval_seed`. Mirrors require an even game count. If a recipe only lists one cross-deck direction, evaluation adds the reverse with the same budget. To exclude a pairing, disable both directions.

The score is (wins + 0.5 × draws) / games. Every ordered matchup gets the same budget. With four matchups of 400 games, promotion takes at least 880 points out of 1,600. The fixed, inclusive `train.champion_threshold=0.55` uses no statistical test. Set it with `--champion-threshold` or the launcher's `--train-champion-threshold`. Promotion replaces `ppo/champion.pt` and resets patience. PPO continues training the current policy. `latest.pt` also contains the champion, its promotion iteration and the next evaluation seed.

The scheduler tracks the champion iteration. With `patience=10`, the 11th consecutive evaluation without promotion multiplies the LR by `factor=0.1`, first possible at iteration 550. Both are untuned PyTorch defaults. `scheduler.threshold` and `threshold_mode` apply only to cloning and fixed evaluations.

For a fixed benchmark, replace the champion with a list of agents, e.g. `--eval-opponent greedy:plan_depth=0` in `train_ppo.py`. The first measurement establishes the baseline. The score `eval_mean_win_rate` averages win rates by opponent and then by matchup. A draw counts as zero wins. Both stages log `learning_rate` and `next_learning_rate` before and after the scheduler runs.

With fixed opponents, the first possible reduction with the same settings is at iteration 600.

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

## Reduce output size

By default, `record.compress=true` compresses new NPZ shards without loss. Cloning can read compressed and uncompressed shards in the same directory. To disable compression, use `--no-compress` with `clone.py record` or `--no-record-compress` with the launcher.

PPO still saves `latest.pt` with optimizer state and snapshots every `checkpoint_every` iterations and at each evaluation. In champion mode, `champion.pt` holds the most recent promotion or the initial model. The following settings affect only numbered `iteration_*.pt` weights.

| JSON setting | Default | Effect |
|---|---|---|
| `train.keep_last_evaluations` | `10` | Keep the last ten scheduled evaluations, including the final iteration, even with duels disabled. This matches `compare_absolutions.py --last 10`. Set `0` to disable the window or `null` to keep every save, including intermediate ones. |
| `train.keep_promotions` | `false` | Also retain every promoted champion. |
| `train.keep_iterations` | `[]` | Export and protect these iterations even between saves, for example `[500, 1250]`. |

With `train_ppo.py`, use `--keep-last-evaluations 10` or `all`, `--keep-promotions` and `--keep-iteration 500` (repeatable). With `train_end_to_end.py`, prefix these flags with `train-`. Resume manages exports written under this policy and leaves legacy files for explicit cleanup.

**Clean up stopped runs.** The first command estimates savings without changing runs. Review the iteration list before adding `--apply`. Deletion is permanent. Protect weights used as teachers, anchors or recovery points, including the champion at the time.

```bash
uv run python scripts/cleanup_runs.py runs/
uv run python scripts/cleanup_runs.py runs/absolutions-flygon --keep-last-evaluations 10 --keep-promotions --keep-iteration 500
uv run python scripts/cleanup_runs.py runs/absolutions-flygon --keep-last-evaluations 10 --keep-promotions --keep-iteration 500 --apply
```

The script walks subdirectories. It honors protections in `latest.pt` and defaults to ten evaluations for older runs. If no evaluations are logged, it keeps the last numbered saves. Cleanup options apply only to this invocation. The script verifies recompressed shards byte for byte before replacing originals. Use `--no-compress-games` to process only PPO or `--keep-last-evaluations all` to compress games only. Logs, configs, the clone, `latest.pt` and `champion.pt` stay intact.

## Greedy settings

The two blocks are independent. This example enables both options for collection and only priority discards for PPO evaluation.

```json
{
  "greedy_teacher": {"priority_discards": true, "fast_mentor_discard": true},
  "train": {"greedy_eval": {"priority_discards": true, "fast_mentor_discard": false}}
}
```

All switches default to `false`. `greedy_teacher` applies to Greedy teachers and their implicit self-play opponents. `train.greedy_eval` applies to Greedy PPO evaluation opponents, including per-matchup lists. Explicit agent settings such as `greedy:priority_discards=0` take precedence. PPO training mixes and clone evaluation retain their own agents. Changing the evaluation reference can change the score used by the plateau scheduler. Use a separate run directory when comparing variants. See the [play rules](../docs/heuristic.md#36-two-independent-collection-options).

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
- **PPO** starts from `clone/latest.pt` and inherits its matchup list. Its learning rate starts at 0.0003. The KL anchor starts at 0.5 and fades to zero over 200 iterations. The budget is 1,000 iterations targeting 65,536 decisions each. Training uses 80% self-play and 20% past snapshots. Until the first snapshot, all games use self-play. Both seats train in self-play.
- **Evaluation** uses held-out decisions during cloning without extra games. PPO logs per-matchup duels in `ppo/evaluations.jsonl` and the overall score in `ppo/metrics.jsonl`.

## Tracking matchups in TensorBoard

Run `uv run tensorboard --logdir runs` and filter tags by `absolutions:absolutions` to follow the mirror in both stages.

| Tag | Measurement |
| --- | --- |
| `clone/accuracy/<matchup>` | Fraction of held-out decisions where the network's top action matches the teacher, after each epoch |
| `clone/decisions/<matchup>` | Number of held-out decisions behind that accuracy |
| `eval/win_rate/<matchup>/<opponent>` | Fraction of games won |
| `eval/score/<matchup>/champion` | Per-matchup score with half credit for draws |
| `eval/champion_score`, `eval/champion_promoted`, `eval/champion_iteration` | Global score, promotion flag and iteration of the champion faced |

Cloning skips evaluation games by default. With `clone.eval_games=400` and `clone.eval_every=0`, only the final epoch gets a win rate. Set it to a positive interval in epochs with `--clone-eval-every N` on the launcher or `--eval-every N` on `clone.py fit`. The last epoch is always evaluated once unless evaluation is disabled with `clone.eval_games=0` or empty opponent lists. Each evaluation reuses the same seeds. With four matchups, one opponent and 400 games per pair, evaluating every epoch costs 12,800 games over eight epochs versus 1,600 for the final epoch alone. The clone scheduler still uses held-out policy loss.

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
| `mix` | PPO opponent weights for this row. Omit the whole field to inherit global CLI settings, initially 80% self-play and 20% past snapshots. Within an explicit mix, omitted categories have zero weight. For pure self-play use `{"self_play": 1}`. Until the first snapshot its share goes to self-play. Self-play trains both seats. |
| `eval_opponents` | Agent specs for clone and PPO evaluations. Defaults to the stage's `--eval-opponent` options. Use `[]` to skip this row. Each distinct ordered matchup and opponent gets its own `--eval-games` budget per evaluation, rounded up to a multiple of the worker count only for fixed agents. |

The example's equal weights illustrate the format. They have not been tuned. With no list or checkpoint, the original Absolutions mirror remains the default.

## Files and precedence

- Recording writes `record.json` and `matchups.json` alongside the shards. A game's seed fixes its draw even if workers change. Keep the same list and order when continuing a recording. The older `--matchup` and `--teacher` options still work for a single entry.
- Fit reads `record.json` automatically. An optional `--config` must contain the same matchup list as the recording. Both fit and PPO save the list in `matchups.json`, `config.json` and `latest.pt`. The PPO list includes resolved opponent weights and evaluation opponents. It can be passed back to `--config`.
- PPO takes the first available list from an explicit `--config`, the resumed checkpoint, or the `--init` checkpoint. Row settings take priority over global defaults. To replace the list itself, pass the edited file with `--config`. Keep the original clone checkpoint available for the PPO anchor.
