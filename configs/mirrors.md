# Distil one specialist per deck, then train a generalist

**English** / [Français](mirrors.fr.md)

From the repository root, preview the [recipe](mirrors.json), check the pipeline on a small budget and use a separate directory for training.

```bash
uv run python scripts/train_mirrors.py --config configs/mirrors.json --print-config
uv run python scripts/train_mirrors.py --config configs/mirrors.json --smoke --run runs/mirrors-smoke
uv run python scripts/train_mirrors.py --config configs/mirrors.json
```

Greedy records games for missing specialists. The evaluation [Greedy settings](README.md#greedy-settings) only apply when explicitly choosing Greedy as a fixed benchmark.

## Three stages

1. **Teachers.** For each name in `decks`, set its entry in `checkpoints` to a local path such as `runs/flygon/ppo/latest.pt` (relative to the project root) or a published policy such as `policy:model=alois-destiny-mirror-v1`. A missing, empty or `null` entry runs the same pipeline as `train_end_to_end.py` on that mirror alone with `teacher.record`, `teacher.clone` and `teacher.train`. Omit `checkpoints` to train all teachers sequentially. An invalid path fails early. Check local policies yourself as they do not declare which decks they play.
2. **Distillation.** Each teacher plays both seats of its mirror by argmax. `distill.record.games` counts games **per deck**. Each worker batches up to `distill.batch_size` games with one teacher. Both seats contribute. The student minimizes mean per-decision KL(teacher ‖ student) over legal actions at temperature 1, so longer games contribute more. Value targets remain discounted game outcomes. Validation starts with game zero of each mirror and keeps every `validation_every` games thereafter. `clone/accuracy` measures argmax agreement. The student is saved in `distill/clone/latest.pt`.
3. **PPO.** The distilled checkpoint initializes `student/ppo`. Every ordered deck pair, including mirrors, has equal sampling weight per game. Self-play keeps both trajectories. Snapshots and other opponents follow `train.mix`. The optional top-level `evaluate` list, e.g. `["absolutions:flygon_ex", "flygon_ex:absolutions"]`, limits evaluations and thus the plateau scheduler score. All pairs are evaluated by default. See the [experiment guide](README.md) for per-stage settings.

The example uses 2,500 games per deck in each recording, the four-matchup recipe's 10,000 games divided by four. It retains eight epochs and 1,000 PPO iterations. Depth-zero Greedy reduces bootstrap costs. Batch size 32 comes from a Mac benchmark. These are uncalibrated starting points. Cloning still loads its dataset into RAM. Check memory use before scaling up to 20 decks.

## Measuring cross-deck adaptation

The specialist and generalist have separate champions. Both use 80% self-play and 20% snapshots. The clone becomes the initial champion without a self-duel. Promotion requires an overall score of at least 55%. Include both directions of each cross-deck pairing in `evaluate`. To measure initial transfer, use a fixed opponent with `train.eval_initial=true`. With `train.ppo.anchor_mirrors_only=true`, cross-deck decisions contribute zero to the anchor KL. The loss still averages over the whole minibatch, preserving the coefficient on mirror decisions. The example weight starts at 0.5 and reaches zero at iteration 201. To isolate the effect, start from the same clone with the switch off and a separate output directory.

For a cross-deck specialist, use the standard launcher with a single `absolutions:flygon_ex` row for recording and PPO. To isolate PPO coverage, also run this specialist with `--train-init runs/mirrors/distill/clone/latest.pt`, the same anchor settings and the same PPO budget as the generalist. In a direct match swap the models across decks on the same initial deal.

## Resuming and costs

Repeat the same command with `--resume`. The resolved plan lives in `plan.json` and teacher identities in `sources.json`. Completed shards are reused. An incomplete clone restarts from epoch one and PPO resumes from its last checkpoint. Completed stages are kept. Keep checkpoints available. To change the recipe, use a different `--run` and point `checkpoints` at existing teachers such as `runs/mirrors/teachers/flygon_ex/ppo/latest.pt`.

`timings.jsonl` logs elapsed time per stage. With N decks, K missing teachers and B games per row, recording changes from N² × B Greedy games to K × B Greedy games and N × B neural games. Add K full teacher training runs. Exhaustive evaluation still scales quadratically. At 20 decks, 400 games per pair and 20 evaluations mean 3,200,000 games for a single opponent. Use `evaluate` to monitor a fixed panel during training.
