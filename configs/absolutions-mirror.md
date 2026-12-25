# Does the new PPO recipe preserve the strength of Absolutions on main?

**English** / [Français](absolutions-mirror.fr.md)

Train only `absolutions:absolutions`, then play the published `main` model, `alois-destiny-mirror-v1`. The [manifest](../data/models.json) records 5,450 PPO iterations and two manual learning rate reductions. The PyTorch weights have the same SHA-256 digest as those on `main` at commit `45940d3`.

## Run on the training machine

From the root of a clean clone, fetch the branch and inspect the [configuration](absolutions-mirror.json).

```bash
git fetch origin
git switch feat/absolutions-mirror-champion-ppo
uv sync --group rl
uv run python scripts/train_end_to_end.py --config configs/absolutions-mirror.json --print-config
```

For a quick CPU pipeline check, use a separate directory. This small network is unsuitable for the final comparison.

```bash
uv run python scripts/train_end_to_end.py --config configs/absolutions-mirror.json --smoke --run runs/absolutions-mirror-smoke
```

Launch the full run in a persistent terminal.

```bash
time uv run python scripts/train_end_to_end.py --config configs/absolutions-mirror.json
```

Once PPO has written `latest.pt`, resume with the saved settings. Keep the clone for the anchor.

```bash
uv run python scripts/train_ppo.py --run runs/absolutions-mirror-champion/ppo --resume --iterations 5450
```

## What changes

- The recipe uses 10,000 depth-one Greedy games, 8 cloning epochs and a target of 65,536 decisions per iteration from the [Flygon preset](absolutions-flygon.json). The 5,450 iterations match the reference budget. Its complete cloning and update history is unknown.
- After recording, no games use Greedy. Cloning uses held-out validation. PPO samples 80% self-play and 20% past snapshots, with 100% self-play until the first snapshot at iteration 10.
- The clone is the first champion. Every 50 iterations, play 200 fresh deals in both directions. Promotion requires at least 220 points out of 400 with half credit for draws. This fixed 55% cutoff uses no statistical test. After 11 duels without promotion, the learning rate is multiplied by 0.1. The patience and reduction settings come from the preset and remain uncalibrated.
- Monitor `ppo/metrics.jsonl` and `ppo/evaluations.jsonl` under `runs/absolutions-mirror-champion/`. The champion drives the scheduler. PPO continues training the current network after every duel.

## Compare with main

The primary result is the iteration 5,450 policy. Report the champion separately and avoid picking the better of the two after seeing the results. The first call may download the reference from Hugging Face.

```bash
run=runs/absolutions-mirror-champion/ppo
uv run python scripts/compare_absolutions.py "$run/iteration_005450.pt" | tee "$run/final-vs-main.json"
uv run python scripts/compare_absolutions.py "$run/champion.pt" | tee "$run/champion-vs-main.json"
```

Both commands use the same 2,000 deals from seed `4000000000000000`, separate from training and promotions. Swap policies on each deal for 4,000 games per model. The proposed budget is configurable with `--deals`. The script reports candidate wins, draws, losses and mean score. The 95% interval uses per-deal averages and a normal approximation (±1.96 standard errors).

An interval entirely below 50% indicates a regression against the reference. An interval spanning 50% leaves the question open. To establish non-inferiority, set an acceptable loss before examining scores. The interval only captures deal variability. A single training run cannot measure variation across training runs or isolate the effect of the opponent mix.
