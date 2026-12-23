# Bank experiments

## Bank-3 · Supervised preferences

Use `--bank-preferences` on its own for the new experiment. Keep `--bank` for the older replay baseline. Both modes are off by default. Start from the same **healthy checkpoint** as the control, in a fresh directory. Run the block below in Bash from the repository root on `feat/gpu-inference` after `git pull --ff-only && uv sync`. Enter the path to the original `latest.pt` used to start bank-1 and bank-2. Both runs degraded, so avoid their final checkpoints.

The example assumes iteration 5,450 and adds 1,000 iterations. Adjust `--iterations` for a different starting iteration. For a resumed bank-3 run, repeat only the `uv run python scripts/train.py` line. The first launch creates a new directory and stops if it already exists.

```bash
set -o pipefail
read -r -p "Path to the original healthy latest.pt? " checkpoint &&
test -s "$checkpoint" &&
mkdir -p runs &&
mkdir runs/bank-3 &&
cp -- "$checkpoint" runs/bank-3/latest.pt &&
uv run python scripts/train.py --run runs/bank-3 --resume --iterations 6450 --learning-rate 1e-4 --workers 8 --device cuda --eval-opponent greedy:plan_depth=0 --eval-opponent policy:model=alois-destiny-mirror-v1 --bank-preferences 2>&1 | tee -a runs/bank-3.log
```

## Control

Reuse control-1 if it ran to the same iteration from the same checkpoint with matching settings. Otherwise run this block in the same shell after bank-3. It uses the original checkpoint path from the prompt above.

```bash
mkdir runs/control-3 &&
cp -- "$checkpoint" runs/control-3/latest.pt &&
uv run python scripts/train.py --run runs/control-3 --resume --iterations 6450 --learning-rate 1e-4 --workers 8 --device cuda --eval-opponent greedy:plan_depth=0 --eval-opponent policy:model=alois-destiny-mirror-v1 2>&1 | tee -a runs/control-3.log
```

Compare full games against both opponents, the held-out puzzles and elapsed time. The older replay runs used `--bank`. Bank-2 added a KL early stop and reduced the weight of the extra PPO rows compared with bank-1.

## How to read the run

Workers mine the same policy/value disagreements as before. With `--bank-rollouts 64`, 32 rollouts per option pick a challenger and 32 fresh paired rollouts compare it to the policy favourite. The challenger must beat the favourite by more than `--bank-threshold` (0.15) plus two paired standard errors. The test is applied once. With an odd budget the extra rollout goes to confirmation.

After ordinary PPO, discard pairs whose favourite has changed. Take at most one pair per source game, once, and apply a single supervised SGD step. There are no game restarts, extra PPO rows or saved pairs. This mode ignores `bank.jsonl`. See [how the pair loss and KL check work](../bank.html#preferences).

| Flag | Default | Rationale for the initial experiment |
|---|---:|---|
| `--preference-pairs` | 8 | Maximum and fixed loss divisor K, matching eight workers checking one candidate each. Fewer pairs give a smaller step. |
| `--preference-lr` | 0.0001 | Separate SGD rate, initially the same number as the example PPO rate. Changing the PPO rate leaves this one unchanged. |
| `--preference-probe` | 512 | Maximum number of ordinary decisions sampled without replacement to measure KL at low cost. |
| `--preference-kl` | 0.001 | Undo the supervised step if mean KL from the post-PPO policy exceeds this budget or is nonfinite. |

These are uncalibrated starting values. The probe checks a sample and cannot rule out cumulative drift. In `metrics.jsonl`, compare `preference_candidates`, `preference_confirmed`, `preference_stale` and `preference_pairs` (attempted). `preference_applied` and `preference_rejected` count steps. On attempts, `preference_loss` is the mean per pair before the step, `preference_gain` is the mean confirmation gain and `preference_kl` measures the proposed step even if rolled back.
