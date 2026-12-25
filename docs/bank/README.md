# Bank experiments

**English** / [Français](README.fr.md)

**This experiment is outside the PPO trainer on main. We do not recommend it for routine training. Settings and code examples below refer to experimental revision 67d7915 unless otherwise specified.**

After about 1,650 additional iterations in the Absolutions mirror, starting from the PPO-trained v1 on Hugging Face, the reported average win rate against alois-destiny-mirror-v1 remained below 50%. The observed improvement was small. Without a matched PPO-only continuation we cannot isolate the effect of the bank or generalize to other settings.

To reproduce the runs, use a separate worktree. Substitute ea34594 for 67d7915 only for bank-1 and its control. Older versions require a full training checkpoint for resume.

```bash
git worktree add --detach ../ptcg-bank 67d7915
cd ../ptcg-bank && uv sync
```

## Bank-3 · Supervised preferences

Use `--bank-preferences` on its own for the new experiment. Keep `--bank` for the older replay baseline. Both modes are off by default. Start from the same **healthy checkpoint** as the control, in a fresh directory. Run the block below in Bash from the repository root in the experimental worktree. Enter the path to the original `latest.pt` used to start bank-1 and bank-2. Both runs degraded, so avoid their final checkpoints.

The example assumes iteration 5,450 and adds 1,000 iterations. Adjust `--iterations` for a different starting iteration. For a resumed bank-3 run, repeat only the `uv run python scripts/train.py` line. The first launch creates a new directory and stops if it already exists.

**Older checkpoints.** Copy the PyTorch file to `latest.pt` as shown below. With `--resume`, network weights are required. If Adam state, the scaler or past opponents are missing, only the missing components start fresh. If the saved anchor file is missing while the KL penalty is active, training reports it and continues without the penalty.

TensorBoard continues at the saved iteration + 1. **Without an `iteration` field, it starts at 1 with the loaded weights.** In that case, use `--iterations 1000` for 1,000 additional updates for both bank-3 and its control. Keep that target when resuming later. New `iteration_XXXXXX.pt` files retain the counter. Earlier curves stay in their original directory.

```bash
set -o pipefail
read -r -p "Path to the original healthy latest.pt? " checkpoint &&
test -s "$checkpoint" &&
mkdir -p runs &&
mkdir runs/bank-3 &&
cp -- "$checkpoint" runs/bank-3/latest.pt &&
uv run python scripts/train.py --run runs/bank-3 --resume --iterations 6450 --learning-rate 1e-4 --workers 8 --device cuda --eval-opponent greedy:plan_depth=0 --eval-opponent policy:model=alois-destiny-mirror-v1 --bank-preferences 2>&1 | tee -a runs/bank-3.log
```

### Control for bank-3

Reuse control-1 if it ran to the same iteration from the same checkpoint with matching settings. Otherwise run this block in the same shell after bank-3. It uses the original checkpoint path from the prompt above.

```bash
mkdir runs/control-3 &&
cp -- "$checkpoint" runs/control-3/latest.pt &&
uv run python scripts/train.py --run runs/control-3 --resume --iterations 6450 --learning-rate 1e-4 --workers 8 --device cuda --eval-opponent greedy:plan_depth=0 --eval-opponent policy:model=alois-destiny-mirror-v1 2>&1 | tee -a runs/control-3.log
```

Compare full games against both opponents, the held-out puzzles and elapsed time. The older replay runs used `--bank`. Bank-2 added a KL early stop and reduced the weight of the extra PPO rows compared with bank-1.

### How to read the bank-3 run

Workers mine the same policy/value disagreements as before. With `--bank-rollouts 64`, 32 rollouts per option pick a challenger and 32 fresh paired rollouts compare it to the policy favourite. The challenger must beat the favourite by more than `--bank-threshold` (0.15) plus two paired standard errors. The test is applied once. With an odd budget the extra rollout goes to confirmation.

After ordinary PPO, discard pairs whose favourite has changed. Take at most one pair per source game, once, and apply a single supervised SGD step. There are no game restarts, extra PPO rows or saved pairs. This mode ignores `bank.jsonl`. See [how the pair loss and KL check work](../bank.html#preferences).

| Flag | Default | Rationale for the initial experiment |
|---|---:|---|
| `--preference-pairs` | 8 | Maximum and fixed loss divisor K, matching eight workers checking one candidate each. Fewer pairs give a smaller step. |
| `--preference-lr` | 0.0001 | Separate SGD rate, initially the same number as the example PPO rate. Changing the PPO rate leaves this one unchanged. |
| `--preference-probe` | 512 | Maximum number of ordinary decisions sampled without replacement to measure KL at low cost. |
| `--preference-kl` | 0.001 | Undo the supervised step if mean KL from the post-PPO policy exceeds this budget or is nonfinite. |

These are uncalibrated starting values. The probe checks a sample and cannot rule out cumulative drift. In `metrics.jsonl`, compare `preference_candidates`, `preference_confirmed`, `preference_stale` and `preference_pairs` (attempted). `preference_applied` and `preference_rejected` count steps. On attempts, `preference_loss` is the mean per pair before the step, `preference_gain` is the mean confirmation gain and `preference_kl` measures the proposed step even if rolled back.

## Bank-1 and bank-2 · Replay experiments

With `--bank`, workers look for decisions where the policy disagrees with the value head. They play out the candidate moves many times, reshuffling hidden cards. Confirmed mistakes go into a bank. Training restarts some games from these positions and adds one PPO row per measured option. The [illustrated guide](../bank.html) walks through an iteration.

Both experiments used the same flag. **The code version determines which replay algorithm runs.** Revision 67d7915 implements bank-2 replay. Naming a folder `bank-1` at this revision will also run bank-2.

### Check the starting checkpoint

Run these Bash commands from the repository root. Start each run from a separate copy of the same healthy `latest.pt`. It contains the network weights, Adam state, snapshots and iteration. Inspect the saved settings and repeat any non-default training options on the command line, especially `--learning-rate`. The examples assume 5,450 completed iterations and a target of 6,450.

```bash
set -o pipefail
read -r -p "Path to the original healthy latest.pt? " checkpoint &&
test -s "$checkpoint" &&
uv run python -c "import sys, torch; c = torch.load(sys.argv[1], map_location='cpu', weights_only=False); print(c.get('iteration', 0)); print(c.get('train_config', {}))" "$checkpoint"
```

The launch blocks below use `$checkpoint` from this prompt. Run one experiment at a time to compare timings.

### Bank-1 · Original replay and control-1

For historical reproduction, use the code before the replay fix (for example, commit `ea34594`). In the original configuration, each of 32 bank rows in a minibatch of 4,096 ordinary decisions had the weight of 64 ordinary rows. Only the ordinary decisions could trigger the KL early stop. Performance collapsed during the run.

```bash
mkdir -p runs &&
mkdir runs/bank-1 &&
cp -- "$checkpoint" runs/bank-1/latest.pt &&
uv run python scripts/train.py --run runs/bank-1 --resume --iterations 6450 --learning-rate 1e-4 --workers 8 --device cuda --eval-opponent greedy:plan_depth=0 --eval-opponent policy:model=alois-destiny-mirror-v1 --bank 2>&1 | tee -a runs/bank-1.log
```

Run the control from the same starting weights with replay disabled.

```bash
mkdir runs/control-1 &&
cp -- "$checkpoint" runs/control-1/latest.pt &&
uv run python scripts/train.py --run runs/control-1 --resume --iterations 6450 --learning-rate 1e-4 --workers 8 --device cuda --eval-opponent greedy:plan_depth=0 --eval-opponent policy:model=alois-destiny-mirror-v1 2>&1 | tee -a runs/control-1.log
```

### Bank-2 · Reduced row weight and KL early stop

Use the updated branch with the replay fix (`67d7915`). By default, `--bank-weight 1` gives each bank row the same coefficient as one ordinary row. When the mean KL on bank positions exceeds `target_kl`, PPO skips the remaining epochs and records `stopped_by_branch` as 1.

Start in a fresh directory. Resuming a failed replay run would reload both its degraded network and its `bank.jsonl`. Reuse a completed control-1 if the checkpoint and settings match.

```bash
uv sync &&
mkdir -p runs &&
mkdir runs/bank-2 &&
cp -- "$checkpoint" runs/bank-2/latest.pt &&
uv run python scripts/train.py --run runs/bank-2 --resume --iterations 6450 --learning-rate 1e-4 --workers 8 --device cuda --eval-opponent greedy:plan_depth=0 --eval-opponent policy:model=alois-destiny-mirror-v1 --bank 2>&1 | tee -a runs/bank-2.log
```

### Reading the replay logs

Each iteration reports the bank size, positions added (`+`), retired as solved (`s`) or too old (`a`), and candidates verified and accepted. For rejected candidates, `pi` and `v` count how often the policy or the value head picked the best measured move. Bank-2 also reports the bank rows, their clip fraction and KL, and prints `stopped` when the bank triggered the early stop.

Every evaluation scores the 15 held-out [puzzles](../../data/puzzles). Their seeds are excluded from mining. To compare checkpoints, run the following command and substitute `bank-2` for `bank-1` to check the second experiment.

```bash
uv run python scripts/puzzles.py --checkpoint runs/bank-1/latest.pt --checkpoint runs/control-1/latest.pt --details
```
