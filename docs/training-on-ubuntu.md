# Training the Absolutions mirror agent on Ubuntu

**English** / [Français](training-on-ubuntu.fr.md)

This guide takes an Ubuntu machine with an NVIDIA GPU from nothing to a trained network you can play against. It was written for an RTX 3070 with an Intel Core i7. Other NVIDIA cards work the same way, only faster or slower.

The training has three stages, all run from this repository:

1. **Record** about 10,000 games of the heuristic agent `greedy` playing itself (about 2 hours).
2. **Clone** greedy: train the network to choose greedy's option at each decision (minutes).
3. **PPO**: let the network improve by playing, starting from the clone (hours to days).

For several matchups, use [one experiment file](../configs/README.md) with `scripts/train_matchups.py` or pass it unchanged to each step with `--config`. The [Absolutions and Flygon example](../configs/absolutions-flygon.json) includes the training budgets and learning rate schedules. Set `train.scheduler.kind` to `"plateau"` to reduce the PPO learning rate when evaluation win rates stop improving.

Why the first two stages exist, and what PPO does, is explained in [ppo.html](ppo.html) (section 9, "The head start, in practice"). In short: a network that starts from random play never learns to take prizes. Measured numbers are in [rl-memo.md](rl-memo.md), sections 8 and 9.

| Stage | Where it runs | Rough time on i7 + RTX 3070 |
|---|---|---|
| Record 10,000 greedy games | CPU, 8 processes | about 2 hours |
| Clone, 8 epochs | GPU | 5 to 15 minutes, plus 1 minute of evaluation games |
| PPO, 1,000 iterations (65M decisions) | CPU processes play, GPU learns | 2 to 5 hours |

These times are estimates scaled from a Mac. Step 5 measures the real ones.

## 1. Check the machine

**The NVIDIA driver.** The lock file installs PyTorch built for CUDA 13, which needs driver 580 or newer.

```bash
nvidia-smi
```

The top right of its output says `CUDA Version: 13.x` or higher if the driver is recent enough. If the command is missing, or shows a CUDA version below 13:

```bash
sudo ubuntu-drivers list          # drivers available for this card
sudo apt install nvidia-driver-580   # or a newer number from the list
sudo reboot
```

If no driver 580 or newer is offered for your Ubuntu version, see "Troubleshooting" at the end.

**Tools.** git to get the code, curl to install uv, tmux to keep training running after you close the terminal:

```bash
sudo apt update && sudo apt install -y git curl tmux
```

**Room.** About 8 GB of disk: 5 to 6 GB for PyTorch with CUDA, 2 GB for the recorded games. 16 GB of RAM is comfortable: cloning holds the recorded games in memory (about 2.5 GB for 10,000 games).

**Cores.** The number of physical cores decides how many game-playing processes to run:

```bash
lscpu | grep -E "^Core|^Socket|^Model name"
```

Physical cores are "Core(s) per socket" × "Socket(s)". Use that number minus one as `--workers` below, so the main process keeps a core. The commands below use 8; change it to match.

## 2. Install the repository

[uv](https://docs.astral.sh/uv/) installs the right Python (3.13, from `.python-version`) and every dependency from the lock file:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.local/bin/env          # or open a new terminal
git clone https://github.com/alois-de-la-comble/ptcg-rl.git
cd ptcg-rl
uv sync
```

On Linux, the PyTorch package from PyPI already includes CUDA, so `uv sync` needs no extra option. If the repository is private, sign in to GitHub first (`gh auth login`, or clone with an SSH key).

## 3. Check that everything works

```bash
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name())"
```

It should print `True NVIDIA GeForce RTX 3070`. `False` means PyTorch can't see the driver: go back to step 1.

```bash
uv run pytest -q
```

About 140 tests, under a minute. They include a tiny version of all three stages.

## 4. Record greedy's games

Everything long runs inside tmux, so that it survives a closed terminal or a dropped SSH connection:

```bash
tmux new -s train
```

Detach with `Ctrl+B` then `D`. Come back later with `tmux attach -t train`.

```bash
uv run python scripts/clone.py record --data runs/greedy-games --games 10000 --workers 8
```

- It prints a line per 100 games, with the time left.
- If it stops for any reason, run the same command again: the batches already on disk are kept.
- `runs/` is not tracked by git, so nothing here gets committed.
- `--teacher greedy:plan_depth=0` records a weaker greedy (without its turn plan) about 5 times faster. The full `greedy` is the default because it plays better and plays like its owner.

## 5. Clone greedy

```bash
uv run python scripts/clone.py fit --data runs/greedy-games --run runs/clone --workers 8
```

It prints one line per epoch, then plays 400 evaluation games against `greedy:plan_depth=0`.

- **"agrees"** is how often the network's most likely option is greedy's, on games it never trained on. On the Mac, with 4,000 games of the weaker greedy, it reached 69 %. Expect about as much or more here.
- **The evaluation** gave 39 % on the Mac. Anything clearly above 0 % means the clone plays real games.
- The result is `runs/clone/latest.pt`. It already plays in the browser (step 9).

## 6. A short PPO run to measure the machine

Three iterations, to see real timings before committing hours:

```bash
uv run python scripts/train.py --run runs/smoke --init runs/clone/latest.pt --workers 8 --iterations 3 --eval-every 3 --eval-games 64
```

Each iteration prints a line like this:

```
it     2   66012 dec   690 games  collect   5.1s  update   4.2s  ent 0.752  kl 0.0140  clip 0.14  ev 0.66  lag 0.8  turns 19  ...
```

- `collect` + `update` is the time per iteration. 1,000 iterations take 1,000 times that.
- With CUDA and workers enabled, look for `update on cuda` and `workers' inference on cuda` at startup. If the update runs on CPU, check step 3. Add `--no-gpu-inference` for CPU inference while keeping updates on CUDA.
- If `collect` is much longer than `update`, try a few more `--workers`. If the whole machine is struggling, use fewer.

Delete the smoke run afterwards with `rm -r runs/smoke`.

## 7. The real training run

In tmux:

```bash
uv run python scripts/train.py --run runs/warm --init runs/clone/latest.pt --workers 8 --iterations 1000 2>&1 | tee -a runs/warm.log
```

- **What happens.** Each iteration plays about 65,000 decisions (about 600 games) and then updates the network once. Opponents: 75 % itself, 20 % its past copies, 5 % `greedy:plan_depth=0`. It saves a checkpoint every 20 iterations, and every 50 it plays 400 evaluation games against `greedy:plan_depth=0`.
- **The anchor.** For the first 200 iterations, the loss also pays for drifting away from the clone, less and less (the `anchor` and `kl` at the end of each line). After that, only wins and losses count.
- **Stopping and continuing.** `Ctrl+C` stops it. To continue from the last checkpoint (at most 20 iterations lost), repeat the command with `--resume` in place of `--init runs/clone/latest.pt`. To train longer, give a larger `--iterations` with `--resume`.

How long to train is the open question. A reasonable plan:
- 1,000 iterations (65M decisions, a few hours), then look at the evaluations.
- If the win rate against `greedy:plan_depth=0` is still rising, continue to 3,000 or more with `--resume --iterations 3000`.
- About 10⁹ decisions (15,000 iterations, 1.5 to 3 days) is the order of magnitude expected to beat the heuristic. That is not guaranteed.

## 8. Watching it train

**TensorBoard** draws every number of the log as a curve, one point per iteration, and puts all runs under `runs/` on the same charts. Start it on the Ubuntu machine, in a second tmux window (`Ctrl+B` then `C`; switch windows with `Ctrl+B` then a window number):

```bash
uv run tensorboard --logdir runs
```

It only listens locally. From your own computer, forward its port through SSH and open http://127.0.0.1:6006:

```bash
ssh -L 6006:127.0.0.1:6006 <user>@<ubuntu-machine>
```

The charts come in groups:

| Group | What is in it |
|---|---|
| `eval` | Win rate against each evaluation opponent, every 50 iterations: the curve that counts |
| `ppo` | The update: `approx_kl`, `clip_fraction`, `explained_variance`, `entropy`, the losses, and `anchor_kl` and `anchor_weight` while the anchor is on, `skipped_steps` (see Troubleshooting), `learning_rate` (constant: `--learning-rate`, also after a resume) |
| `games` | Training games: win rate per opponent, turns, draw share, turn limit share, policy lag |
| `speed` | Seconds to collect and to update, decisions per second |
| `clone` | The cloning run: loss and agreement per epoch, on training and held-out games, and the `learning_rate` at the start of each epoch (it decays to 0 along a cosine) |

Type a pattern in "Filter tags" to see a few charts together, for example `eval|kl|explained`. A resumed run continues its curves from the checkpoint. The same numbers are in `metrics.jsonl` and `evaluations.jsonl`, for analysis.

**The log**, in tmux or with `tail -f runs/warm.log`. Healthy values (from [ppo.html](ppo.html), section 8):

| Column | Healthy | Worrying |
|---|---|---|
| `kl` | 0.01 to 0.02 | above 0.05 for many iterations |
| `clip` | 0.1 to 0.3 | near 1 |
| `ev` (value explained variance) | 0.5 to 0.8, rising | falling toward 0 |
| `ent` (entropy) | slowly falling | collapsing toward 0 early |
| `lag` | below 1 | above 2: lower `--games-in-flight` |

**The evaluations**, the number that counts:

```bash
grep "eval vs" runs/warm.log
```

All results are also in `runs/warm/metrics.jsonl` (one line per iteration) and `runs/warm/evaluations.jsonl`.

**The GPU**, now and then, in another terminal:

```bash
watch -n 10 nvidia-smi
```

The memory used should stay roughly flat. Steady growth over the first hour would mean a leak worth reporting.

**Against the full greedy**, now and then. Training evaluates against the weaker greedy because the full one is 5 times slower. To check a checkpoint against the full one (2,000 games, about 10 to 20 minutes):

```bash
OMP_NUM_THREADS=1 uv run python scripts/simulate.py --agents policy:checkpoint=runs/warm/latest.pt greedy --games 2000 --workers 8 --first-seed 3000000000000000
```

`OMP_NUM_THREADS=1` keeps the 8 processes from fighting over the cores. The seed keeps these games away from the seeds used for training.

## 9. Playing against it

**On the Ubuntu machine, from another computer.** Start the game server on Ubuntu (it only listens locally):

```bash
uv run python scripts/play.py --no-browser --agent policy:checkpoint=runs/warm/latest.pt
```

Then, on your own computer, forward its port through SSH and open http://127.0.0.1:8000. One SSH connection can forward TensorBoard too:

```bash
ssh -L 8000:127.0.0.1:8000 -L 6006:127.0.0.1:6006 <user>@<ubuntu-machine>
```

**On your own computer.** Copy a checkpoint over and play it there. `iteration_XXXXXX.pt` files hold the network (a few MB) and, for recent saves, the iteration number. `latest.pt` also holds the optimizer and past copies.

```bash
scp <user>@<ubuntu-machine>:ptcg-rl/runs/warm/iteration_001000.pt .
```

```bash
uv run python scripts/play.py --agent policy:checkpoint=iteration_001000.pt
```

**Share it.** If it plays well, or plays in an interesting way, let everyone play it: upload it to the Hugging Face Hub and open a pull request that adds it to the list of models. The guide is [publishing-models.md](publishing-models.md).

## Troubleshooting

- **`torch.cuda.is_available()` is `False`.** Check `nvidia-smi` first. If it shows CUDA below 13 and no newer driver is offered, install a PyTorch built for your CUDA version from the [PyTorch site](https://pytorch.org/get-started/locally/) inside the project environment, for example `uv pip install torch --index-url https://download.pytorch.org/whl/cu126`. A later `uv sync` will put the CUDA 13 build back, so run commands with `uv run --no-sync` afterwards.
- **Out of memory while cloning.** Record fewer games, or delete some `shard_*.npz` files: `fit` trains on whatever shards are in the directory.
- **CUDA out of memory during PPO.** Lower `--minibatch` (default 4,096), for example to 2,048.
- **Half precision.** On a GPU, the update runs the network in fp16 (about 1.3 times faster on a Mac, more on an RTX card). A step whose fp16 gradients overflow is skipped and the scale adjusts; `ppo/skipped_steps` should be near 0 after the first iterations. If it stays high, or the losses turn NaN, add `--no-amp`.
- **The machine is unresponsive during training.** Use fewer `--workers`.
- **Exact replays.** By default the workers share one count of decisions per iteration, so how many games each plays depends on timing (25 % faster collection). To make two runs with the same `--seed` match decision for decision, add `--reproducible` and set `PYTHONHASHSEED=0` (Python randomizes string hashing per process).
