"""Self-play collection throughput: games, observe, encode and an untrained network, in one process.

    uv run python scripts/bench_rl.py --games 200 --batch 128 --device mps

Reports games and learner decisions per second, and how the time splits between the engine side
(engine, observe, encode, collate) and the network. Training will add the PPO update on top.
"""

from __future__ import annotations

import argparse
import time

import torch

from ptcg_rl.rl.env import GameBatch, Learner
from ptcg_rl.rl.network import NetConfig, PolicyValueNet, parameter_count
from ptcg_rl.rl.policy import act_on_requests


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--batch", type=int, default=128, help="games played at once")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=0, help="torch CPU threads (0: torch's default)")
    parser.add_argument("--width", type=int, default=NetConfig.width)
    parser.add_argument("--layers", type=int, default=NetConfig.layers)
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    torch.manual_seed(0)
    net = PolicyValueNet(NetConfig(width=args.width, layers=args.layers)).to(args.device).eval()
    batch = GameBatch(args.batch, lambda number: (Learner(), Learner()), games=args.games)
    decisions, network_time, started = 0, 0.0, time.perf_counter()
    while requests := batch.requests():
        before = time.perf_counter()
        actions, extras = act_on_requests(net, requests, device=args.device)
        network_time += time.perf_counter() - before
        decisions += len(requests)
        batch.answer(actions, extras)
    elapsed = time.perf_counter() - started
    print(
        f"{args.games} games, {parameter_count(net) / 1e6:.2f}M parameters on {args.device}, {args.batch} at once: "
        f"{elapsed:.1f}s, {args.games / elapsed:.1f} games/s, {decisions / elapsed:.0f} decisions/s "
        f"(network {network_time / elapsed:.0%} of the time)"
    )


if __name__ == "__main__":
    main()
