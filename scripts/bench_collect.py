"""Collection throughput with worker processes: the network on each worker's CPU, or served on a GPU.

    uv run python scripts/bench_collect.py --workers 8                                  # CPU copies
    uv run python scripts/bench_collect.py --workers 8 --inference cuda --games 128     # served on the GPU
    uv run python scripts/bench_collect.py --workers 8 --inference cuda --width 256 --layers 4

Runs the same collection as scripts/train.py (rl/workers.py), without the update. Decisions are counted
when their game ends, so an iteration can be filled by games played during the one before: the
throughput is a total over several long iterations, after a warm-up iteration of the same length.
With a served device, it also says how busy the main process was serving: near 100 %, the server is
the bottleneck; low, the workers are.
"""

from __future__ import annotations

import argparse
import time

from ptcg_rl.rl.network import NetConfig, PolicyValueNet, parameter_count
from ptcg_rl.rl.workers import CollectConfig, Collectors, CollectTask, OpponentMix


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--games", type=int, default=64, help="games in flight per worker")
    parser.add_argument("--inference", default="none", help="none (each worker's CPU), cuda, mps or cpu (this process)")
    parser.add_argument("--greedy", type=float, default=0.0, help="share of games against greedy:plan_depth=0")
    parser.add_argument("--width", type=int, default=NetConfig.width)
    parser.add_argument("--layers", type=int, default=NetConfig.layers)
    parser.add_argument("--decisions", type=int, default=131072, help="decisions per iteration")
    parser.add_argument("--iterations", type=int, default=3, help="measured iterations, after one of warm-up")
    args = parser.parse_args()

    net_config = NetConfig(width=args.width, layers=args.layers)
    agents = {"greedy:plan_depth=0": args.greedy} if args.greedy else {}
    mix = OpponentMix(self_play=1.0 - args.greedy, snapshots=0.0, agents=agents)
    config = CollectConfig(net=net_config, mix=mix, games_in_flight=args.games)
    net = PolicyValueNet(net_config)
    state = net.state_dict()
    device = None if args.inference == "none" else args.inference
    print(f"{parameter_count(net) / 1e6:.2f}M parameters, {args.workers} workers × {args.games} games, inference on {args.inference}")
    with Collectors(args.workers, config, device) as collectors:
        collectors.run(CollectTask(1, state, args.decisions, [], {}))
        busy = collectors.server.served["seconds"] if collectors.device is not None else 0.0
        began, total = time.perf_counter(), 0
        for iteration in range(2, 2 + args.iterations):
            results = collectors.run(CollectTask(iteration, state, args.decisions, [], {}))
            total += sum(len(rollout) for rollout, _, _ in results if rollout is not None)
        elapsed = time.perf_counter() - began
        line = f"{total / elapsed:,.0f} decisions/s ({total:,} decisions in {elapsed:.0f} s)"
        if collectors.device is not None:
            served = collectors.server.served
            line += f"; server busy {(served['seconds'] - busy) / elapsed:.0%}, {served['rows'] / max(1, served['forwards']):.0f} rows per forward"
        print(line)


if __name__ == "__main__":
    main()
