"""Train the network with PPO in self-play (docs/ppo.html).

    uv run python scripts/train.py --run runs/first --workers 8
    uv run python scripts/train.py --run runs/first --resume          # continue a run
    uv run python scripts/train.py --run runs/warm --init runs/clone/latest.pt   # warm start (scripts/clone.py)
    uv run python scripts/train.py --run runs/smoke --workers 2 --iterations 3 --decisions 4096 --eval-games 40

CPU workers play games (one per physical core is a good start). With CUDA, --device auto runs both
worker inference and the PPO update on the GPU. Then play the result:

    uv run python scripts/play.py --agent policy:checkpoint=runs/first/latest.pt
"""

from __future__ import annotations

import argparse

from ptcg_rl.rl.matchups import DEFAULT_EVAL_OPPONENTS, matchups_argument
from ptcg_rl.rl.network import NetConfig
from ptcg_rl.rl.ppo import PPOConfig
from ptcg_rl.rl.train import TrainConfig, train
from ptcg_rl.rl.workers import OpponentMix


def main() -> None:
    defaults, ppo, net, mix = TrainConfig(), PPOConfig(), NetConfig(), OpponentMix()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default=defaults.run_dir, help="directory of the run (metrics, checkpoints)")
    parser.add_argument("--resume", action="store_true", help="load <run>/latest.pt and restore available PPO state (step 1 if iteration is missing)")
    parser.add_argument("--init", help="start at iteration 1 from network weights with fresh Adam, or locate the KL anchor on resume")
    parser.add_argument("--config", type=matchups_argument, metavar="FILE", help="JSON matchup list (defaults to --resume or --init checkpoint)")
    parser.add_argument("--anchor", type=float, default=defaults.anchor_weight, help="weight of KL(cloned || current) at the start (with --init)")
    parser.add_argument("--anchor-iterations", type=int, default=defaults.anchor_iterations, help="iterations for the anchor to fade to 0")
    parser.add_argument("--iterations", type=int, default=defaults.iterations, help="total target iteration, including completed iterations")
    parser.add_argument("--workers", type=int, default=defaults.workers, help="collection processes (0: in this process)")
    parser.add_argument("--games-in-flight", type=int, default=defaults.games_in_flight, help="games per worker at once")
    parser.add_argument("--decisions", type=int, default=defaults.decisions_per_iteration, help="decisions per iteration")
    parser.add_argument("--device", default=defaults.device, help="auto, cuda, cpu or mps")
    parser.add_argument("--gpu-inference", action=argparse.BooleanOptionalAction, default=defaults.gpu_inference,
                        help="batch worker inference on --device (automatic on CUDA with workers > 0)")
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--reproducible", action="store_true", help="fixed share of decisions per worker: same seed, same games (slower)")
    parser.add_argument("--no-amp", action="store_true", help="full precision (fp32) for the update on the GPU")
    parser.add_argument("--width", type=int, default=net.width)
    parser.add_argument("--layers", type=int, default=net.layers)
    parser.add_argument("--learning-rate", type=float, default=ppo.learning_rate)
    parser.add_argument("--epochs", type=int, default=ppo.epochs)
    parser.add_argument("--minibatch", type=int, default=ppo.minibatch)
    parser.add_argument("--entropy", type=float, default=ppo.entropy_weight, help="weight of the entropy bonus")
    parser.add_argument("--self-play", type=float, help=f"share of self-play games (default {mix.self_play})")
    parser.add_argument("--snapshot-share", type=float, help=f"share of games against past snapshots (default {mix.snapshots})")
    parser.add_argument(
        "--opponent", action="append", metavar="SPEC=SHARE",
        help='an agent opponent and its share of games, repeatable (default: "greedy:plan_depth=0=0.05"); "none" for none',
    )
    parser.add_argument("--checkpoint-every", type=int, default=defaults.checkpoint_every)
    parser.add_argument("--eval-every", type=int, default=defaults.eval_every)
    parser.add_argument("--eval-games", type=int, default=defaults.eval_games)
    parser.add_argument("--eval-opponent", action="append", help=f"repeatable (default: {', '.join(DEFAULT_EVAL_OPPONENTS)})")
    args = parser.parse_args()

    if args.self_play is not None:
        mix.self_play = args.self_play
    if args.snapshot_share is not None:
        mix.snapshots = args.snapshot_share
    if args.opponent:
        mix.agents = {} if args.opponent == ["none"] else {spec: float(share) for spec, share in (item.rsplit("=", 1) for item in args.opponent)}
    config = TrainConfig(
        run_dir=args.run,
        matchups=args.config,
        iterations=args.iterations,
        workers=args.workers,
        games_in_flight=args.games_in_flight,
        decisions_per_iteration=args.decisions,
        net=NetConfig(width=args.width, layers=args.layers),
        ppo=PPOConfig(learning_rate=args.learning_rate, epochs=args.epochs, minibatch=args.minibatch, entropy_weight=args.entropy, amp=not args.no_amp),
        mix=mix if args.self_play is not None or args.snapshot_share is not None or args.opponent else None,
        checkpoint_every=args.checkpoint_every,
        eval_every=args.eval_every,
        eval_games=args.eval_games,
        eval_opponents=tuple(args.eval_opponent) if args.eval_opponent else None,
        device=args.device,
        gpu_inference=args.gpu_inference,
        seed=args.seed,
        reproducible=args.reproducible,
        init=args.init,
        anchor_weight=args.anchor,
        anchor_iterations=args.anchor_iterations,
    )
    train(config, resume=args.resume)


if __name__ == "__main__":
    main()
