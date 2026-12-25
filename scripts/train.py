"""Train the network with PPO in self-play (docs/ppo.html).

    uv run python scripts/train.py --run runs/first --workers 8
    uv run python scripts/train.py --run runs/first --resume          # continue a run
    uv run python scripts/train.py --run runs/warm --init runs/clone/latest.pt   # warm start (scripts/clone.py)
    uv run python scripts/train.py --run runs/smoke --workers 2 --iterations 3 --decisions 4096 --eval-games 40
    uv run python scripts/train.py --run runs/bank --init runs/best.pt --anchor 0 --bank   # with a bank of hard positions
    uv run python scripts/train.py --run runs/bank-3 --resume --bank-preferences --learning-rate 1e-4 --iterations 6450

Collection runs in --workers CPU processes (one per physical core is a good start); the update runs on
the GPU if there is one (--device auto). Then play the result:

    uv run python scripts/play.py --agent policy:checkpoint=runs/first/latest.pt
"""

from __future__ import annotations

import argparse

from ptcg_rl.rl.bank import BankConfig
from ptcg_rl.rl.network import NetConfig
from ptcg_rl.rl.ppo import PPOConfig
from ptcg_rl.rl.train import TrainConfig, train
from ptcg_rl.rl.workers import OpponentMix


def main() -> None:
    defaults, ppo, net, mix, bank = TrainConfig(), PPOConfig(), NetConfig(), OpponentMix(), BankConfig()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default=defaults.run_dir, help="directory of the run (metrics, checkpoints)")
    parser.add_argument("--resume", action="store_true", help="load <run>/latest.pt and restore available PPO state (step 1 if iteration is missing)")
    parser.add_argument("--init", help="start at iteration 1 from network weights with fresh Adam, or locate the KL anchor on resume")
    parser.add_argument("--anchor", type=float, default=defaults.anchor_weight, help="weight of KL(cloned || current) at the start (with --init)")
    parser.add_argument("--anchor-iterations", type=int, default=defaults.anchor_iterations, help="iterations for the anchor to fade to 0")
    parser.add_argument("--iterations", type=int, default=defaults.iterations, help="total target iteration, including completed iterations")
    parser.add_argument("--workers", type=int, default=defaults.workers, help="collection processes (0: in this process)")
    parser.add_argument("--games-in-flight", type=int, default=defaults.games_in_flight, help="games per worker at once")
    parser.add_argument("--decisions", type=int, default=defaults.decisions_per_iteration, help="decisions per iteration")
    parser.add_argument("--device", default=defaults.device, help="auto, cuda, cpu or mps")
    parser.add_argument("--gpu-inference", action="store_true", help="the workers' forward passes on --device, batched across workers")
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--reproducible", action="store_true", help="fixed share of decisions per worker: same seed, same games (slower)")
    parser.add_argument("--no-amp", action="store_true", help="full precision (fp32) for the update on the GPU")
    parser.add_argument("--width", type=int, default=net.width)
    parser.add_argument("--layers", type=int, default=net.layers)
    parser.add_argument("--learning-rate", type=float, default=ppo.learning_rate)
    parser.add_argument("--epochs", type=int, default=ppo.epochs)
    parser.add_argument("--minibatch", type=int, default=ppo.minibatch)
    parser.add_argument("--entropy", type=float, default=ppo.entropy_weight, help="weight of the entropy bonus")
    parser.add_argument("--self-play", type=float, default=mix.self_play, help="share of self-play games")
    parser.add_argument("--snapshot-share", type=float, default=mix.snapshots, help="share of games against past snapshots")
    parser.add_argument(
        "--opponent", action="append", metavar="SPEC=SHARE",
        help='an agent opponent and its share of games, repeatable (default: "greedy:plan_depth=0=0.05"); "none" for none',
    )
    parser.add_argument("--checkpoint-every", type=int, default=defaults.checkpoint_every)
    parser.add_argument("--eval-every", type=int, default=defaults.eval_every)
    parser.add_argument("--eval-games", type=int, default=defaults.eval_games)
    parser.add_argument("--eval-opponent", action="append", help=f"repeatable (default: {', '.join(defaults.eval_opponents)})")
    parser.add_argument("--puzzles", action="append", help="puzzle sets of data/puzzles scored at each evaluation (default: absolutions; none: none)")
    group = parser.add_argument_group("hard positions (both modes share mining and rollout settings)")
    modes = group.add_mutually_exclusive_group()
    modes.add_argument("--bank", action="store_true", help="replay bank positions and train on extra PPO rows")
    modes.add_argument("--bank-preferences", action="store_true", help="one supervised step on fresh pairs after PPO")
    group.add_argument("--bank-mine", type=int, default=bank.mine, help="decisions scored by lookahead regret, per worker and iteration")
    group.add_argument("--bank-verify", type=int, default=bank.verify, help="candidates played out to the end, per worker and iteration")
    group.add_argument("--bank-options", type=int, default=bank.options, help="the policy's top options played out (plus the value head's favourite)")
    group.add_argument("--bank-rollouts", type=int, default=bank.rollouts, help="at most, per option")
    group.add_argument("--bank-threshold", type=float, default=bank.threshold, help="held-out gain required for acceptance")
    group = parser.add_argument_group("supervised preferences (--bank-preferences only)")
    group.add_argument("--preference-pairs", type=int, default=bank.preference_pairs, help="maximum pairs and fixed loss divisor")
    group.add_argument("--preference-lr", type=float, default=bank.preference_lr, help="learning rate for the separate SGD step")
    group.add_argument("--preference-kl", type=float, default=bank.preference_kl, help="undo the supervised step above this KL")
    group.add_argument("--preference-probe", type=int, default=bank.preference_probe, help="ordinary decisions for the KL check")
    group = parser.add_argument_group("persistent replay (--bank only)")
    group.add_argument("--bank-capacity", type=int, default=bank.capacity)
    group.add_argument("--bank-restart", type=float, default=bank.restart, help="share of new games that start from a bank position")
    group.add_argument("--bank-rows", type=int, default=bank.rows, help="bank positions drawn per update")
    group.add_argument("--bank-weight", type=float, default=bank.weight, help="pull of a bank row's policy loss, in self-play rows")
    group.add_argument("--bank-restart-full", type=int, default=bank.restart_full, help="bank size from which --bank-restart applies; smaller banks restart fewer games")
    group.add_argument("--bank-solved-streak", type=int, default=bank.solved_streak, help="iterations in a row a position must be solved to retire")
    group.add_argument("--bank-max-age", type=int, default=bank.max_age, help="iterations before a position's Q is too old")
    args = parser.parse_args()

    agents = mix.agents
    if args.opponent:
        agents = {} if args.opponent == ["none"] else {spec: float(share) for spec, share in (item.rsplit("=", 1) for item in args.opponent)}
    config = TrainConfig(
        run_dir=args.run,
        iterations=args.iterations,
        workers=args.workers,
        games_in_flight=args.games_in_flight,
        decisions_per_iteration=args.decisions,
        net=NetConfig(width=args.width, layers=args.layers),
        ppo=PPOConfig(learning_rate=args.learning_rate, epochs=args.epochs, minibatch=args.minibatch, entropy_weight=args.entropy, amp=not args.no_amp),
        mix=OpponentMix(self_play=args.self_play, snapshots=args.snapshot_share, agents=agents),
        checkpoint_every=args.checkpoint_every,
        eval_every=args.eval_every,
        eval_games=args.eval_games,
        eval_opponents=tuple(args.eval_opponent or defaults.eval_opponents),
        device=args.device,
        gpu_inference=args.gpu_inference,
        seed=args.seed,
        reproducible=args.reproducible,
        init=args.init,
        anchor_weight=args.anchor,
        anchor_iterations=args.anchor_iterations,
        puzzles=() if args.puzzles == ["none"] else tuple(args.puzzles or ["absolutions"]),
        bank=BankConfig(
            enabled=args.bank,
            preferences=args.bank_preferences,
            preference_pairs=args.preference_pairs,
            preference_lr=args.preference_lr,
            preference_kl=args.preference_kl,
            preference_probe=args.preference_probe,
            capacity=args.bank_capacity,
            mine=args.bank_mine,
            verify=args.bank_verify,
            options=args.bank_options,
            rollouts=args.bank_rollouts,
            threshold=args.bank_threshold,
            restart=args.bank_restart,
            rows=args.bank_rows,
            weight=args.bank_weight,
            max_age=args.bank_max_age,
            solved_streak=args.bank_solved_streak,
            restart_full=args.bank_restart_full,
        ),
    )
    train(config, resume=args.resume)


if __name__ == "__main__":
    main()
