"""The bank of hard positions (ptcg_rl/rl/bank.py): mining, verification, retirement, sampling, persistence,
restarts in the workers, and the training loop with the bank on or off."""

import json
import random
from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ptcg_rl.engine import check_invariants  # noqa: E402
from ptcg_rl.rl.bank import Bank, BankConfig, Entry, Verified, mine, puzzle_seeds, restart_game, verdict, verify  # noqa: E402
from ptcg_rl.rl.branch import Position, branchable_plies, episode_history, game_at  # noqa: E402
from ptcg_rl.rl.network import NetConfig, PolicyValueNet  # noqa: E402
from ptcg_rl.rl.ppo import PPOConfig  # noqa: E402
from ptcg_rl.rl.train import TrainConfig, train  # noqa: E402
from ptcg_rl.rl.workers import CollectConfig, Collectors, CollectTask, OpponentMix  # noqa: E402

from test_branch_train import random_games  # noqa: E402

SMALL = NetConfig(width=32, layers=1, heads=2)
# Quick to verify, and accepting nearly anything: for the plumbing tests.
EASY = BankConfig(enabled=True, mine=8, verify=1, options=1, rollouts=32, threshold=-2.0, min_regret=0.0, restart=0.5, restart_full=1, rows=8)


def positions(count: int, first_seed: int = 40) -> list[Position]:
    found = []
    for episode in random_games(2, first_seed=first_seed):
        history = episode_history(episode)
        found += [Position(episode.seed, history[:ply]) for ply in branchable_plies(episode.seed, history)[10::15]]
    return found[:count]


def verified_at(position: Position, q, *, accepted: bool = True) -> Verified:
    options = list(range(len(q)))
    return Verified(
        position=position, player=game_at(position).pending.player, options=options,
        labels=[game_at(position).pending.options[o].label for o in options], q=np.array(q, dtype=float),
        se=np.full(len(q), 0.1), rollouts=64, gain=0.5, gain_se=0.1, held_out=0.5, held_out_se=0.1,
        probabilities=np.full(len(q), 1.0 / len(q)), value=0.0, lookahead_regret=0.2, accepted=accepted,
        policy_right=False, value_right=True,
    )


def two_option_positions(count: int) -> list[Position]:
    return [p for p in positions(40) if len(game_at(p).pending.options) >= 2][:count]


# ------------------------------------------------------------------------------------------ mining


def test_puzzle_seeds_are_never_mined():
    seeds = sorted(puzzle_seeds())
    assert 20072 in seeds and len(seeds) >= 15
    net = PolicyValueNet(SMALL).eval()
    config = BankConfig(mine=50, verify=50, min_regret=0.0)
    puzzle_games = [(e.seed, episode_history(e)) for e in random_games(2, first_seed=seeds[0])]
    puzzle_games = [(seed, history) for seed, history in puzzle_games if seed in puzzle_seeds()]
    other = [(e.seed, episode_history(e)) for e in random_games(1, first_seed=10**12)]
    mined = mine(net, puzzle_games + other, config, seed=1)
    assert mined and all(item.position.seed not in puzzle_seeds() for item in mined)
    assert mine(net, puzzle_games, config, seed=1) == []
    # The bank refuses them too.
    bank = Bank(config)
    assert bank.add([verified_at(Position(puzzle_games[0][0], puzzle_games[0][1][:30]), [0.5, -0.5])], 1) == 0


# ------------------------------------------------------------------------------------ verification


def test_verdict_accepts_rejects_and_stops_early():
    config = BankConfig()
    pi = np.array([0.9, 0.1])
    rng = np.random.default_rng(0)
    # Option 1 always wins, the favourite always loses: clear, but only accepted from 32 rollouts on.
    clear = np.stack([-np.ones(64), np.ones(64)])
    assert verdict(clear[:, :16], pi, config) is None
    assert verdict(clear[:, :32], pi, config) == "accept"
    # The same option twice: no gain, rejected at the first check.
    same = rng.choice([-1.0, 1.0], size=64)
    assert verdict(np.stack([same, same])[:, :16], pi, config) == "reject"
    # A small real gain (~0.15): never clearly above nor below, so rejected only at the end.
    base = rng.choice([-1.0, 1.0], size=64)
    better = np.where(rng.random(64) < 0.08, 1.0, base)
    borderline = np.stack([base, better])
    assert verdict(borderline[:, :48], pi, config) is None
    assert verdict(borderline, pi, config) == "reject"


def test_verify_plays_to_the_end_in_rounds_and_records_who_was_right():
    net = PolicyValueNet(SMALL).eval()
    games = [(e.seed, episode_history(e)) for e in random_games(2)]
    config = BankConfig(mine=12, verify=3, options=2, rollouts=32, min_regret=0.0)
    candidates = mine(net, games, config, seed=2)
    assert len(candidates) == 3
    results = verify(net, candidates, config, seed=2)
    for item in results:
        assert item.rollouts in (16, 32) and len(item.q) == len(item.options) == len(item.labels)
        assert np.all(np.abs(item.q) <= 1) and item.options[0] == int(np.argmax(candidates[results.index(item)].probabilities))
        assert (item.encoded is not None) == item.accepted
    # Deterministic for a seed.
    again = verify(net, candidates, config, seed=2)
    assert [r.q.tolist() for r in again] == [r.q.tolist() for r in results]


# -------------------------------------------------------------------------------------------- bank


def filled_bank(config: BankConfig, count: int = 4) -> Bank:
    bank = Bank(config)
    for number, position in enumerate(two_option_positions(count)):
        assert bank.add([verified_at(position, [0.6, -0.4] if number % 2 else [-0.2, 0.3])], iteration=1) == 1
    assert len(bank) == count
    return bank


def test_retirement_when_solved_or_aged_and_eviction_by_priority():
    net = PolicyValueNet(SMALL).eval()
    # Solved: every entry has mass >= 0 on its accepted options, so after 3 refreshes all retire.
    bank = filled_bank(BankConfig(solved_mass=0.0, solved_streak=3))
    assert bank.refresh(net, 2)["retired_solved"] == 0 and bank.refresh(net, 3)["retired_solved"] == 0
    assert bank.refresh(net, 4)["retired_solved"] == 4 and len(bank) == 0
    # Aged: Q measured at iteration 1, too old at iteration 1 + max_age + 1.
    bank = filled_bank(BankConfig(solved_mass=2.0, max_age=10))
    assert bank.refresh(net, 11)["retired_aged"] == 0
    assert bank.refresh(net, 12)["retired_aged"] == 4
    # Capacity: the lowest priorities go.
    bank = filled_bank(BankConfig(solved_mass=2.0, capacity=4))
    bank.refresh(net, 2)
    lowest = min(bank.entries.values(), key=lambda entry: entry.priority(2, bank.config))
    bank.config = replace(bank.config, capacity=3)
    assert bank.refresh(net, 2)["evicted"] == 1 and lowest.key not in bank.entries
    # Regret and mass follow the network: the regret is Q_best minus the policy's expected Q.
    for entry in bank.entries.values():
        p = np.exp(entry.log_probs)
        assert entry.regret == pytest.approx(max(entry.q) - (p / p.sum()) @ np.array(entry.q), abs=1e-5)


def test_sampling_follows_priority():
    bank = filled_bank(BankConfig(staleness=0.0))
    entries = list(bank.entries.values())
    for entry, regret in zip(entries, [0.8, 0.1, 0.1, 0.0]):
        entry.regret = regret
    rng = np.random.default_rng(0)
    counts = {entry.key: 0 for entry in entries}
    for entry in bank.sample(2000, 5, rng, replace=True):
        counts[entry.key] += 1
    assert counts[entries[0].key] > 6 * counts[entries[1].key] > 0 and counts[entries[3].key] < 10
    assert len({e.key for e in bank.sample(3, 5, rng)}) == 3  # without replacement
    # The staleness bonus lifts an entry not drawn for a while.
    stale = replace(bank.config, staleness=0.5)
    assert entries[3].priority(200, stale) > entries[1].priority(1, stale)


def test_rows_use_the_current_policy_and_sum_to_zero_under_it():
    net = PolicyValueNet(SMALL).eval()
    bank = filled_bank(BankConfig(solved_mass=2.0))
    bank.refresh(net, 2)
    entries = list(bank.entries.values())
    rows = bank.rows(entries, 2)
    assert len(rows) == sum(len(entry.options) for entry in entries)
    assert rows.batch.option_mask.shape[0] == len(rows) and np.all(rows.targets == 0)
    start = 0
    for entry in entries:
        group = slice(start, start + len(entry.options))
        p = np.exp(rows.log_probs[group].astype(np.float64))
        assert abs((p / p.sum()) @ rows.advantages[group]) < 1e-5
        assert entry.last_used == 2
        start += len(entry.options)


def test_the_bank_survives_a_save_and_a_load(tmp_path):
    net = PolicyValueNet(SMALL).eval()
    bank = filled_bank(BankConfig(solved_mass=2.0))
    bank.refresh(net, 3)
    path = tmp_path / "bank.jsonl"
    bank.save(path)
    loaded = Bank.load(path, bank.config)
    assert set(loaded.entries) == set(bank.entries)
    for key, entry in bank.entries.items():
        other = loaded.entries[key]
        assert other.to_json() == entry.to_json()
        assert np.array_equal(other.encoded.option_ints, entry.encoded.option_ints)
    assert len(Bank.load(tmp_path / "missing.jsonl", bank.config)) == 0


# ---------------------------------------------------------------------------------------- restarts


def test_a_restart_game_plays_to_the_end_and_differs_from_the_original():
    position = two_option_positions(1)[0]
    rng = random.Random(0)
    decks = set()
    for _ in range(3):
        game = restart_game(position, rng)
        decks.add(tuple(card.uid for card in game.players[1 - game.pending.player].deck))
        play = random.Random(1)
        while not game.done:
            game.step(play.randrange(len(game.pending.options)))
            check_invariants(game)
    assert len(decks) == 3  # a fresh deal each time


def collect(bank: BankConfig | None, restarts: list[Position], tasks: int = 2):
    config = CollectConfig(net=SMALL, mix=OpponentMix(self_play=0.7, snapshots=0.0, agents={"random": 0.3}), games_in_flight=3, seed=4, bank=bank)
    torch.manual_seed(0)
    state = PolicyValueNet(SMALL).state_dict()
    out = []
    with Collectors(0, config) as collectors:
        for iteration in range(1, tasks + 1):
            [(rollout, summaries, _)] = collectors.run(CollectTask(iteration, state, 400, [], {}, restarts=restarts, restart_share=bank.restart if bank else 0.0))
            out.append((rollout, summaries, collectors.reports[0], collectors.local))
    return out


def test_workers_restart_from_the_bank_and_never_mine_those_games():
    restarts = two_option_positions(2)
    out = collect(replace(EASY, restart=1.0), restarts, tasks=3)
    for rollout, summaries, report, worker in out:
        assert report.restarts == report.games_started > 0  # every new game restarts
        assert len(rollout) == len(rollout.actions) == len(rollout.log_probs) == rollout.batch.option_mask.shape[0]
        assert np.all(np.isfinite(rollout.advantages)) and np.all(rollout.log_probs <= 0)
        assert all(item.position.seed not in {p.seed for p in restarts} for item in report.verified)
    # Restarted games are self-play of the current network.
    assert {summary.opponent for _, summaries, _, _ in out[1:] for summary in summaries} <= {"self", "random"}


def test_without_a_bank_collection_is_unchanged():
    """Bank off: no reports, no restarts, and the same games as with a bank that has no positions yet."""
    off = collect(None, [])
    on = collect(EASY, [])
    for (rollout_off, _, report_off, _), (rollout_on, _, report_on, _) in zip(off, on):
        assert report_off is None and report_on is not None and report_on.restarts == 0
        assert np.array_equal(rollout_off.actions, rollout_on.actions)
        assert np.array_equal(rollout_off.log_probs, rollout_on.log_probs)
    assert TrainConfig().bank.enabled is False and TrainConfig().puzzles == ()


def test_worker_processes_send_their_reports_with_the_next_task():
    config = CollectConfig(net=SMALL, mix=OpponentMix(self_play=1.0, snapshots=0.0, agents={}), games_in_flight=3, bank=EASY)
    state = PolicyValueNet(SMALL).state_dict()
    with Collectors(2, config) as collectors:
        collectors.run(CollectTask(1, state, 600, [], {}))
        assert collectors.reports == [None, None]  # the workers verify after answering
        collectors.run(CollectTask(2, state, 200, [], {}, restarts=two_option_positions(1)))
        assert all(report is not None for report in collectors.reports)
        assert sum(len(report.verified) for report in collectors.reports) >= 1


# ---------------------------------------------------------------------------------------- training


def test_a_tiny_training_run_with_the_bank_and_puzzles(tmp_path):
    config = TrainConfig(
        run_dir=str(tmp_path / "run"),
        iterations=3,
        workers=0,
        games_in_flight=3,
        decisions_per_iteration=400,
        net=SMALL,
        ppo=PPOConfig(minibatch=128, epochs=1),
        mix=OpponentMix(self_play=1.0, snapshots=0.0, agents={}),
        eval_every=3,
        eval_games=2,
        eval_opponents=("random",),
        bank=EASY,
        restart_positions=8,
        puzzles=("absolutions",),
    )
    train(config)
    run = tmp_path / "run"
    records = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert len(records) == 3 and records[-1]["bank_size"] >= 1
    assert sum(record["bank_verified"] for record in records) >= 2
    assert any(record.get("bank_rows", 0) > 0 and "branch_policy_loss" in record for record in records)
    assert any(record["bank_restart_share"] > 0 for record in records)
    evaluations = [json.loads(line) for line in (run / "evaluations.jsonl").read_text().splitlines()]
    puzzles = [e for e in evaluations if e["opponent"] == "puzzles:absolutions"]
    assert len(puzzles) == 1 and puzzles[0]["total"] == 15 and 0 <= puzzles[0]["accepted_mass"] <= 1
    # Resume: the bank comes back.
    saved = len((run / "bank.jsonl").read_text().splitlines())
    assert saved == records[-1]["bank_size"]
    config.iterations = 4
    train(config, resume=True)
    records = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert records[-1]["iteration"] == 4 and records[-1]["bank_size"] >= min(saved, 1)


def test_entry_json_round_trip():
    position = two_option_positions(1)[0]
    entry = Entry.from_verified(verified_at(position, [0.1, 0.4]), 7)
    assert Entry.from_json(json.loads(json.dumps(entry.to_json()))).to_json() == entry.to_json()
    assert entry.accepted == [1]  # 0.1 is 0.3 below the best: not within puzzles.TOLERANCE


def test_row_weight_scales_with_the_rows_there():
    from ptcg_rl.rl.bank import Bank, BankConfig

    bank = Bank(BankConfig(enabled=True, rows=128, options=3, weight=0.5))
    assert bank.row_weight(512) == 0.5
    assert bank.row_weight(1024) == 0.5
    assert abs(bank.row_weight(8) - 0.5 * 8 / 512) < 1e-12


def test_restart_share_grows_with_the_bank():
    from ptcg_rl.rl.bank import Bank

    bank = Bank(BankConfig(enabled=True, restart=0.1, restart_full=200))
    assert bank.restart_share() == 0.0
    bank.entries = [object()] * 50  # only the size matters here
    assert abs(bank.restart_share() - 0.025) < 1e-12
    bank.entries = [object()] * 400
    assert bank.restart_share() == 0.1
