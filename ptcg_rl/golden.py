"""Golden replays: recorded games that must replay identically (MORE_DECKS_IMPLEMENTATION_PLAN.md, Phase 0).

The refactor that makes room for more decks moves card rules out of the engine's core and the
heuristic's card knowledge into card models and deck profiles. It must not change a single decision.
These recordings prove it:

- **Games.** Each suite is a series of seeded games between two agents. For every game we keep its
  outcome, a digest of every decision of the game (who decides, the question, its options and the
  answer), and for the suites of heuristic agents the answers themselves. The engine is deterministic
  given the seed, and agents answer by option index, so a change in the rules, in the order of the
  options or in a heuristic value shows up at the first decision it changes.
- **Encoder inputs.** A digest of the arrays the network reads, for every decision of some of the
  random games. The published models must keep seeing exactly the same inputs.

Recordings live in tests/golden/ (see its README). Check them with `uv run python scripts/golden.py
check`; `uv run pytest` replays a quick subset.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import platform
import sys
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Iterable

from .agents import make_agent
from .arena import LABELS, play_game, seats_for
from .engine import Decision, Game, observe

GOLDEN_DIR = Path(__file__).resolve().parents[1] / "tests" / "golden"
REPLAYS_FILE = GOLDEN_DIR / "replays.json"
FORMAT = 1


@dataclass(frozen=True)
class Suite:
    name: str
    agents: tuple[str, str]  # agent specs of A and B, as make_agent reads them
    games: int  # seeds 0 .. games - 1
    swap_seats: bool  # A and B exchange seats every other game (arena.seats_for)
    keep_choices: bool  # store the answers, to point at the first one that changes
    quick: int  # games pytest replays (all of them with PTCG_GOLDEN=full)


SUITES = (
    # The engine, through every kind of decision random play reaches.
    Suite("random-mirror", ("random", "random"), 1000, swap_seats=False, keep_choices=False, quick=1000),
    # The heuristic as it plays today, with its turn planner.
    Suite("greedy-mirror", ("greedy", "greedy"), 200, swap_seats=False, keep_choices=True, quick=1),
    # The fast variant used as a training opponent, against the full one.
    Suite("greedy-fast-vs-greedy", ("greedy:plan_depth=0", "greedy"), 50, swap_seats=True, keep_choices=True, quick=1),
    # The frozen references: they keep their own copy of the heuristic but use the engine.
    Suite("frozen-v1-vs-v2", ("greedy_v1", "greedy_v2"), 20, swap_seats=True, keep_choices=True, quick=1),
)
SUITES_BY_NAME = {suite.name: suite for suite in SUITES}
# Seeds of random-mirror whose observations are encoded for the encoder digest.
ENCODER_SEEDS = range(200)


# ---------------------------------------------------------------------------- one game


def decision_line(decision: Decision, choice: int) -> str:
    """One decision as text: who decides, the question, every option, and the answer."""
    options = ";".join(f"{option.kind},{option.label},{option.card},{option.target}" for option in decision.options)
    return f"P{decision.player}|{decision.kind}|{decision.source}|{decision.subject}|{decision.prompt}|{options}|{choice}"


def _agents(suite: Suite, number: int) -> tuple[tuple[str, str], list]:
    seats = seats_for(number, suite.swap_seats)
    by_label = dict(zip(LABELS, suite.agents))
    return seats, [make_agent(by_label[label]) for label in seats]


def play(suite: Suite, number: int, lines: list[str] | None = None) -> dict:
    """Play game `number` of the suite (seed = number) and describe it as the recording does.
    With `lines`, also append the text of every decision to it."""
    seats, agents = _agents(suite, number)
    digest = hashlib.sha256()
    choices: list[int] = []

    def on_decision(game: Game, decision: Decision, observation: dict, choice: int) -> None:
        line = decision_line(decision, choice)
        digest.update(line.encode())
        digest.update(b"\n")
        choices.append(choice)
        if lines is not None:
            lines.append(line)

    game = play_game(agents, number, on_decision=on_decision)
    record = {
        "seed": number,
        "seats": "".join(seats),
        "winner": None if game.winner is None else seats[game.winner],
        "end_reason": game.end_reason,
        "turns": game.turn,
        "decisions": len(choices),
        "trace": digest.hexdigest()[:16],
    }
    if suite.keep_choices:
        record["choices"] = ",".join(map(str, choices))
    return record


def encoder_digest(seed: int) -> str:
    """Digest of the encoded arrays of every decision of random-mirror's game `seed`."""
    from .rl.encode import encode  # numpy only, but keep the engine-only checks free of it

    suite = SUITES_BY_NAME["random-mirror"]
    _, agents = _agents(suite, seed)
    digest = hashlib.sha256()

    def on_decision(game: Game, decision: Decision, observation: dict, choice: int) -> None:
        encoded = encode(observation)
        for field in fields(encoded):
            array = getattr(encoded, field.name)
            digest.update(f"{field.name}{array.shape}{array.dtype}".encode())
            digest.update(array.tobytes())

    play_game(agents, seed, on_decision=on_decision)
    return digest.hexdigest()[:16]


# ---------------------------------------------------------------------------- record and compare


def _play_task(task: tuple[str, int]) -> dict:
    suite_name, number = task
    return play(SUITES_BY_NAME[suite_name], number)


def _map(function, tasks: list, workers: int) -> list:
    if workers <= 1 or len(tasks) < 2:
        return [function(task) for task in tasks]
    with multiprocessing.Pool(workers) as pool:
        return pool.map(function, tasks, chunksize=1)


def record(workers: int = 1) -> dict:
    """Play every suite and the encoder games; the content of tests/golden/replays.json."""
    tasks = [(suite.name, number) for suite in SUITES for number in range(suite.games)]
    # The slowest games first, so that the pool doesn't wait on a long one at the end.
    tasks.sort(key=lambda task: task[0] == "random-mirror")
    results = dict(zip(tasks, _map(_play_task, tasks, workers)))
    return {
        "format": FORMAT,
        "recorded_on": f"{platform.system()} {platform.machine()}, Python {platform.python_version()}",
        "suites": {
            suite.name: {"agents": list(suite.agents), "swap_seats": suite.swap_seats, "games": [results[(suite.name, number)] for number in range(suite.games)]}
            for suite in SUITES
        },
        "encoder": {str(seed): digest for seed, digest in zip(ENCODER_SEEDS, _map(encoder_digest, list(ENCODER_SEEDS), workers))},
    }


def load() -> dict:
    return json.loads(REPLAYS_FILE.read_text())


def save(recording: dict) -> None:
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    REPLAYS_FILE.write_text(json.dumps(recording, indent=1) + "\n")


def compare(suite: Suite, recorded: dict, now: dict) -> str | None:
    """None if game `recorded["seed"]` replayed identically, else what changed."""
    if recorded == now:
        return None
    seed = recorded["seed"]
    if suite.keep_choices and recorded["choices"] != now["choices"]:
        return f"{suite.name} seed {seed}: {first_different_choice(suite, recorded)}"
    if recorded["trace"] != now["trace"]:
        return (
            f"{suite.name} seed {seed}: the same answers, but the decisions changed (a question, an option's label, "
            f"their order, or the decisions' count {recorded['decisions']} -> {now['decisions']}). "
            f"Compare `scripts/golden.py show {suite.name} {seed}` on both commits."
        )
    changed = {key: (recorded[key], now[key]) for key in recorded if recorded[key] != now.get(key)}
    return f"{suite.name} seed {seed}: the outcome changed {changed}"


def first_different_choice(suite: Suite, recorded: dict) -> str:
    """Replay the recorded answers and ask the agents at every decision: the first one they answer
    differently, with its question and options."""
    seats, agents = _agents(suite, recorded["seed"])
    choices = [int(choice) for choice in recorded["choices"].split(",")]
    game = Game(seed=recorded["seed"], keep_log=False)
    for seat, agent in enumerate(agents):
        agent.start_game(seat, recorded["seed"])
    for step, expected in enumerate(choices):
        if game.done:
            return f"the game now ends after {step} decisions instead of {len(choices)}"
        decision = game.pending
        answer = agents[decision.player].choose(observe(game, decision.player))
        if answer != expected or expected >= len(decision.options):
            labels = [option.label for option in decision.options]
            was = labels[expected] if expected < len(labels) else f"option {expected}, which no longer exists"
            return (
                f"decision {step} (turn {game.turn}, P{decision.player}, {decision.kind}, {decision.prompt!r}) "
                f"was {was!r}, is now {labels[answer]!r}; options: {labels}"
            )
        game.step(expected)
    if not game.done:
        return "every answer is the same, but the game continues past the recorded decisions"
    return (
        "replayed here, every answer is the same as recorded: the agents answer differently from one run to the next "
        "(something depends on the process, such as the iteration order of a set of strings)"
    )


def check(recording: dict, suites: Iterable[Suite], *, quick: bool, workers: int = 1, encoder: bool = True) -> list[str]:
    """What differs from the recording, one line per game (empty if everything replays identically)."""
    suites = list(suites)
    tasks = [(suite.name, number) for suite in suites for number in range(suite.quick if quick else suite.games)]
    tasks.sort(key=lambda task: task[0] == "random-mirror")
    problems = []
    for (suite_name, number), now in zip(tasks, _map(_play_task, tasks, workers)):
        suite = SUITES_BY_NAME[suite_name]
        problem = compare(suite, recording["suites"][suite_name]["games"][number], now)
        if problem:
            problems.append(problem)
    if encoder:
        recorded = recording["encoder"]
        for seed, digest in zip(ENCODER_SEEDS, _map(encoder_digest, list(ENCODER_SEEDS), workers)):
            if recorded[str(seed)] != digest:
                problems.append(f"encoder: the network's inputs changed in random-mirror's game {seed}")
    if problems and not recording["recorded_on"].startswith(platform.system()):
        problems.append(f"(recorded on {recording['recorded_on']}, checked on {platform.system()}: floating-point "
                        "results can differ between systems, so a difference here may not come from the code)")
    return problems


def main(argv: list[str] | None = None) -> int:
    import argparse
    import os
    import time

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    record_parser = commands.add_parser("record", help="play every suite and overwrite tests/golden/replays.json")
    check_parser = commands.add_parser("check", help="replay the recording and list what changed")
    check_parser.add_argument("--quick", action="store_true", help="only the games pytest replays")
    check_parser.add_argument("--suite", action="append", choices=list(SUITES_BY_NAME), help="only these suites (repeatable)")
    for each in (record_parser, check_parser):
        each.add_argument("--workers", type=int, default=os.cpu_count(), help="processes (default: every core)")
    show_parser = commands.add_parser("show", help="print every decision of one game, to diff between commits")
    show_parser.add_argument("suite", choices=list(SUITES_BY_NAME))
    show_parser.add_argument("seed", type=int)
    arguments = parser.parse_args(argv)

    start = time.perf_counter()
    if arguments.command == "record":
        save(record(arguments.workers))
        print(f"recorded {REPLAYS_FILE} in {time.perf_counter() - start:.0f} s")
        return 0
    if arguments.command == "show":
        lines: list[str] = []
        print(json.dumps(play(SUITES_BY_NAME[arguments.suite], arguments.seed, lines)))
        print("\n".join(lines))
        return 0
    suites = [SUITES_BY_NAME[name] for name in arguments.suite] if arguments.suite else SUITES
    problems = check(load(), suites, quick=arguments.quick, workers=arguments.workers, encoder=not arguments.suite)
    print("\n".join(problems) or "every game replays identically")
    print(f"({time.perf_counter() - start:.0f} s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
