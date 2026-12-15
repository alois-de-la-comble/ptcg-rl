"""The recorded games replay identically (ptcg_rl/golden.py, tests/golden/README.md).

pytest replays a quick subset: every random game, a few games of each heuristic suite, and the encoder
digest. `PTCG_GOLDEN=full uv run pytest tests/test_golden.py` replays them all on one core; `uv run
python scripts/golden.py check` does the same on every core.
"""

import os

import pytest

from ptcg_rl import golden

FULL = os.environ.get("PTCG_GOLDEN") == "full"
RECORDING = golden.load()


@pytest.mark.parametrize("suite", golden.SUITES, ids=lambda suite: suite.name)
def test_recorded_games_replay_identically(suite):
    problems = golden.check(RECORDING, [suite], quick=not FULL, encoder=False)
    assert not problems, "\n".join(problems)


def test_the_network_reads_the_same_inputs():
    problems = golden.check(RECORDING, [], quick=True, encoder=True)
    assert not problems, "\n".join(problems)


def test_a_changed_answer_is_found_and_explained():
    suite = golden.SUITES_BY_NAME["greedy-fast-vs-greedy"]
    recorded = dict(RECORDING["suites"][suite.name]["games"][0])
    choices = recorded["choices"].split(",")
    # Pretend the recording answered differently at the first decision with a choice.
    step = next(index for index, choice in enumerate(choices) if choice == "0")
    choices[step] = "1"
    recorded["choices"] = ",".join(choices)
    message = golden.compare(suite, recorded, golden.play(suite, 0))
    assert message is not None and f"decision {step} " in message
