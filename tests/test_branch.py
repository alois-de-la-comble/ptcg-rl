import random
from collections import Counter

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ptcg_rl.engine import Game, check_invariants, observe  # noqa: E402
from ptcg_rl.rl.branch import (  # noqa: E402
    Position,
    add_lookahead,
    can_redeal,
    game_at,
    knows_prizes,
    option_outcomes,
    redeal,
    self_play,
)
from ptcg_rl.rl.network import NetConfig, PolicyValueNet  # noqa: E402

SMALL = NetConfig(width=32, layers=1, heads=2)


def branchable_positions(seed: int, every: int = 7) -> list[Position]:
    """Decisions of a random game, one in `every`, that can be branched from."""
    game, rng, positions = Game(seed=seed, keep_log=False), random.Random(seed), []
    while not game.done:
        if len(game.history) % every == 0 and can_redeal(game, game.pending.player):
            positions.append(Position(seed, tuple(game.history)))
        game.step(rng.randrange(len(game.pending.options)))
    return positions


def zone_names(game: Game, seat: int) -> dict[str, Counter]:
    me, them = game.players[seat], game.players[1 - seat]
    return {
        "mine": Counter(card.name for card in [*me.deck, *me.prizes]),
        "my prizes": Counter(card.name for card in me.prizes),
        "theirs": Counter(card.name for card in [*them.deck, *them.prizes, *them.hand]),
    }


@pytest.mark.parametrize("seed", range(4))
def test_redeal_keeps_what_the_player_sees_and_the_game_goes_on(seed):
    for number, position in enumerate(branchable_positions(seed)):
        game = game_at(position)
        seat = game.pending.player
        before, names = observe(game, seat), zone_names(game, seat)
        redeal(game, seat, random.Random(number))
        assert observe(game, seat) == before
        after = zone_names(game, seat)
        assert after["mine"] == names["mine"] and after["theirs"] == names["theirs"]
        if knows_prizes(game, seat):
            assert after["my prizes"] == names["my prizes"]
        check_invariants(game)
        rng = random.Random(number)
        while not game.done:
            game.step(rng.randrange(len(game.pending.options)))
            check_invariants(game)


def test_redeal_moves_the_hidden_cards():
    position = branchable_positions(0)[3]
    decks = set()
    for number in range(5):
        game = game_at(position)
        seat = game.pending.player
        redeal(game, seat, random.Random(number))
        decks.add(tuple(card.uid for card in game.players[1 - seat].deck))
    assert len(decks) == 5


def test_option_outcomes_use_common_random_numbers():
    net = PolicyValueNet(SMALL).eval()
    position = next(p for p in branchable_positions(1) if len(game_at(p).pending.options) > 1)
    outcomes = option_outcomes(net, position, [0, 0, 1], rollouts=4, seed=3, horizon=2)
    assert outcomes.shape == (3, 4)
    assert np.all(np.abs(outcomes) <= 1)
    np.testing.assert_allclose(outcomes[0], outcomes[1], atol=1e-6)  # the same option, the same luck
    np.testing.assert_allclose(outcomes, option_outcomes(net, position, [0, 0, 1], rollouts=4, seed=3, horizon=2), atol=1e-6)


def test_self_play_scores_and_looks_ahead():
    net = PolicyValueNet(SMALL).eval()
    scored = self_play(net, [5])
    assert scored and all(len(item.probabilities) == len(item.labels) > 1 for item in scored)
    sample = [item for item in scored if item.branchable][:20]
    add_lookahead(net, sample)
    assert all(item.lookahead is not None and len(item.lookahead) == len(item.labels) for item in sample)
    assert all(item.lookahead_regret >= -1e-6 and item.stakes >= 0 for item in sample)
