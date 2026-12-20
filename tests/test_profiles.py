"""Non-mirror checks using the same cards with deliberately different strategies."""

from typing import ClassVar

import pytest
from helpers import active, hand, new_game, start

from ptcg_rl.agents import make_agent
from ptcg_rl.decks import PROFILES, Absolutions, DeckProfile, profile_for
from ptcg_rl.engine import observe
from ptcg_rl.heuristic import evaluate_position, position_from_observation
from ptcg_rl.heuristic.evaluation import board_value, hand_value


class Other(DeckProfile):
    card_values: ClassVar = dict.fromkeys(Absolutions.card_values, 1)
    settings: ClassVar = {"need_penalty": "0", "copy_discount": "1"}

    def in_play_value(self, pokemon, side, position):
        return 17.0


class Patch(Other):
    card_values: ClassVar = dict.fromkeys(Other.card_values, 5)
    settings: ClassVar = Other.settings | {"copy_discount": "0", "plan_depth": "0"}
    weights: ClassVar = {"hand": 2.0, "board": 0.0}

    def setup_active_score(self, name):
        return float(name == "Eevee")


class Home(Other):
    def against(self, opponent_deck):
        return Patch() if opponent_deck == "away" else self


@pytest.fixture
def matchup(monkeypatch):
    monkeypatch.setitem(PROFILES, "home", Home())
    monkeypatch.setitem(PROFILES, "away", Other())
    game = new_game()
    for player in (0, 1):
        active(game, player, "Eevee")
        hand(game, player, "Lightning Energy", "Lightning Energy")
    start(game)
    view = observe(game, 0)
    view["me"]["deck"], view["opponent"]["deck"] = "home", "away"
    yield view
    profile_for.cache_clear()


def test_both_profiles_are_resolved_by_deck_and_retained_in_plans(matchup):
    position = position_from_observation(matchup)
    assert isinstance(position.me.profile, Patch)
    assert position.opponent.profile is PROFILES["away"]
    assert position.copy().me.profile is position_from_observation(matchup).me.profile
    assert position.copy().opponent.profile is position.opponent.profile
    assert profile_for("home", "home") is PROFILES["home"]
    assert hand_value(position.me, position) == 5  # second copy discounted to zero
    assert hand_value(position.opponent, position) == position.opponent.unknown_hand_count
    # Change only the opponent's profile. The support bonus and the cache key must follow it.
    other = position.copy()
    other.opponent.profile = PROFILES["absolutions"]
    assert position.content_key() != other.content_key()
    assert board_value(position.opponent, position) == pytest.approx(board_value(other.opponent, other) + 17)


def test_cli_overrides_settings_and_weights_without_changing_the_profile(matchup):
    agent = make_agent("greedy:hand=0.25,plan_depth=1,copy_discount=1")
    position = position_from_observation(matchup, agent.settings)
    assert position.settings["plan_depth"] == "1"
    assert hand_value(position.me, position) == 10
    original = position_from_observation(matchup)
    assert original.settings["plan_depth"] == "0"
    assert hand_value(original.me, original) == 5
    result = evaluate_position(position)
    assert result.components["hand"] != 0
    assert result.phi == pytest.approx(result.components["prizes"] + 2 * result.components["hand"])
    assert agent.evaluate(position) == pytest.approx(result.components["prizes"] + 0.25 * result.components["hand"])


def test_setup_uses_the_viewers_matchup_profile(matchup):
    matchup["decision"] = {"kind": "setup_active", "options": [{"card": "Absol ex"}, {"card": "Eevee"}]}
    assert make_agent("greedy").choose(matchup) == 1


def test_no_fallback_card_value(matchup):
    position = position_from_observation(matchup)
    with pytest.raises(KeyError):
        position.me.profile.card_value("missing card", position.me, position)


def test_all_deck_parameters_are_available_through_make_agent():
    agent = make_agent(
        "greedy:setup_absol=1,stump_rule=0,swirl_rule=1,hold_powers=0,mentor_discard=before_search,cursed_eyes_reserve=6"
    )
    view = observe(new_game(), 0)
    view["decision"] = {
        "kind": "setup_bench",
        "options": [
            {"kind": "skip", "card": None},
            {"kind": "play_basic", "card": "Absol ex"},
            {"kind": "play_basic", "card": "Eevee"},
        ],
    }
    assert agent.choose(view) == 1
    assert make_agent("greedy").choose(view) == 2
