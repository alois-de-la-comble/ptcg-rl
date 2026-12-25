"""Greedy heuristic agent (docs/heuristic.md, build step 3): plays the option with the best
position evaluation Φ after it, one decision at a time.

The turn planner compares the end-of-turn Φ reachable from each option. Behaviour
cloning records the chosen action after planning and the profile's priority rules.
"""

from __future__ import annotations

import math
from collections import Counter

from ..decks import PROFILES
from ..engine.carddb import card_db
from ..engine.energy import POKEMON_AS_ENERGY
from ..engine.registry import ON_BENCH_FROM_HAND
from ..heuristic import forward, planner, registry, reply
from ..heuristic.evaluation import (
    DEFAULT_WEIGHTS,
    PHI_GAME_OVER,
    attack_options,
    evaluate_position,
    hand_completes,
    planned_attacker,
)
from ..heuristic.planner import STRICTLY_BETTER
from ..heuristic.position import Pokemon, Position, can_attach_to, is_attachable_energy, position_from_observation
from ..heuristic.search import DISCARD_SEARCHES
from ..heuristic.settings import NUMERIC_SETTINGS, TEXT_SETTINGS, text_setting
from .base import Agent

TIE_BREAK = 1e-6  # weight of the immediate Φ, so that it only separates options with the same end of turn


class GreedyAgent(Agent):
    name = "greedy"
    decks = frozenset(PROFILES)

    def __init__(self, weights: dict[str, float] | None = None, settings: dict[str, str] | None = None):
        self.weight_overrides = dict(weights or {})
        self.weights = DEFAULT_WEIGHTS | self.weight_overrides
        self.settings = dict(settings or {})  # evaluation variants, e.g. {"attack_value": "marginal"}
        self.unhandled: Counter = Counter()  # decisions the forward model doesn't know (scored as "no change")
        # Transposition table: ending values by position content, for the turn being played. Different
        # orders of the same actions (attach then bench, bench then attach) reach the same position.
        self.ending_values: dict[tuple, float] = {}
        self.ending_values_turn: tuple[int, int] | None = None

    @classmethod
    def with_parameters(cls, parameters: dict[str, str]) -> GreedyAgent:
        """Component weights (prizes, hand, board) are numbers; anything else is an evaluation setting."""
        known = DEFAULT_WEIGHTS.keys() | TEXT_SETTINGS.keys() | NUMERIC_SETTINGS
        for profile in PROFILES.values():
            known.update(profile.settings)
        for key in parameters:
            if key not in known:
                raise ValueError(f"unknown parameter {key!r} for {cls.name}; known parameters: {', '.join(sorted(known))}")
        weights = {key: float(value) for key, value in parameters.items() if key in DEFAULT_WEIGHTS}
        settings = {key: value for key, value in parameters.items() if key not in DEFAULT_WEIGHTS}
        return cls(weights, settings)

    def start_game(self, player: int, seed: int) -> None:
        self.ending_values, self.ending_values_turn = {}, None

    def choose(self, observation: dict) -> int:
        decision = observation["decision"]
        options = decision["options"]
        if len(options) == 1:
            return 0
        scores = self.option_scores(observation)
        return max(range(len(options)), key=lambda index: scores[index])

    # ------------------------------------------------------------ scores

    def evaluate(self, position: Position) -> float:
        if "phi" not in position.cache:
            position.cache["phi"] = evaluate_position(position, self.weight_overrides).phi
        return position.cache["phi"]

    def option_scores(self, observation: dict) -> list[float]:
        decision = observation["decision"]
        kind, options = decision["kind"], decision["options"]
        position = position_from_observation(observation, self.settings)
        profile = position.me.profile
        if self.ending_values_turn != (position.turn, position.viewer):  # the table only serves one turn
            self.ending_values, self.ending_values_turn = {}, (position.turn, position.viewer)
        if kind == "setup_active":
            return [profile.setup_active_score(option["card"]) for option in options]
        if kind == "setup_bench":
            return [profile.setup_bench_score(option, options, position) for option in options]
        if kind == "choose_count":
            choose = registry.COUNTS.get(decision["source"])
            target = choose(position) if choose else _draw_count(position, max(int(option["label"]) for option in options))
            return [-abs(int(option["label"]) - target) for option in options]
        if kind in ("discard", "search"):
            search = DISCARD_SEARCHES.get(decision["source"])
            if kind == "discard" and search and (discards := search.selected_discards(position, self.evaluate)):
                if len(discards) == 1:
                    return [float(option["card"] == discards[0]) for option in options]
                if not search.enabled(position):
                    return self._subset_scores(position, decision, [i for i, opt in enumerate(options) if opt["card"] in discards])
            if search and search.enabled(position):
                return search.scores(position, decision, observation["me"]["limbo"], self.end_of_turn_value)
        return self._scores(position, decision)

    def _subset_scores(self, position: Position, decision: dict, indices: list[int]) -> list[float]:
        """Filter before planning, then return scores in the engine's original option order."""
        options = decision["options"]
        subset = [options[i] for i in indices]
        scores = [-math.inf] * len(options)
        if not subset:
            return scores
        for i, score in zip(indices, self._scores(position, decision | {"options": subset}), strict=True):
            scores[i] = score
        return scores

    def _scores(self, position: Position, decision: dict) -> list[float]:
        kind, options = decision["kind"], decision["options"]
        unchanged = self.evaluate(position)
        ends, scores = [], []
        evolve_first = kind == "main" and text_setting(position.settings, "evolve_before_ending") == "1"
        evolutions = {}
        for index, option in enumerate(options):
            cases = self._outcomes(position, decision, option)
            if cases is None:
                self.unhandled[(kind, decision["prompt"].split(":")[0], option["kind"])] += 1
                ends.append(unchanged)
                scores.append(unchanged)
                continue
            if evolve_first and (option["kind"] == "evolve" or option["kind"] == "play_trainer" and option["card"] in registry.SHORTCUTS):
                [(_, alternatives)] = cases
                end_of_turn, evolutions[index] = max(
                    ((self.end_of_turn_value(outcome), outcome) for outcome in alternatives), key=lambda pair: pair[0]
                )
            else:
                end_of_turn = sum(probability * max(self.end_of_turn_value(outcome) for outcome in alternatives) for probability, alternatives in cases)
            immediate = sum(probability * max(self.evaluate(outcome) for outcome in alternatives) for probability, alternatives in cases)
            ends.append(end_of_turn)
            scores.append(end_of_turn + TIE_BREAK * immediate)  # on equal endings, take the gain now
            if kind == "use_power" and option["kind"] != "skip" and text_setting(position.settings, "power_progress") == "attacks":
                [(_, alternatives)] = cases
                if len(alternatives) == 1 and alternatives[0] is position:
                    # A use not worth the power is scored like not using it (the position
                    # unchanged), and loses the tie against "Don't use".
                    scores[-1] -= TIE_BREAK
        if kind == "promote" and text_setting(position.settings, "free_retreat_promote") == "1" and max(ends) < PHI_GAME_OVER:
            # Free retreat can reach the planned attacker, but it may cost the action needed to win.
            for index, option in enumerate(options):
                if _retreat_cost(position, option["target"]) == 0:
                    scores[index] += 100.0
        if kind == "main" and (strict := position.me.profile.strict_trainers(position)):
            _keep_unless_strictly_better(options, ends, scores, strict)
        always_attach = text_setting(position.settings, "always_attach")
        if kind == "main" and always_attach != "0":
            pokemon_as_energy = always_attach == "all"
            if not _delays_the_choice_of_attacker(position, pokemon_as_energy):
                _attach_before_ending_the_turn(options, scores, pokemon_as_energy)
        if kind == "main" and text_setting(position.settings, "always_supporter") == "1":
            _play_a_supporter_before_ending_the_turn(options, scores, position.me.supporter_played)
        if kind == "main" and position.me.profile.hold_bench_powers(position):
            self._hold_bench_powers_until_useful(position, options, scores)
        if evolutions:
            _evolve_before_ending(position, options, scores, evolutions)
        if kind == "use_power" and position.me.profile.decline_power(decision["source"], position.me, position):
            _skip_the_power(options, scores)
        return scores

    # ------------------------------------------------------------ the owner's rule on Poké-Powers used when benched

    def _hold_bench_powers_until_useful(self, position: Position, options: list[dict], scores: list[float]) -> None:
        """The owner's rule: a Basic whose Poké-Power is used when it is benched from the hand
        (Absol ex, Jolteon ★) stays in hand, below ending the turn, unless one of the owner's
        reasons to bench it holds (`reason_to_bench_a_power`). The turn-ending options are scored
        first, so it comes after the other rules."""
        turn_endings = [scores[index] for index, option in enumerate(options) if option["kind"] in ENDS_THE_TURN]
        if not turn_endings:
            return
        best_turn_ending = max(turn_endings)
        for index, option in enumerate(options):
            if (
                option["kind"] == "play_basic" and option["card"] in ON_BENCH_FROM_HAND
                and self.reason_to_bench_a_power(position, option["card"]) is None
            ):
                scores[index] = min(scores[index], best_turn_ending - 1.0)

    def reason_to_bench_a_power(self, position: Position, name: str) -> str | None:
        """Why benching `name` now is worth its Poké-Power, or None (the owner's three reasons):
        - "power useful": using the power raises Φ compared with benching it without using it
          (Cursed Eyes needs a damaged opposing Pokémon and a second one to move the damage to);
        - "would attack": it is the planned attacker once benched, or this turn's energy
          attachment goes on it;
        - "alone in play": our Active is our only Pokémon; a second one keeps us from running out
          of Pokémon and gives the Active something to retreat or be sacrificed for."""
        if len(position.me.pokemon) < 2:
            return "alone in play"
        benched_without_power, *benched_with_power = planner.play_basic(position, name, self.ending_value)
        without_power = self.ending_value(benched_without_power)
        if any(self.ending_value(outcome) > without_power + STRICTLY_BETTER for outcome in benched_with_power):
            return "power useful"
        side = benched_without_power.me
        newcomer = side.pokemon[-1]
        if planned_attacker(side, benched_without_power) is newcomer:
            return "would attack"
        if self._best_attachment_target(benched_without_power) is newcomer:
            return "would attack"
        return None

    def _best_attachment_target(self, position: Position) -> Pokemon | None:
        """The Pokémon this turn's energy attachment would go on (the best ending value over the
        energy cards in hand and the targets), or None when no energy can be attached this turn."""
        side = position.me
        if side.energy_attached:
            return None
        best_target, best_value = None, float("-inf")
        for name in dict.fromkeys(side.known_hand):
            if not is_attachable_energy(name):
                continue
            for index, pokemon in enumerate(side.pokemon):
                if not can_attach_to(name, pokemon):
                    continue
                value = max(self.ending_value(outcome) for outcome in forward.attach(position, name, forward.board_position_of(side, index)))
                if value > best_value:
                    best_target, best_value = pokemon, value
        return best_target

    def end_of_turn_value(self, position: Position) -> float:
        """The value of a position reached by an option: the best end of turn the plan can reach
        from it (docs/heuristic.md, section 3), with `plan_depth` more actions."""
        depth = int(text_setting(position.settings, "plan_depth"))
        if text_setting(position.settings, "reply") == "1":
            # The plan picks its path with the plain ending value; the reply only scores where it leads.
            if depth > 0:
                position = planner.best_plan(position, depth, self.ending_value, self.evaluate)[1]
            return self.ending_value(position, reply_value=lambda ending: reply.reply_value(ending, self.evaluate))
        if depth <= 0:
            return self.ending_value(position)
        return planner.plan_value(position, depth, self.ending_value, self.evaluate)

    def ending_value(self, position: Position, reply_value=None) -> float:
        """Φ compared at the end of our turn: a position where our turn goes on is worth its best
        ending, either ending the turn now or attacking now. Otherwise an attack, which ends the turn,
        would always be compared with positions where the turn hasn't ended yet (and win against
        attaching an energy first). `reply_value`, if given, scores each ending instead of Φ."""
        if reply_value is None:
            key = position.content_key()
            if key not in self.ending_values:
                self.ending_values[key] = self._ending_value(position, self.evaluate)
            return self.ending_values[key]
        return self._ending_value(position, reply_value)

    def _ending_value(self, position: Position, score) -> float:
        if text_setting(position.settings, "end_of_turn") == "0" or position.phase != "play" or position.current != position.viewer:
            return score(position)
        endings = forward.end_turn_now(position) + forward.attack_continuations(position)
        return max(score(ending) for ending in endings)

    # ------------------------------------------------------------ what each option does

    def _outcomes(self, position: Position, decision: dict, option: dict) -> list[tuple[float, list[Position]]] | None:
        """(probability, alternatives) pairs; None when the model doesn't know this decision."""
        kind, source = decision["kind"], decision["source"]
        option_kind, card, target = option["kind"], option["card"], option["target"]
        me = position.me
        if option_kind == "skip" or option_kind == "end_turn" and kind != "main":
            return [(1.0, [position])]
        if kind == "main":
            return self._main_action(position, option)
        model = registry.CHOICES.get((kind, source))
        if model is not None:
            alternatives = model(position, decision, option, self.evaluate, self.ending_value)
            return [(1.0, alternatives)] if alternatives else None
        if kind == "search":
            outcome = position.copy()
            forward.take_from_deck(outcome.me, card)
            forward.add_to_hand(outcome.me, [card])
            return [(1.0, [outcome])]
        if kind == "discard":
            return [(1.0, [forward.discard_from_hand(position, card)])]
        if kind == "discard_energy":
            outcome = position.copy()
            active = outcome.me.active
            if active is None or card not in active.energies:
                return None
            active.energies.remove(card)
            outcome.me.discard.append(card)
            return [(1.0, [outcome])]
        if kind in ("discard_bench", "promote"):
            outcome = position.copy()
            index = forward.index_of(outcome.me, target[1])
            if kind == "discard_bench":
                forward.discard_pokemon(outcome.me, index)
            else:
                forward.promote(outcome.me, index)
                # After the opponent's KO, plan from our next turn with a fresh attachment
                # and a draw from the public model. A promotion on our own turn stays there.
                if outcome.current != outcome.viewer and decision.get("turn_ending"):
                    forward.end_turn(outcome)
            return [(1.0, [outcome])]
        if kind == "choose_target" and source in registry.TARGETS:
            owner, board_position = target
            index = forward.index_of(position.side(owner), board_position)
            outcomes = forward.attack(position, *registry.TARGETS[source], forced_target=index)
            return [(1.0, outcomes or forward.end_turn_now(position))]
        if kind == "use_power" and option_kind == "use":
            outcomes = forward.power_outcomes(position, me, source)
            if any(card_db()[name].power == source for name in ON_BENCH_FROM_HAND):
                outcomes = planner.power_uses_worth_it(position, outcomes, self.ending_value)
            return [(1.0, outcomes or [position])]
        return None

    def _main_action(self, position: Position, option: dict) -> list[tuple[float, list[Position]]] | None:
        option_kind, card, target = option["kind"], option["card"], option["target"]
        if option_kind == "use_power":
            return [(1.0, forward.use_power(position, forward.index_of(position.me, target[1])) or [position])]
        if option_kind == "play_basic":
            return [(1.0, planner.play_basic(position, card, self.ending_value))]
        if option_kind == "evolve":
            return [(1.0, forward.evolve(position, card, target[1]))]
        if option_kind == "attach":
            return [(1.0, forward.attach(position, card, target[1]))]
        if option_kind == "play_trainer":
            # For discard/search effects, compare complete continuations exactly as at the live choices.
            # Inside an existing plan the planner uses immediate Φ to avoid recursively starting new plans.
            search = DISCARD_SEARCHES.get(card)
            if search and search.preselect(position):
                played = forward.prepare_trainer(position, card)
                return search.trainer(played, played.me, self.end_of_turn_value, discard_score=self.evaluate)
            score = self.end_of_turn_value if search and search.enabled(position) else self.evaluate
            return forward.play_trainer(position, card, score)
        if option_kind == "retreat":
            return [(1.0, forward.retreat(position, target[1]))]
        if option_kind == "attack":
            attack_name = option["attack"]
            return [(1.0, forward.attack(position, card, attack_name) or forward.end_turn_now(position))]
        if option_kind == "end_turn":
            return [(1.0, forward.end_turn_now(position))]
        return None


def _keep_unless_strictly_better(options: list[dict], ends: list[float], scores: list[float], strict: frozenset[str]) -> None:
    """The owner's rule: a card in strict is played only if its end of turn
    beats every other option's; a tie (the tie-break on immediate Φ) keeps it in hand."""
    for index, option in enumerate(options):
        if option["kind"] == "play_trainer" and option["card"] in strict:
            best_other = max((end for other, end in enumerate(ends) if other != index), default=float("-inf"))
            if ends[index] <= best_other + STRICTLY_BETTER:
                scores[index] = float("-inf") if best_other > float("-inf") else scores[index]


def _skip_the_power(options: list[dict], scores: list[float]) -> None:
    """A power the forward model declines (no outcome) would tie with skipping it: skip wins."""
    skip = next(index for index, option in enumerate(options) if option["kind"] == "skip")
    for index, option in enumerate(options):
        if option["kind"] == "use":
            scores[index] = min(scores[index], scores[skip] - 1.0)


ENDS_THE_TURN = {"end_turn", "attack"}


def _evolve_before_ending(
    position: Position, options: list[dict], scores: list[float], evolutions: dict[int, Position],
) -> None:
    """Only override an attack or a pass. Keep winning attacks and avoid sacrificing damage."""
    best = max(range(len(scores)), key=scores.__getitem__)
    if options[best]["kind"] not in ENDS_THE_TURN or scores[best] >= PHI_GAME_OVER:
        return
    for index in sorted(evolutions, key=scores.__getitem__, reverse=True):
        outcome = evolutions[index]
        if options[index]["kind"] == "play_trainer":
            # Don't force a consumable shortcut for a Stage 1.
            if not any(a.name != b.name and b.definition.stage == 2 for a, b in zip(position.me.pokemon, outcome.me.pokemon)):
                continue
        if outcome.me.active.name != position.me.active.name and forward.active_damage_now(outcome) < forward.active_damage_now(position):
            continue
        scores[index] = math.nextafter(scores[best], math.inf)
        return


def _attach_before_ending_the_turn(options: list[dict], scores: list[float], pokemon_as_energy: bool) -> None:
    """The owner's rule: the turn doesn't end (by passing or attacking) while an energy card can
    still be attached. The scores still choose which energy and where. With `pokemon_as_energy`,
    Holon's Castform and Holon's Voltorb count as energy cards. An attack that wins the game is kept."""
    attaches = [
        index
        for index, option in enumerate(options)
        if option["kind"] == "attach" and (pokemon_as_energy or option["card"] not in POKEMON_AS_ENERGY)
    ]
    if not attaches:
        return
    best_attach = max(scores[index] for index in attaches)
    for index, option in enumerate(options):
        if option["kind"] in ENDS_THE_TURN and scores[index] < PHI_GAME_OVER:
            scores[index] = min(scores[index], best_attach - 1.0)


def _play_a_supporter_before_ending_the_turn(options: list[dict], scores: list[float], supporter_played: bool) -> None:
    """The same rule for the turn's Supporter: the turn doesn't end while a Supporter can be
    played. The scores still choose which one. With no Supporter to play and none played this
    turn, Holon Transceiver is played first to fetch one (the owner's addition). An attack that
    wins the game is kept."""
    supporters = [
        index
        for index, option in enumerate(options)
        if option["kind"] == "play_trainer" and card_db()[option["card"]].is_supporter
    ]
    if not supporters and not supporter_played:
        supporters = [
            index for index, option in enumerate(options) if option["kind"] == "play_trainer" and option["card"] in registry.SUPPORTER_SEARCH
        ]
    if not supporters:
        return
    best_supporter = max(scores[index] for index in supporters)
    for index, option in enumerate(options):
        if option["kind"] in ENDS_THE_TURN and scores[index] < PHI_GAME_OVER:
            scores[index] = min(scores[index], best_supporter - 1.0)


def _delays_the_choice_of_attacker(position: Position, pokemon_as_energy: bool) -> bool:
    """The owner's exception to the rule above: with a single energy card in hand that would ready
    an attack on two different Pokémon, keeping it lets next turn choose which one gets it."""
    side = position.me
    energies = [name for name in side.known_hand if is_attachable_energy(name) and (pokemon_as_energy or name not in POKEMON_AS_ENERGY)]
    if len(energies) != 1:
        return False
    readied = {option.pokemon_index for option in attack_options(side, position) if option.missing == 1 and hand_completes(side, option)}
    return len(readied) >= 2


def _retreat_cost(position: Position, target) -> int:
    side = position.side(target[0])
    return side.pokemon[forward.index_of(side, target[1])].definition.retreat


def _draw_count(position: Position, maximum: int) -> int:
    """Draw as many as allowed, but keep forward.KEEP_IN_DECK cards in the deck."""
    return max(0, min(maximum, position.me.deck_count - forward.KEEP_IN_DECK))
