"""Greedy heuristic agent (docs/heuristic.md, build step 3): plays the option with the best
position evaluation Φ after it, one decision at a time.

`option_scores` gives every option a score (the expected Φ after it). The turn planner will
replace these scores; behaviour cloning will learn from them.
"""

from __future__ import annotations

from collections import Counter

from ..engine.carddb import card_db
from ..engine.energy import POKEMON_AS_ENERGY
from ..heuristic import forward, planner, reply
from ..heuristic.attacks import TARGET_ANY
from ..heuristic.evaluation import (
    BASE_CARD_VALUES,
    DEFAULT_WEIGHTS,
    PHI_GAME_OVER,
    attack_options,
    evaluate_position,
    hand_completes,
    planned_attacker,
)
from ..heuristic.planner import STRICTLY_BETTER
from ..heuristic.position import Pokemon, Position, can_attach_to, is_attachable_energy, position_from_observation
from ..heuristic.settings import NUMERIC_SETTINGS, TEXT_SETTINGS, text_setting
from .base import Agent

# Attacks that ask for a target, by the prompt's first words: (card the attack is printed on, attack).
TARGETED_ATTACKS = {attack: (card, attack) for card, attack in TARGET_ANY}
TIE_BREAK = 1e-6  # weight of the immediate Φ, so that it only separates options with the same end of turn
PLAY_ONLY_IF_STRICTLY_BETTER = {"Giant Stump"}  # it changes both Benches: kept unless it improves the end of turn


class GreedyAgent(Agent):
    name = "greedy"
    decks = frozenset({"absolutions"})  # its card values and forward models only know these cards

    def __init__(self, weights: dict[str, float] | None = None, settings: dict[str, str] | None = None):
        self.weights = {**DEFAULT_WEIGHTS, **(weights or {})}
        self.settings = dict(settings or {})  # evaluation variants, e.g. {"attack_value": "marginal"}
        self.cursed_eyes_source: tuple[int, int] | None = None  # remembered between the two Cursed Eyes questions
        self.unhandled: Counter = Counter()  # decisions the forward model doesn't know (scored as "no change")
        # Transposition table: ending values by position content, for the turn being played. Different
        # orders of the same actions (attach then bench, bench then attach) reach the same position.
        self.ending_values: dict[tuple, float] = {}
        self.ending_values_turn: tuple[int, int] | None = None

    @classmethod
    def with_parameters(cls, parameters: dict[str, str]) -> "GreedyAgent":
        """Component weights (prizes, hand, board) are numbers; anything else is an evaluation setting."""
        for key in parameters:
            if key not in DEFAULT_WEIGHTS and key not in TEXT_SETTINGS and key not in NUMERIC_SETTINGS:
                known = sorted([*DEFAULT_WEIGHTS, *TEXT_SETTINGS, *NUMERIC_SETTINGS])
                raise ValueError(f"unknown parameter {key!r} for {cls.name}; known parameters: {', '.join(known)}")
        weights = {key: float(value) for key, value in parameters.items() if key in DEFAULT_WEIGHTS}
        settings = {key: value for key, value in parameters.items() if key not in DEFAULT_WEIGHTS}
        return cls(weights, settings)

    def start_game(self, player: int, seed: int) -> None:
        self.cursed_eyes_source = None
        self.ending_values, self.ending_values_turn = {}, None

    def choose(self, observation: dict) -> int:
        decision = observation["decision"]
        options = decision["options"]
        if len(options) == 1:
            return 0
        scores = self.option_scores(observation)
        choice = max(range(len(options)), key=lambda index: scores[index])
        if decision["prompt"].startswith("Cursed Eyes: move damage counters from"):
            self.cursed_eyes_source = options[choice]["target"]
        return choice

    # ------------------------------------------------------------ scores

    def evaluate(self, position: Position) -> float:
        if "phi" not in position.cache:
            position.cache["phi"] = evaluate_position(position, self.weights).phi
        return position.cache["phi"]

    def option_scores(self, observation: dict) -> list[float]:
        decision = observation["decision"]
        kind, options = decision["kind"], decision["options"]
        position = position_from_observation(observation)
        position.settings = self.settings
        if self.ending_values_turn != (position.turn, position.viewer):  # the table only serves one turn
            self.ending_values, self.ending_values_turn = {}, (position.turn, position.viewer)
        if kind == "setup_active":
            return [_setup_active_score(option["card"]) for option in options]
        if kind == "setup_bench":
            hold_absol = text_setting(self.settings, "setup_absol") == "0"
            return [_setup_bench_score(option, options, observation["me"], hold_absol) for option in options]
        if kind == "choose_count":
            target = _draw_count(position, max(int(option["label"]) for option in options))
            return [-abs(int(option["label"]) - target) for option in options]
        if kind == "promote" and text_setting(self.settings, "free_retreat_promote") == "1":
            free = [index for index, option in enumerate(options) if _retreat_cost(position, option["target"]) == 0]
            if free:  # docs/heuristic.md 3.1: it can retreat for free into the planned attacker
                bonus = [100.0 if index in free else 0.0 for index in range(len(options))]
                return [score + extra for score, extra in zip(self._scores(position, decision), bonus)]
        return self._scores(position, decision)

    def _scores(self, position: Position, decision: dict) -> list[float]:
        kind, options = decision["kind"], decision["options"]
        unchanged = self.evaluate(position)
        ends, scores = [], []
        for option in options:
            cases = self._outcomes(position, decision, option)
            if cases is None:
                self.unhandled[(kind, decision["prompt"].split(":")[0], option["kind"])] += 1
                ends.append(unchanged)
                scores.append(unchanged)
                continue
            end_of_turn = sum(probability * max(self.end_of_turn_value(outcome) for outcome in alternatives) for probability, alternatives in cases)
            immediate = sum(probability * max(self.evaluate(outcome) for outcome in alternatives) for probability, alternatives in cases)
            ends.append(end_of_turn)
            scores.append(end_of_turn + TIE_BREAK * immediate)  # on equal endings, take the gain now
            if kind == "use_power" and option["kind"] != "skip" and text_setting(self.settings, "power_progress") == "attacks":
                [(_, alternatives)] = cases
                if len(alternatives) == 1 and alternatives[0] is position:
                    # A use not worth the power is scored like not using it (the position
                    # unchanged), and loses the tie against "Don't use".
                    scores[-1] -= TIE_BREAK
        if kind == "main" and text_setting(self.settings, "stump_rule") == "1":
            _keep_unless_strictly_better(options, ends, scores)
        always_attach = text_setting(self.settings, "always_attach")
        if kind == "main" and always_attach != "0":
            pokemon_as_energy = always_attach == "all"
            if not _delays_the_choice_of_attacker(position, pokemon_as_energy):
                _attach_before_ending_the_turn(options, scores, pokemon_as_energy)
        if kind == "main" and text_setting(self.settings, "always_supporter") == "1":
            _play_a_supporter_before_ending_the_turn(options, scores, position.me.supporter_played)
        if kind == "main" and text_setting(self.settings, "hold_powers") == "1":
            self._hold_bench_powers_until_useful(position, options, scores)
        if kind == "use_power" and decision["prompt"] == "Use Evolutionary Swirl?" and forward.swirl_declined(position, position.me):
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
            if option["kind"] == "play_basic" and option["card"] in forward.POWERS_ON_BENCH:
                if self.reason_to_bench_a_power(position, option["card"]) is None:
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
        depth = int(text_setting(self.settings, "plan_depth"))
        if text_setting(self.settings, "reply") == "1":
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
        if text_setting(self.settings, "end_of_turn") == "0" or position.phase != "play" or position.current != position.viewer:
            return score(position)
        endings = forward.end_turn_now(position) + forward.attack_continuations(position)
        return max(score(ending) for ending in endings)

    # ------------------------------------------------------------ what each option does

    def _outcomes(self, position: Position, decision: dict, option: dict) -> list[tuple[float, list[Position]]] | None:
        """(probability, alternatives) pairs; None when the model doesn't know this decision."""
        kind, prompt = decision["kind"], decision["prompt"]
        option_kind, card, target = option["kind"], option["card"], option["target"]
        me = position.me
        if option_kind == "skip" or option_kind == "end_turn" and kind != "main":
            return [(1.0, [position])]
        if kind == "main":
            alternatives = self._main_action(position, option)
            return None if alternatives is None else alternatives
        if kind == "search":
            return [(1.0, [_found(position, card, prompt)])]
        if kind == "discard":
            outcome = position.copy()
            side = outcome.me
            forward.remove_from_hand(side, card)
            side.discard.append(card)
            if prompt.startswith("Holon Adventurer") and card_db()[card].is_pokemon and card_db()[card].is_delta:
                forward.draw_unknown(side, 1)
            if prompt.startswith("Holon Mentor") and text_setting(self.settings, "mentor_discard") == "after_search":
                # Judge the discard by the hand after Mentor's best search (Jolteon ex is kept when Eevee comes).
                return [(1.0, [forward.search_best(outcome, side.index, forward.mentor_basics(side), 3, self.evaluate)])]
            return [(1.0, [outcome])]
        if kind == "discard_energy":
            outcome = position.copy()
            active = outcome.me.active
            if active is None or card not in active.energies:
                return None
            active.energies.remove(card)
            outcome.me.discard.append(card)
            return [(1.0, [outcome])]
        if kind in ("discard_bench", "promote") or (kind == "choose_target" and target is not None and target[0] == me.index and prompt.startswith(("Giant Stump", "Choose your new Active"))):
            outcome = position.copy()
            index = forward.index_of(outcome.me, target[1])
            if kind == "discard_bench":
                forward.discard_pokemon(outcome.me, index)
            else:
                forward.promote(outcome.me, index)
            return [(1.0, [outcome])]
        if kind == "choose_target":
            return self._target(position, prompt, target)
        if kind == "use_power":
            return self._power(position, prompt, option)
        if kind == "choose_card":
            return _choose_card(position, prompt, option)
        return None

    def _main_action(self, position: Position, option: dict) -> list[tuple[float, list[Position]]] | None:
        option_kind, card, target = option["kind"], option["card"], option["target"]
        if option_kind == "play_basic":
            return [(1.0, planner.play_basic(position, card, self.ending_value))]
        if option_kind == "evolve":
            return [(1.0, forward.evolve(position, card, target[1]))]
        if option_kind == "attach":
            return [(1.0, forward.attach(position, card, target[1]))]
        if option_kind == "play_trainer":
            return forward.play_trainer(position, card, self.evaluate)
        if option_kind == "retreat":
            return [(1.0, forward.retreat(position, target[1]))]
        if option_kind == "attack":
            attack_name = option["label"].split(" (from ")[0]
            return [(1.0, forward.attack(position, card, attack_name) or forward.end_turn_now(position))]
        if option_kind == "end_turn":
            return [(1.0, forward.end_turn_now(position))]
        return None

    def _target(self, position: Position, prompt: str, target) -> list[tuple[float, list[Position]]] | None:
        owner, board_position = target
        side = position.side(owner)
        index = forward.index_of(side, board_position)
        for words, (source, attack_name) in TARGETED_ATTACKS.items():
            if prompt.startswith(words):
                return [(1.0, forward.attack(position, source, attack_name, forced_target=index) or forward.end_turn_now(position))]
        if prompt.startswith("Super Scoop Up"):
            return [(1.0, [forward.scoop_up(position, owner, index)])]
        if prompt.startswith("Power Move: switch"):
            outcome = position.copy()
            forward.promote(outcome.me, index)
            forward.end_turn(outcome)
            return [(1.0, [outcome])]
        if prompt.startswith("Cursed Eyes: move them to") and self.cursed_eyes_source is not None:
            source_owner, source_position = self.cursed_eyes_source
            source_index = forward.index_of(position.side(source_owner), source_position)
            moved = forward.move_counters(position, owner, source_index, index)
            # A move not worth the power is scored like not moving anything (power_progress=attacks).
            return [(1.0, planner.power_uses_worth_it(position, [moved], self.ending_value) or [position])]
        return None

    def _power(self, position: Position, prompt: str, option: dict) -> list[tuple[float, list[Position]]] | None:
        if option["kind"] == "use":
            power = prompt.removeprefix("Use ").removesuffix("?")
            outcomes = forward.power_outcomes(position, position.me, power)
            if power in forward.POWERS_ON_BENCH.values():  # Yellow Ray: scored like "don't use" unless worth it
                outcomes = planner.power_uses_worth_it(position, outcomes, self.ending_value)
            return [(1.0, outcomes or [position])]
        owner, board_position = option["target"]
        side = position.side(owner)
        index = forward.index_of(side, board_position)
        if prompt.startswith("Cursed Eyes"):
            destinations = [
                forward.move_counters(position, owner, index, destination)
                for destination in range(len(side.pokemon))
                if destination != index
            ]
            # Only the moves worth the power count; with none, this source is scored like "don't use".
            return [(1.0, planner.power_uses_worth_it(position, destinations, self.ending_value) or [position])]
        if prompt.startswith("Devo Flash"):
            return [(1.0, [forward.devolve(position, owner, index)])]
        return None


def _keep_unless_strictly_better(options: list[dict], ends: list[float], scores: list[float]) -> None:
    """The owner's rule: a card in PLAY_ONLY_IF_STRICTLY_BETTER is played only if its end of turn
    beats every other option's; a tie (the tie-break on immediate Φ) keeps it in hand."""
    for index, option in enumerate(options):
        if option["kind"] == "play_trainer" and option["card"] in PLAY_ONLY_IF_STRICTLY_BETTER:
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
FETCHES_A_SUPPORTER = {"Holon Transceiver"}  # an Item that searches the deck or the discard pile for a Holon Supporter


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
            index for index, option in enumerate(options) if option["kind"] == "play_trainer" and option["card"] in FETCHES_A_SUPPORTER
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


def _found(position: Position, card: str, prompt: str) -> Position:
    """A card found in the deck goes to the hand, the Bench (Call for Family) or Mew ex (Power Move)."""
    outcome = position.copy()
    side = outcome.me
    forward.take_from_deck(side, card)
    if prompt.startswith("Call for Family"):
        side.pokemon.append(Pokemon.new_in_play(card, outcome.turn))
    elif prompt.startswith("Power Move") and side.active is not None:
        side.active.energies.append(card)
    else:
        forward.add_to_hand(side, [card])
    return outcome


def _choose_card(position: Position, prompt: str, option: dict) -> list[tuple[float, list[Position]]] | None:
    card = option["card"]
    outcome = position.copy()
    side = outcome.me
    if prompt.startswith("Holon's Castform"):
        holders = [pokemon for pokemon in side.pokemon if card in pokemon.energies]
        if not holders:
            return None
        holders[0].energies.remove(card)
        holders[0].energies.append("Holon's Castform")
        forward.add_to_hand(side, [card])
        return [(1.0, [outcome])]
    if prompt.startswith("Holon Transceiver"):
        if option["label"].endswith("from discard"):
            side.discard.remove(card)
        else:
            forward.take_from_deck(side, card)
        forward.add_to_hand(side, [card])
        return [(1.0, [outcome])]
    return None


def _retreat_cost(position: Position, target) -> int:
    side = position.side(target[0])
    return side.pokemon[forward.index_of(side, target[1])].definition.retreat


HELD_AT_SETUP = {"Absol ex"}  # Cursed Eyes is used when it is benched from the hand: nothing to move at setup


def _setup_bench_score(option: dict, options: list[dict], me: dict, hold_absol: bool) -> float:
    """Bench every Basic at setup (skip scores -1), except the Pokémon played as energy and, with
    `hold_absol`, Absol ex unless it is the only Pokémon that can join the Active."""
    if option["kind"] == "skip":
        return -1.0
    card = option["card"]
    if card in POKEMON_AS_ENERGY:
        return -2.0
    if hold_absol and card in HELD_AT_SETUP:
        others = [each for each in options if each["kind"] != "skip" and each["card"] not in POKEMON_AS_ENERGY | HELD_AT_SETUP]
        return 1.0 if not me["bench"] and not others else -1.5
    return 1.0


def _setup_active_score(name: str) -> float:
    """The least exposed Active: high HP, low value in hand (Eevee and Absol ex go to the Bench)."""
    definition = card_db()[name]
    return definition.hp - 10 * BASE_CARD_VALUES[name]


def _draw_count(position: Position, maximum: int) -> int:
    """Draw as many as allowed, but keep forward.KEEP_IN_DECK cards in the deck."""
    return max(0, min(maximum, position.me.deck_count - forward.KEEP_IN_DECK))
