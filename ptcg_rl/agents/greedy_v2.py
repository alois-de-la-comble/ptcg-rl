"""FROZEN: the second heuristic (greedy agent at commit 0692202), the reference opponent.
Never edit it: improve agents/greedy.py and ptcg_rl/heuristic instead.

Greedy heuristic agent (docs/heuristic.md, build step 3): plays the option with the best
position evaluation Φ after it, one decision at a time.

`option_scores` gives every option a score (the expected Φ after it). The turn planner will
replace these scores; behaviour cloning will learn from them.
"""

from __future__ import annotations

from collections import Counter

from ..engine.carddb import card_db
from ..engine.energy import POKEMON_AS_ENERGY
from ..heuristic_v2 import forward, planner, reply
from ..heuristic_v2.evaluation import BASE_CARD_VALUES, DEFAULT_WEIGHTS, evaluate_position
from ..heuristic_v2.position import Pokemon, Position, position_from_observation
from .base import Agent

# Attacks that ask for a target, by the prompt's first words: (card the attack is printed on, attack).
TARGETED_ATTACKS = {
    "Snap Tail": ("Espeon ex", "Snap Tail"),
    "Special Circuit": ("Rayquaza ex δ", "Special Circuit"),
    "Delta Mind": ("Lickitung δ", "Delta Mind"),
}
TIE_BREAK = 1e-6  # weight of the immediate Φ, so that it only separates options with the same end of turn
LOW_DECK_SIZE = 6  # draw effects stop short of leaving fewer cards than this in the deck
PLAY_ONLY_IF_STRICTLY_BETTER = {"Giant Stump"}  # it changes both Benches: kept unless it improves the end of turn
STRICTLY_BETTER = 1e-9


class GreedyAgentV2(Agent):
    name = "greedy_v2"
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
    def with_parameters(cls, parameters: dict[str, str]) -> "GreedyAgentV2":
        """Component weights (prizes, hand, board) are numbers; anything else is an evaluation setting."""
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
            hold_absol = self.settings.get("setup_absol", "0") == "0"
            return [_setup_bench_score(option, options, observation["me"], hold_absol) for option in options]
        if kind == "choose_count":
            target = _draw_count(position, max(int(option["label"]) for option in options))
            return [-abs(int(option["label"]) - target) for option in options]
        if kind == "promote" and self.settings.get("free_retreat_promote", "1") == "1":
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
        if kind == "main" and self.settings.get("stump_rule", "1") == "1":
            _keep_unless_strictly_better(options, ends, scores)
        return scores

    def end_of_turn_value(self, position: Position) -> float:
        """The value of a position reached by an option: the best end of turn the plan can reach
        from it (docs/heuristic.md, section 3), with `plan_depth` more actions."""
        depth = int(self.settings.get("plan_depth", "1"))
        if self.settings.get("reply", "0") == "1":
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
        if self.settings.get("end_of_turn", "1") == "0" or position.phase != "play" or position.current != position.viewer:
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
            return [(1.0, forward.play_basic(position, card))]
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
            return [(1.0, [forward.move_counters(position, owner, source_index, index)])]
        return None

    def _power(self, position: Position, prompt: str, option: dict) -> list[tuple[float, list[Position]]] | None:
        if option["kind"] == "use":
            power = prompt.removeprefix("Use ").removesuffix("?")
            outcomes = forward.power_outcomes(position, position.me, power)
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
            return [(1.0, destinations or [position])]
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


def _found(position: Position, card: str, prompt: str) -> Position:
    """A card found in the deck goes to the hand, the Bench (Call for Family) or Mew ex (Power Move)."""
    outcome = position.copy()
    side = outcome.me
    forward.take_from_deck(side, card)
    if prompt.startswith("Call for Family"):
        side.pokemon.append(Pokemon(card_db()[card], 0, [], False, outcome.turn, -1, False, [card]))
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
    """Draw as many as allowed, but keep LOW_DECK_SIZE cards in the deck."""
    return max(0, min(maximum, position.me.deck_count - LOW_DECK_SIZE))
