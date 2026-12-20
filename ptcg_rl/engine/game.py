"""Game engine: setup, turn structure, attacks, Knock Outs, Pokémon Checkup.

The whole game runs as one Python generator. Whenever a player must choose, the
generator yields a Decision; `Game.step(index)` sends back the chosen Option and runs
until the next Decision. `Game.pending` is the Decision currently waiting.

Card effects (cards/) ask their own questions with `yield from game.<helper>(...)`,
using the helpers of the "choices" section below.

The core names no card: what a card changes in the rules goes through the hooks of registry.py,
registered by its set's file in cards/.

Rules: 2007 format (after Diamond & Pearl). See PLAN.md and docs/rulings.md.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from types import GeneratorType
from typing import Callable, Iterable

from . import registry, rules
from .carddb import AttackDef, CardDef, card_db
from .decisions import Decision, Option
from .decks import Deck, load_deck
from .energy import attack_damage_bonus, can_attach_as_energy, can_pay, card_energy_units, slot_energy_units
from .rules import BENCH_SIZE, NO_ATTACK, NO_RETREAT, PROTECTED
from .state import Card, PlayerState, PokemonSlot, first_of_each_name

HAND_SIZE = 7
PRIZES = 6

# Pokémon in play, each with its (owner, position) as `Game.position` returns it.
PokemonWithPositions = list[tuple[PokemonSlot, tuple[int, int]]]


class GameOver(Exception):
    def __init__(self, winner: int | None, reason: str):
        super().__init__(reason)
        self.winner = winner
        self.reason = reason


class IllegalAction(Exception):
    pass


def _run_effect(result):
    """Card effects may be generator functions or plain functions; delegate to generators."""
    if isinstance(result, GeneratorType):
        return (yield from result)
    return result


@dataclass
class AttackContext:
    """Everything an attack effect needs; passed to the functions registered with @attack."""

    game: "Game"
    player: PlayerState  # the attacking player
    opponent: PlayerState
    attacker: PokemonSlot
    defender: PokemonSlot
    attack: AttackDef
    source: CardDef  # card the attack is printed on (differs from attacker when Mew ex copies it)

    def damage(self, target: PokemonSlot, amount: int, *, ignore_resistance=False, ignore_effects=False) -> int:
        return self.game.attack_damage(self.attacker, target, amount, ignore_resistance=ignore_resistance, ignore_effects=ignore_effects)

    def place_counters(self, target: PokemonSlot, count: int) -> None:
        """Damage counters placed by an attack effect (no Weakness/Resistance, but prevented by Agility)."""
        if self.game.is_protected(target):
            self.game.log_message(f"  effects on {target.name} are prevented")
            return
        target.damage += 10 * count
        self.game.log_message(f"  {count} damage counter(s) on {target.name}")


class Game:
    def __init__(
        self,
        decks: tuple[Deck, Deck] | None = None,
        seed: int = 0,
        *,
        auto_resolve: bool = True,
        keep_log: bool = True,
        max_turns: int = 200,
        start: bool = True,
    ):
        """`decks`: the deck of seat 0, then of seat 1 (the Absolutions mirror by default).
        `start=False` builds the players and their decks without running setup (tests call `begin` later)."""
        self.decks: tuple[Deck, Deck] = decks or (load_deck(), load_deck())
        self.seed = seed
        self.rng = random.Random(seed)
        definitions = card_db()
        self.players: list[PlayerState] = []
        next_uid = 0
        for player_index, deck in enumerate(self.decks):
            player = PlayerState(player_index)
            for name in deck.cards:
                player.deck.append(Card(next_uid, definitions[name], player_index))
                next_uid += 1
            self.players.append(player)
        self.turn = 0
        self.turn_ending = False  # public timing of a forced promotion after an attack vs a mid-turn effect
        self.current = 0
        self.first_player: int | None = None
        self.stadium: Card | None = None
        self.limbo: list[Card] = []  # cards being played, while their effect resolves
        self.phase = "setup"
        self.winner: int | None = None
        self.end_reason: str | None = None
        self.auto_resolve = auto_resolve
        self.keep_log = keep_log
        self.log: list[str] = []
        # Uids of the Basic cards of the Pokémon Knocked Out, in order: for display, kept with the log.
        self.knocked_out: list[int] = []
        self.max_turns = max_turns
        self.history: list[int] = []
        self.pending: Decision | None = None
        self._generator = None
        if start:
            self._start(self._until_game_over(self._setup_then_play()))

    # ------------------------------------------------------------------ driving

    @property
    def done(self) -> bool:
        return self.phase == "over"

    def step(self, index: int) -> None:
        """Answer the pending decision with the option at `index`, then run until the next decision."""
        if self.pending is None:
            raise IllegalAction("no decision pending")
        if not 0 <= index < len(self.pending.options):
            raise IllegalAction(f"option {index} out of range ({len(self.pending.options)})")
        option = self.pending.options[index]
        self.history.append(index)
        self.pending = None
        self._advance(option)

    def clone(self) -> "Game":
        """Deterministic copy: replays the same seed and choices."""
        copy = Game(self.decks, self.seed, auto_resolve=self.auto_resolve, keep_log=False, max_turns=self.max_turns)
        for index in self.history:
            copy.step(index)
        return copy

    def begin(self, turn: int, current: int, *, draw: bool = False) -> None:
        """Start play from a hand-built position (tests). A player without prizes gets 6 from the top of the deck."""
        for player in self.players:
            if not player.prizes:
                player.prizes = [player.deck.pop() for _ in range(PRIZES)]
        self.phase = "play"
        self.first_player = 0 if self.first_player is None else self.first_player
        self.turn = turn - 1
        self.current = current
        self._start(self._until_game_over(self._turn_loop(draw_first=draw)))

    def _start(self, generator) -> None:
        self._generator = generator
        self._advance(None)

    def _advance(self, answer: Option | None) -> None:
        """Send `answer` to the game generator; stop at the next decision that needs a player."""
        try:
            while True:
                decision = self._generator.send(answer)
                if self.auto_resolve and len(decision.options) == 1:
                    answer = decision.options[0]
                    continue
                self.pending = decision
                return
        except StopIteration:
            self.pending = None

    def _until_game_over(self, phases):
        try:
            yield from phases
        except GameOver as game_over:
            self._finish(game_over)

    def _setup_then_play(self):
        yield from self._setup()
        yield from self._turn_loop(draw_first=True)

    def _finish(self, game_over: GameOver) -> None:
        self.phase = "over"
        self.winner = game_over.winner
        self.end_reason = game_over.reason
        outcome = "draw" if game_over.winner is None else f"P{game_over.winner} wins"
        self.log_message(f"=== Game over: {outcome} ({game_over.reason}) ===")

    # ------------------------------------------------------------------ small helpers

    def log_message(self, message: str) -> None:
        if self.keep_log:
            self.log.append(message)

    @property
    def current_player(self) -> PlayerState:
        return self.players[self.current]

    def opponent(self, player: PlayerState | int) -> PlayerState:
        index = player if isinstance(player, int) else player.index
        return self.players[1 - index]

    def flip(self, reason: str = "") -> bool:
        heads = self.rng.random() < 0.5
        self.log_message(f"  coin flip{' (' + reason + ')' if reason else ''}: {'heads' if heads else 'tails'}")
        return heads

    def shuffle(self, player: PlayerState) -> None:
        player.deck_top.clear()
        self.rng.shuffle(player.deck)

    def draw(self, player: PlayerState, count: int) -> int:
        """Draw up to `count` cards (fewer if the deck runs out); returns how many were drawn."""
        drawn = 0
        for _ in range(count):
            if not player.deck:
                break
            card = player.deck.pop()
            if player.deck_top:
                player.deck_top.pop(0)
            card.shown = False
            player.hand.append(card)
            drawn += 1
        if drawn:
            self.log_message(f"  P{player.index} draws {drawn}")
        return drawn

    @staticmethod
    def add_to_hand(player: PlayerState, cards: Iterable[Card]) -> None:
        """Put cards into the hand in plain sight (found by a search, returned from play): the opponent knows them."""
        for card in cards:
            card.shown = True
            player.hand.append(card)

    def bench_limit(self) -> int:
        return rules.bench_limit(None if self.stadium is None else self.stadium.name)

    def position(self, slot: PokemonSlot) -> tuple[int, int]:
        """(owner, position) of a Pokémon in play: position 0 = Active, i+1 = Bench i."""
        owner = self.players[slot.owner]
        if slot is owner.active:
            return (owner.index, 0)
        return (owner.index, owner.bench.index(slot) + 1)

    @staticmethod
    def take_card(zone: list[Card], name: str) -> Card:
        """Remove and return the first card called `name` from `zone`."""
        for index, card in enumerate(zone):
            if card.name == name:
                return zone.pop(index)
        raise IllegalAction(f"{name} not found")

    def remove_slot(self, slot: PokemonSlot) -> None:
        owner = self.players[slot.owner]
        if slot is owner.active:
            owner.active = None
        else:
            owner.bench.remove(slot)

    def discard_slot(self, slot: PokemonSlot) -> None:
        self.remove_slot(slot)
        self.players[slot.owner].discard.extend(slot.all_cards())

    def switch(self, player: PlayerState, new_active: PokemonSlot) -> None:
        """Swap the Active Pokémon (if any) with `new_active`, a Benched Pokémon."""
        old_active = player.active
        bench_index = player.bench.index(new_active)
        if old_active is not None:
            old_active.clear_conditions_and_effects()
            player.bench[bench_index] = old_active
        else:
            player.bench.pop(bench_index)
        player.active = new_active
        self.log_message(f"  P{player.index}: {new_active.name} becomes Active")

    def can_use_power(self, player: PlayerState, slot: PokemonSlot) -> bool:
        return player.powers_locked_turn != self.turn and slot.rotation is None and not slot.poisoned and not slot.burned

    def is_protected(self, target: PokemonSlot, ignore_effects: bool = False) -> bool:
        return not ignore_effects and target.has_effect(PROTECTED, self.turn)

    def until_next_turn(self, slot: PokemonSlot, effect: str) -> None:
        """A lasting effect on `slot` during the opponent's next turn (rules.PROTECTED, NO_RETREAT, NO_ATTACK)."""
        slot.effects[effect] = self.turn + 1

    def can_evolve(self, slot: PokemonSlot) -> bool:
        """Whether `slot` may evolve now, by ordinary evolution: not during either player's
        first turn, nor the turn it was put into play or last evolved."""
        return self.turn > 2 and slot.turn_played < self.turn and slot.turn_evolved < self.turn

    # ------------------------------------------------------------------ choices (generators: use with `yield from`)

    def ask(self, player: int, kind: str, options: list[Option], prompt: str = "", *, source: str | None = None, subject=None, actor=None, private=False):
        """Yield a Decision and return the chosen Option."""
        if not options:
            raise RuntimeError(f"decision {kind} without options")
        choice = yield Decision(player, kind, prompt, tuple(options), source, subject, actor, private)
        return choice

    def choose_card(
        self, player: int, cards: list[Card], prompt: str, *, allow_none=False, none_label="None", kind="choose_card", source=None, subject=None, private=False
    ):
        """Pick one card among `cards`; identical cards are one option. Returns the Card or None."""
        options = [Option("card", card.name, card.name, value=card) for card in first_of_each_name(cards)]
        if allow_none or not options:
            options.append(Option("skip", none_label))
        choice = yield from self.ask(player, kind, options, prompt, source=source, subject=subject, private=private)
        return choice.value

    def choose_slot(
        self, player: int, slots: list[PokemonSlot], prompt: str, *, allow_none=False, none_label="Skip", kind="choose_target", source=None, subject=None
    ):
        """Pick one Pokémon in play among `slots`. Returns the PokemonSlot or None."""
        options = []
        for slot in slots:
            owner, position = self.position(slot)
            where = "Active" if position == 0 else f"Bench {position}"
            options.append(Option("target", f"{slot.name} (P{owner} {where})", slot.name, (owner, position), slot))
        if allow_none:
            options.append(Option("skip", none_label))
        choice = yield from self.ask(player, kind, options, prompt, source=source, subject=subject)
        return choice.value

    def choose_count(self, player: int, maximum: int, prompt: str, minimum: int = 0, *, source: str | None = None):
        options = [Option("count", str(count), value=count) for count in range(minimum, maximum + 1)]
        choice = yield from self.ask(player, "choose_count", options, prompt, source=source)
        return choice.value

    def ask_use_power(self, player: int, power_name: str, slot: PokemonSlot):
        """Ask whether to use the optional Poké-Power of `slot`. Returns True to use it."""
        options = [Option("use", f"Use {power_name}"), Option("skip", f"Don't use {power_name}")]
        choice = yield from self.ask(player, "use_power", options, f"Use {power_name}?", source=power_name, actor=self.position(slot))
        return choice.kind == "use"

    def search_deck(self, player: PlayerState, matches: Callable[[Card], bool], up_to: int, prompt: str, *, source: str | None = None):
        """Search the deck for up to `up_to` cards matching `matches` (may fail to find), then shuffle."""
        player.deck_top.clear()
        player.has_searched_deck = True
        found: list[Card] = []
        for _ in range(up_to):
            candidates = [card for card in player.deck if matches(card)]
            card = yield from self.choose_card(player.index, candidates, prompt, allow_none=True, none_label="Stop searching", kind="search", source=source)
            if card is None:
                break
            player.deck.remove(card)
            found.append(card)
            self.limbo.append(card)
        for card in found:
            self.limbo.remove(card)
        self.shuffle(player)
        if found:
            self.log_message(f"  P{player.index} finds {', '.join(card.name for card in found)}")
        return found

    def choose_discard(self, player: PlayerState, candidates: list[Card], source: str, *, optional=False, subject=None):
        """One card in a public discard pile. Preserve the zone in the observation."""
        options = [Option("card", card.name, card.name, value=("discard", card.name)) for card in first_of_each_name(candidates)]
        if optional:
            options.append(Option("skip", "Stop"))
        choice = yield from self.ask(player.index, "choose_card", options, f"{source}: choose from discard", source=source, subject=subject)
        return None if choice.card is None else self.take_card(player.discard, choice.card)

    def discard_from_hand(self, player: PlayerState, prompt: str = "Discard a card from your hand", *, source: str | None = None):
        card = yield from self.choose_card(player.index, list(player.hand), prompt, kind="discard", source=source)
        player.hand.remove(card)
        player.discard.append(card)
        self.log_message(f"  P{player.index} discards {card.name}")
        return card

    def discard_attached_energy(self, player: PlayerState, slot: PokemonSlot, candidates: list[Card], prompt: str, *, source: str | None = None):
        """The player discards one of the `candidates` attached to `slot`. Returns the discarded card."""
        energy = yield from self.choose_card(player.index, candidates, prompt, kind="discard_energy", source=source, subject=self.position(slot))
        slot.energies.remove(energy)
        player.discard.append(energy)
        return energy

    def promote_new_active(self, player: PlayerState):
        """The player chooses a Benched Pokémon to become their new Active Pokémon."""
        new_active = yield from self.choose_slot(player.index, list(player.bench), "Choose your new Active Pokémon", kind="promote")
        self.switch(player, new_active)

    # ------------------------------------------------------------------ actions on Pokémon

    def put_on_bench(self, player: PlayerState, card: Card, *, from_hand: bool):
        slot = PokemonSlot([card], turn_played=self.turn)
        player.bench.append(slot)
        self.log_message(f"  P{player.index} benches {card.name}")
        power = registry.ON_BENCH_FROM_HAND.get(card.name)
        if from_hand and power and self.can_use_power(player, slot):
            yield from _run_effect(power(self, player, slot))
        return slot

    def evolve(self, player: PlayerState, card: Card, slot: PokemonSlot, *, from_hand: bool = True):
        self.log_message(f"  P{player.index} evolves {slot.name} into {card.name}")
        slot.stack.append(card)
        slot.turn_evolved = self.turn
        slot.power_used_turn = -1  # an evolved Pokémon is a new Pokémon: it may use its own Poké-Power
        slot.clear_conditions_and_effects()
        power = registry.ON_EVOLVE_FROM_HAND.get(card.name)
        if from_hand and power and self.can_use_power(player, slot):
            yield from _run_effect(power(self, player, slot))

    def attach_energy(self, player: PlayerState, card: Card, slot: PokemonSlot):
        """Attach `card` from the hand to `slot` as Energy."""
        effect = registry.ON_ATTACH_FROM_HAND.get(card.name)
        if effect is not None:
            self.limbo.append(card)
            yield from _run_effect(effect(self, player, card, slot))
            self.limbo.remove(card)
        slot.energies.append(card)
        self.log_message(f"  P{player.index} attaches {card.name} to {slot.name}")

    def attack_damage(self, attacker: PokemonSlot, target: PokemonSlot, amount: int, *, ignore_resistance=False, ignore_effects=False) -> int:
        """Damage done by an attack. Weakness and Resistance only apply to the Active Pokémon."""
        if amount <= 0:
            return 0
        if self.is_protected(target, ignore_effects):
            self.log_message(f"  effects on {target.name} are prevented")
            return 0
        owner = self.players[target.owner]
        if target is owner.active:
            amount += attack_damage_bonus(attacker.definition, [card.name for card in (*attacker.energies, *attacker.attached)])
            attacker_type = attacker.definition.type
            if target.definition.weakness == attacker_type:
                amount *= 2
            if not ignore_resistance and target.definition.resistance == attacker_type:
                amount -= target.definition.resistance_value
        amount = max(0, amount)
        target.damage += amount
        self.log_message(f"  {amount} damage to {target.name} ({target.hp_left}/{target.definition.hp} HP left)")
        return amount

    # ------------------------------------------------------------------ setup

    def _setup(self):
        for player in self.players:
            self.shuffle(player)
            self.draw(player, HAND_SIZE)
        for player in self.players:
            while not any(card.definition.is_basic_pokemon for card in player.hand):
                player.mulligans += 1
                self.log_message(f"P{player.index} mulligans")
                player.deck.extend(player.hand)
                player.hand.clear()
                self.shuffle(player)
                self.draw(player, HAND_SIZE)
        for player in self.players:
            opponent_mulligans = self.opponent(player).mulligans
            if opponent_mulligans:
                extra = yield from self.choose_count(
                    player.index, opponent_mulligans, f"Opponent mulliganed {opponent_mulligans} time(s): draw how many extra cards?"
                )
                self.draw(player, extra)
        for player in self.players:
            yield from self._place_starting_pokemon(player)
        for player in self.players:
            player.prizes = [player.deck.pop() for _ in range(PRIZES)]
        self.first_player = 0 if self.rng.random() < 0.5 else 1
        self.current = self.first_player
        self.phase = "play"
        self.log_message(f"P{self.first_player} goes first")

    def _place_starting_pokemon(self, player: PlayerState):
        """Choose the Active Pokémon, then any number of Benched Basic Pokémon."""

        def basics_in_hand():
            return [card for card in player.hand if card.definition.is_basic_pokemon]

        card = yield from self.choose_card(player.index, basics_in_hand(), "Choose your Active Pokémon", kind="setup_active")
        player.hand.remove(card)
        player.active = PokemonSlot([card], turn_played=0)
        while len(player.bench) < BENCH_SIZE:
            basics = basics_in_hand()
            if not basics:
                break
            card = yield from self.choose_card(player.index, basics, "Put a Basic Pokémon on your Bench", allow_none=True, none_label="Done", kind="setup_bench")
            if card is None:
                break
            player.hand.remove(card)
            player.bench.append(PokemonSlot([card], turn_played=0))

    # ------------------------------------------------------------------ turn structure

    def _turn_loop(self, draw_first: bool):
        draw = draw_first
        while True:
            yield from self._take_turn(draw)
            draw = True

    def _take_turn(self, draw: bool):
        self.turn += 1
        player = self.current_player
        if self.turn > self.max_turns:
            raise GameOver(None, "turn limit")
        player.energy_attached = player.supporter_played = player.stadium_played = player.retreated = False
        self.log_message(f"--- Turn {self.turn}: P{player.index} ---")
        if draw:
            if not player.deck:
                raise GameOver(1 - player.index, "deck out")
            self.draw(player, 1)
        while True:
            option = yield from self.ask(player.index, "main", self.main_options(player), "Choose an action")
            self.turn_ending = option.kind in ("end_turn", "attack")
            if option.kind == "end_turn":
                self.log_message(f"  P{player.index} ends the turn")
                break
            if option.kind == "attack":
                yield from self._do_attack(player, *option.value)
                break
            yield from getattr(self, f"_do_{option.kind}")(player, option)
            yield from self._check_knock_outs()
        if registry.END_OF_TURN:
            yield from self._end_of_turn_effects(player)
        player.discard.extend(player.supporter_zone)
        player.supporter_zone.clear()
        yield from self._checkup()
        self.turn_ending = False
        self.current = 1 - self.current

    def _end_of_turn_effects(self, player: PlayerState):
        """The END_OF_TURN hooks of the cards attached to the Pokémon in play, the current player's first."""
        for each_player in (player, self.opponent(player)):
            for slot in each_player.in_play():
                for card in [*slot.energies, *slot.attached]:
                    effect = registry.END_OF_TURN.get(card.name)
                    if effect is not None:
                        yield from _run_effect(effect(self, slot, card))
        yield from self._check_knock_outs()

    def main_options(self, player: PlayerState) -> list[Option]:
        """Every legal main-phase action: cards from the hand, then Poké-Powers, retreat, attacks, end turn."""
        in_play = self.in_play_with_positions(player)
        bench_has_room = len(player.bench) < self.bench_limit()
        options: list[Option] = []
        for card in first_of_each_name(player.hand):
            options.extend(self._hand_card_options(player, card, in_play, bench_has_room))
        if registry.POWERS:
            options.extend(self._power_options(player, in_play))
        options.extend(self._active_pokemon_options(player, in_play))
        options.append(Option("end_turn", "End turn"))
        return options

    @staticmethod
    def in_play_with_positions(player: PlayerState) -> PokemonWithPositions:
        """`player`'s Pokémon in play, Active first, with their positions (computed once, not searched per option)."""
        in_play = [(slot, (player.index, bench_index + 1)) for bench_index, slot in enumerate(player.bench)]
        if player.active is not None:
            in_play.insert(0, (player.active, (player.index, 0)))
        return in_play

    def _hand_card_options(self, player: PlayerState, card: Card, in_play: PokemonWithPositions, bench_has_room: bool) -> list[Option]:
        card_def = card.definition
        name = card_def.name
        options: list[Option] = []
        if bench_has_room and card_def.is_basic_pokemon:
            options.append(Option("play_basic", f"Bench {name}", name))
        if card_def.is_evolution:
            for slot, position in in_play:
                if slot.name == card_def.evolves_from and self.can_evolve(slot):
                    options.append(Option("evolve", f"Evolve {slot.name} into {name}", name, position, slot))
        if not player.energy_attached and can_attach_as_energy(card_def):
            can_attach = registry.CAN_ATTACH.get(name)
            for slot, position in in_play:
                if can_attach is None or can_attach(slot):
                    options.append(Option("attach", f"Attach {name} to {slot.name}", name, position, slot))
        if card_def.is_trainer and self._can_play_trainer(player, card):
            options.append(Option("play_trainer", f"Play {name}", name))
        return options

    def _can_play_trainer(self, player: PlayerState, card: Card) -> bool:
        card_def = card.definition
        if self.turn == 1:  # the first player can't play Trainers on the first turn of the game
            return False
        if card_def.is_supporter and player.supporter_played:
            return False
        if card_def.is_stadium and (player.stadium_played or (self.stadium is not None and self.stadium.name == card_def.name)):
            return False
        return registry.TRAINERS[card_def.name].playable(self, player, card)

    def _power_options(self, player: PlayerState, in_play: PokemonWithPositions) -> list[Option]:
        """The activated Poké-Powers `player` may use now, one option per Pokémon."""
        options: list[Option] = []
        for slot, position in in_play:
            effect = registry.POWERS.get(slot.name)
            if (
                effect is not None
                and slot.power_used_turn != self.turn
                and self.can_use_power(player, slot)
                and effect.usable(self, player, slot)
            ):
                options.append(Option("use_power", f"Use {slot.definition.power} ({slot.name})", slot.name, position, slot))
        return options

    def _active_pokemon_options(self, player: PlayerState, in_play: PokemonWithPositions) -> list[Option]:
        active = player.active
        if active is None or active.rotation in ("asleep", "paralyzed"):
            return []
        options: list[Option] = []
        energy_units = slot_energy_units(active)
        if player.bench and not player.retreated and len(energy_units) >= active.definition.retreat:
            if not active.has_effect(NO_RETREAT, self.turn) and not any(c.name in registry.BLOCKS_RETREAT for c in active.energies):
                for slot, position in in_play[1:]:  # the Bench
                    options.append(Option("retreat", f"Retreat {active.name} for {slot.name}", slot.name, position, slot))
        if active.effects and active.has_effect(NO_ATTACK, self.turn):
            return options
        for source, attack in self.available_attacks(active):
            if can_pay(energy_units, self.attack_cost(player, active, source, attack)):
                label = attack.name if source is active.definition else f"{attack.name} (from {source.name})"
                options.append(Option("attack", label, source.name, value=(source, attack)))
        return options

    def available_attacks(self, slot: PokemonSlot) -> list[tuple[CardDef, AttackDef]]:
        """(card the attack is printed on, attack) pairs this Pokémon may use, ignoring energy."""
        own = slot.definition
        if own.body is None:  # the usual case, without building the generator below
            return [(own, attack) for attack in own.attacks]
        in_play = (pokemon.definition for player in self.players for pokemon in player.in_play())
        return [(source, attack) for source in rules.attack_sources(own, in_play) for attack in source.attacks]

    def attack_cost(self, player: PlayerState, slot: PokemonSlot, source: CardDef, attack: AttackDef) -> list[str]:
        """Energy cost after the attacker's cost-changing Poké-Body (rules.attack_cost)."""
        if slot.definition.body is None:  # the usual case, without building the generator below
            return list(attack.cost)
        opponent = self.opponent(player)
        opponent_pokemon = (pokemon.definition for pokemon in opponent.in_play())
        return rules.attack_cost(slot.definition, source, attack, len(player.prizes), len(opponent.prizes), opponent_pokemon)

    # ------------------------------------------------------------------ main-phase actions (dispatched on Option.kind)

    def _do_play_basic(self, player: PlayerState, option: Option):
        card = self.take_card(player.hand, option.card)
        yield from self.put_on_bench(player, card, from_hand=True)

    def _do_evolve(self, player: PlayerState, option: Option):
        card = self.take_card(player.hand, option.card)
        yield from self.evolve(player, card, option.value, from_hand=True)

    def _do_attach(self, player: PlayerState, option: Option):
        card = self.take_card(player.hand, option.card)
        player.energy_attached = True
        yield from self.attach_energy(player, card, option.value)

    def _do_play_trainer(self, player: PlayerState, option: Option):
        card = self.take_card(player.hand, option.card)
        card_def = card.definition
        effect = registry.TRAINERS[card_def.name]
        self.log_message(f"  P{player.index} plays {card_def.name}")
        if card_def.is_supporter:
            player.supporter_played = True
            player.supporter_zone.append(card)
            yield from _run_effect(effect.play(self, player, card))
        elif card_def.is_stadium:
            player.stadium_played = True
            if self.stadium is not None:
                self.players[self.stadium.owner].discard.append(self.stadium)
            self.stadium = card
            yield from _run_effect(effect.play(self, player, card))
        else:
            self.limbo.append(card)
            yield from _run_effect(effect.play(self, player, card))
            if card in self.limbo:  # an attached Trainer has already left limbo
                self.limbo.remove(card)
                player.discard.append(card)

    def _do_use_power(self, player: PlayerState, option: Option):
        slot = option.value
        slot.power_used_turn = self.turn
        self.log_message(f"  P{player.index}'s {slot.name} uses {slot.definition.power}")
        yield from _run_effect(registry.POWERS[slot.name].use(self, player, slot))

    def _do_retreat(self, player: PlayerState, option: Option):
        active = player.active
        player.retreated = True
        paid, cost = 0, active.definition.retreat
        while paid < cost:
            energy = yield from self.discard_attached_energy(
                player, active, list(active.energies), f"Retreat: discard Energy ({paid}/{cost} paid)"
            )
            paid += len(card_energy_units(energy, active))
        self.log_message(f"  P{player.index} retreats {active.name}")
        self.switch(player, option.value)

    def _do_attack(self, player: PlayerState, source: CardDef, attack: AttackDef):
        attacker = player.active
        opponent = self.opponent(player)
        copied = "" if source is attacker.definition else f" (copied from {source.name})"
        self.log_message(f"  P{player.index}'s {attacker.name} uses {attack.name}{copied}")
        if attacker.confused and not self.flip("Confusion"):
            attacker.damage += 30
            self.log_message(f"  {attacker.name} hurts itself (30)")
        else:
            attack_context = AttackContext(self, player, opponent, attacker, opponent.active, attack, source)
            effect = registry.ATTACKS.get((source.name, attack.name))
            if effect is None:
                attack_context.damage(attack_context.defender, attack.damage)
            else:
                yield from _run_effect(effect(attack_context))
        yield from self._check_knock_outs()

    # ------------------------------------------------------------------ Knock Outs, checkup, winning

    def _check_knock_outs(self):
        knocked_out = [slot for player in self.players for slot in player.in_play() if slot.damage >= slot.definition.hp]
        for slot in knocked_out:
            taker = self.players[1 - slot.owner]
            prize_count = min(slot.definition.prize_value, len(taker.prizes))
            self.log_message(f"  {slot.name} (P{slot.owner}) is Knocked Out; P{taker.index} takes {prize_count} prize(s)")
            if self.keep_log:
                self.knocked_out.append(slot.stack[0].uid)
            self.discard_slot(slot)
            for _ in range(prize_count):
                prize = taker.prizes.pop()
                prize.shown = False
                taker.hand.append(prize)
        self._check_win()
        for player in (self.players[1 - self.current], self.current_player):  # the opponent promotes first
            if player.active is None and player.bench:
                yield from self.promote_new_active(player)

    def _check_win(self) -> None:
        if self.phase != "play":
            return
        if all(player.prizes and player.has_pokemon_in_play() for player in self.players):
            return  # the usual case: nobody has won
        conditions_met = [0, 0]
        for player in self.players:
            if not player.prizes:
                conditions_met[player.index] += 1
            if not self.opponent(player).has_pokemon_in_play():
                conditions_met[player.index] += 1
        if conditions_met[0] == conditions_met[1] == 0:
            return
        if conditions_met[0] == conditions_met[1]:
            raise GameOver(None, "simultaneous win (Sudden Death not simulated)")
        winner = 0 if conditions_met[0] > conditions_met[1] else 1
        reason = "all prizes taken" if not self.players[winner].prizes else "no Pokémon left"
        raise GameOver(winner, reason)

    def _checkup(self):
        for player in (self.current_player, self.opponent(self.current_player)):
            active = player.active
            if active is None:
                continue
            if active.poisoned:
                active.damage += 10
            if active.burned and not self.flip("Burn"):
                active.damage += 20
            if active.asleep and self.flip("Asleep"):
                active.rotation = None
            if active.paralyzed and player.index == self.current:  # Paralysis ends after its owner's turn
                active.rotation = None
        yield from self._check_knock_outs()
