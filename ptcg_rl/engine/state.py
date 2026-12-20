"""Mutable game objects: cards, Pokémon in play, player zones."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Iterator

from .carddb import CardDef


@dataclass(eq=False, slots=True)
class Card:
    """One physical card. Identity matters (eq=False): two Eevee are two objects."""

    uid: int
    definition: CardDef
    owner: int
    name: str = field(init=False)  # copy of definition.name, the most read attribute of the engine
    # In a hand: True when the opponent saw it enter (search, card returned from play), False when drawn or taken as a prize.
    shown: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        self.name = self.definition.name

    def __repr__(self) -> str:
        return f"<{self.name}#{self.uid}>"


def first_of_each_name(cards: Iterable[Card]) -> Iterator[Card]:
    """The first card of each name, in order. Identical cards make a single option."""
    seen: set[str] = set()
    for card in cards:
        if card.name not in seen:
            seen.add(card.name)
            yield card


@dataclass(eq=False, slots=True)
class PokemonSlot:
    """A Pokémon in play: its evolution stack, attached energy and status."""

    stack: list[Card]  # [Basic, Stage 1, ...]; the top card is the current Pokémon
    turn_played: int  # game turn the Basic was put into play (0 = setup)
    energies: list[Card] = field(default_factory=list)
    damage: int = 0  # in HP; always a multiple of 10
    turn_evolved: int = -1
    # Special Conditions. Asleep / Confused / Paralyzed exclude each other (they rotate the card).
    rotation: str | None = None
    poisoned: bool = False
    burned: bool = False
    # Lasting effects (rules.PROTECTED, NO_RETREAT, NO_ATTACK…) -> the turn during which each applies.
    # They end when the Pokémon evolves or leaves the Active Spot.
    effects: dict[str, int] = field(default_factory=dict)
    attached: list[Card] = field(default_factory=list)  # Trainers, separate from Energy
    power_used_turn: int = -1  # the turn its activated Poké-Power was last used (once per turn)

    @property
    def definition(self) -> CardDef:
        """Definition of the top card of the stack, i.e. the current Pokémon."""
        return self.stack[-1].definition

    @property
    def name(self) -> str:
        return self.stack[-1].name

    @property
    def owner(self) -> int:
        return self.stack[0].owner

    @property
    def hp_left(self) -> int:
        return self.definition.hp - self.damage

    @property
    def counters(self) -> int:
        return self.damage // 10

    @property
    def is_evolved(self) -> bool:
        return len(self.stack) > 1

    @property
    def paralyzed(self) -> bool:
        return self.rotation == "paralyzed"

    @property
    def asleep(self) -> bool:
        return self.rotation == "asleep"

    @property
    def confused(self) -> bool:
        return self.rotation == "confused"

    def has_effect(self, effect: str, turn: int) -> bool:
        """Whether the lasting effect `effect` applies during `turn`."""
        return self.effects.get(effect, -1) == turn

    def effect_turn(self, effect: str) -> int:
        """The turn during which `effect` applies, -1 if it doesn't."""
        return self.effects.get(effect, -1)

    def all_cards(self) -> list[Card]:
        return [*self.stack, *self.energies, *self.attached]

    def clear_conditions_and_effects(self) -> None:
        """When a Pokémon evolves or leaves the Active Spot."""
        self.rotation = None
        self.poisoned = False
        self.burned = False
        if self.effects:
            self.effects.clear()

    def __repr__(self) -> str:
        energy_names = ",".join(energy.name.split()[0] for energy in self.energies)
        return f"<{self.name} {self.hp_left}/{self.definition.hp} [{energy_names}]>"


@dataclass(eq=False, slots=True)
class PlayerState:
    index: int
    deck: list[Card] = field(default_factory=list)  # deck[-1] is the top card
    hand: list[Card] = field(default_factory=list)
    prizes: list[Card] = field(default_factory=list)
    discard: list[Card] = field(default_factory=list)
    active: PokemonSlot | None = None
    bench: list[PokemonSlot] = field(default_factory=list)
    supporter_zone: list[Card] = field(default_factory=list)  # Supporter played this turn
    # Once-per-turn flags, reset at the start of the player's turn.
    energy_attached: bool = False
    supporter_played: bool = False
    stadium_played: bool = False
    retreated: bool = False
    powers_locked_turn: int = -1  # Shield Beam: can't use Poké-Powers during this turn
    mulligans: int = 0
    # Once the player has looked through their deck, they know its contents, hence their prizes by subtraction.
    has_searched_deck: bool = False
    deck_top: list[Card] = field(default_factory=list)  # known to this player, next draw first

    def in_play(self) -> list[PokemonSlot]:
        """Active first, then the Bench in order."""
        if self.active is None:
            return list(self.bench)
        return [self.active, *self.bench]

    def has_pokemon_in_play(self) -> bool:
        return self.active is not None or bool(self.bench)
