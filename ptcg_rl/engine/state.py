"""Mutable game objects: cards, Pokémon in play, player zones."""

from __future__ import annotations

from dataclasses import dataclass, field

from .carddb import CardDef


@dataclass(eq=False)
class Card:
    """One physical card. Identity matters (eq=False): two Eevee are two objects."""

    uid: int
    defn: CardDef
    owner: int

    @property
    def name(self) -> str:
        return self.defn.name

    def __repr__(self) -> str:
        return f"<{self.name}#{self.uid}>"


@dataclass(eq=False)
class PokemonSlot:
    """A Pokémon in play: its evolution stack, attached energy and status."""

    stack: list[Card]  # [Basic, Stage 1, ...]; the top card is the current Pokémon
    turn_played: int  # game turn the Basic was put into play (0 = setup)
    energies: list[Card] = field(default_factory=list)
    damage: int = 0  # in HP; always a multiple of 10
    turn_evolved: int = -1
    # Special Conditions. Asleep / Confused / Paralyzed exclude each other.
    rotation: str | None = None
    poisoned: bool = False
    burned: bool = False
    # Turn number during which effects of attacks done to this Pokémon are prevented (Agility).
    protected_turn: int = -1

    @property
    def top(self) -> Card:
        return self.stack[-1]

    @property
    def defn(self) -> CardDef:
        return self.stack[-1].defn

    @property
    def name(self) -> str:
        return self.defn.name

    @property
    def owner(self) -> int:
        return self.stack[0].owner

    @property
    def hp_left(self) -> int:
        return self.defn.hp - self.damage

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

    def all_cards(self) -> list[Card]:
        return [*self.stack, *self.energies]

    def clear_conditions_and_effects(self) -> None:
        """When a Pokémon evolves or leaves the Active Spot."""
        self.rotation = None
        self.poisoned = False
        self.burned = False
        self.protected_turn = -1

    def __repr__(self) -> str:
        e = ",".join(c.name.split()[0] for c in self.energies)
        return f"<{self.name} {self.hp_left}/{self.defn.hp} [{e}]>"


@dataclass(eq=False)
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

    def in_play(self) -> list[PokemonSlot]:
        return ([self.active] if self.active else []) + list(self.bench)

    def has_pokemon_in_play(self) -> bool:
        return self.active is not None or bool(self.bench)
