"""The heuristic's model of a position, built from an observation only (never from the game).

It is deliberately light: the planner will copy and modify it to try plans, so it holds card
names and definitions, not engine objects.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, fields, replace
from functools import cache, cached_property
from typing import TYPE_CHECKING

from ..engine import rules
from ..engine.carddb import CardDef, card_db
from ..engine.energy import can_attach_as_energy, energy_units_from_names
from ..engine.registry import CAN_ATTACH

if TYPE_CHECKING:
    from ..decks import DeckProfile

FIRST_TURNS = 2  # nobody evolves during their own first turn: game turns 1 and 2
BENCH_SIZE = rules.BENCH_SIZE


@cache  # asked tens of millions of times, about a few dozen names
def is_attachable_energy(name: str) -> bool:
    return can_attach_as_energy(card_db()[name])


def can_attach_to(name: str, pokemon: Pokemon) -> bool:
    """Whether the energy card `name` can go on `pokemon` (the engine's CAN_ATTACH hook: Holon's Castform
    only on a Pokémon with energy). The hook reads the Pokémon's `energies`, which a heuristic Pokémon has too."""
    can_attach = CAN_ATTACH.get(name)
    return can_attach is None or can_attach(pokemon)


@dataclass
class Pokemon:
    definition: CardDef  # the current Pokémon (top of the stack)
    damage: int
    energies: list[str]
    is_active: bool
    turn_played: int
    turn_evolved: int
    protected: bool  # Agility: attacks can't affect it until the end of the opponent's next turn
    stack: list[str] = field(default_factory=list)  # [Basic, evolution]: the cards it returns to a hand
    condition: str | None = None  # "asleep", "paralyzed" or "confused" (the rotation of the card)

    @classmethod
    def new_in_play(cls, name: str, turn: int) -> Pokemon:
        """A Basic put into play on `turn` (from the hand or the deck): no damage, no energy."""
        return cls(card_db()[name], 0, [], False, turn, -1, False, [name])

    @property
    def name(self) -> str:
        return self.definition.name

    @property
    def hp_left(self) -> int:
        return self.definition.hp - self.damage

    @cached_property
    def energy_units(self) -> list[frozenset[str]]:
        return energy_units_from_names(self.energies)

    def evolved_into(self, evolution: CardDef) -> Pokemon:
        """The same Pokémon after evolving: damage and energy stay."""
        return replace(self, definition=evolution, stack=[*self.stack, evolution.name], energies=list(self.energies))

    # The copies call the constructor rather than dataclasses.replace, about twice as fast (the
    # planner copies millions of times). Like replace, they start without the cached properties.
    def copy(self) -> Pokemon:
        return Pokemon(
            self.definition, self.damage, list(self.energies), self.is_active, self.turn_played,
            self.turn_evolved, self.protected, list(self.stack), self.condition,
        )


@dataclass
class Side:
    """One player's side, as the viewer knows it."""

    index: int
    is_viewer: bool
    pokemon: list[Pokemon]  # the Active first (when there is one), then the Bench
    known_hand: list[str]  # the whole hand for the viewer; the cards seen entering it for the opponent
    hand_count: int
    unseen: Counter  # cards the viewer can't locate (see observe)
    prize_cards: Counter | None  # the viewer's prizes once their deck was searched; None otherwise
    deck_count: int
    prizes_left: int
    discard: list[str]
    supporter_zone: list[str]
    energy_attached: bool
    supporter_played: bool
    stadium_played: bool
    retreated: bool
    powers_locked: bool
    profile: DeckProfile
    # Unknown cards that entered the hand after the player's last turn ended (Evolutionary Swirl's
    # draws). What the player did last turn says nothing about them (see unknown_cards_that_may_match).
    unknown_cards_drawn_since_their_turn: int = 0

    @property
    def active(self) -> Pokemon | None:
        if self.pokemon and self.pokemon[0].is_active:
            return self.pokemon[0]
        return None

    @property
    def bench(self) -> list[Pokemon]:
        return self.pokemon[1:] if self.active is not None else self.pokemon

    @property
    def can_retreat(self) -> bool:
        """Whether the Active can pay its retreat into a Benched Pokémon. The one retreat per turn
        (`retreated`) is left to the caller: the opponent's reply plays a turn of theirs still to come."""
        active = self.active
        return (
            active is not None
            and bool(self.bench)
            and active.condition not in ("asleep", "paralyzed")
            and len(active.energy_units) >= active.definition.retreat
        )

    @property
    def unknown_hand_count(self) -> int:
        return self.hand_count - len(self.known_hand)

    @cached_property
    def deck_pool(self) -> Counter:
        """Cards that can still be found in the deck: the unseen cards, minus the prizes when known.
        For the opponent it also holds their unknown hand cards (the viewer can't tell them apart)."""
        if self.prize_cards is None:
            return self.unseen
        return self.unseen - self.prize_cards

    def copy(self) -> Side:
        return Side(
            self.index, self.is_viewer, [pokemon.copy() for pokemon in self.pokemon], list(self.known_hand),
            self.hand_count, Counter(self.unseen), None if self.prize_cards is None else Counter(self.prize_cards),
            self.deck_count, self.prizes_left, list(self.discard), list(self.supporter_zone), self.energy_attached,
            self.supporter_played, self.stadium_played, self.retreated, self.powers_locked, self.profile,
            self.unknown_cards_drawn_since_their_turn,
        )


@dataclass
class Position:
    viewer: int
    turn: int
    current: int
    phase: str
    winner: int | None
    stadium: str | None
    stadium_owner: int | None
    me: Side
    opponent: Side
    cache: dict = field(default_factory=dict)  # values computed once per position (threats, …)
    # Variants of the evaluation being compared (e.g. {"attack_value": "marginal"}); kept by copy().
    settings: dict = field(default_factory=dict)

    opponent_settings: dict | None = None  # only needed for a different opposing profile

    def settings_for(self, side: Side) -> dict:
        if side.is_viewer or self.opponent_settings is None:
            return self.settings
        return self.opponent_settings

    def other(self, side: Side) -> Side:
        return self.opponent if side is self.me else self.me

    def is_current(self, side: Side) -> bool:
        return self.current == side.index

    def side(self, player: int) -> Side:
        return self.me if player == self.viewer else self.opponent

    @property
    def bench_limit(self) -> int:
        return rules.bench_limit(self.stadium)

    def copy(self) -> Position:
        """An independent copy to modify (the cache is not copied: it describes this position only)."""
        return Position(
            self.viewer, self.turn, self.current, self.phase, self.winner, self.stadium, self.stadium_owner,
            self.me.copy(), self.opponent.copy(), {}, self.settings, self.opponent_settings,
        )

    def content_key(self) -> tuple:
        """Everything the position holds (not its cache) as a hashable value: two positions with the
        same key get the same evaluation, down to the last bit of the float."""
        return _content(self)


def _pokemon(view: dict, is_active: bool) -> Pokemon:
    return Pokemon(
        definition=card_db()[view["name"]],
        damage=view["damage"],
        energies=list(view["energies"]),
        is_active=is_active,
        turn_played=view["turn_played"],
        turn_evolved=view["turn_evolved"],
        protected=view["protected"],
        stack=list(view["stack"]),
        condition=view["condition"],
    )


def _side(view: dict, index: int, is_viewer: bool, profile: DeckProfile) -> Side:
    pokemon = [_pokemon(view["active"], True)] if view["active"] is not None else []
    pokemon += [_pokemon(benched, False) for benched in view["bench"]]
    return Side(
        index=index,
        is_viewer=is_viewer,
        pokemon=pokemon,
        known_hand=list(view["hand"] if is_viewer else view["known_hand"]),
        hand_count=view["hand_count"],
        unseen=Counter(view["unseen_cards"]),
        prize_cards=Counter(view["prize_cards"]) if is_viewer and view["prize_cards"] is not None else None,
        deck_count=view["deck_count"],
        prizes_left=view["prizes_count"],
        discard=list(view["discard"]),
        supporter_zone=list(view["supporter_zone"]),
        energy_attached=view["energy_attached"],
        supporter_played=view["supporter_played"],
        stadium_played=view["stadium_played"],
        retreated=view["retreated"],
        powers_locked=view["powers_locked"],
        profile=profile,
    )


def position_from_observation(observation: dict, settings: dict | None = None) -> Position:
    from ..decks import profile_for

    mine, theirs = observation["me"]["deck"], observation["opponent"]["deck"]
    profile = profile_for(mine, theirs)
    other = profile_for(theirs, mine)
    viewer = observation["player"]
    stadium = observation["stadium"]
    return Position(
        viewer=viewer,
        turn=observation["turn"],
        current=observation["current"],
        phase=observation["phase"],
        winner=observation["winner"],
        stadium=None if stadium is None else stadium["name"],
        stadium_owner=None if stadium is None else stadium["owner"],
        me=_side(observation["me"], viewer, True, profile),
        opponent=_side(observation["opponent"], 1 - viewer, False, other),
        settings=profile.settings | (settings or {}),
        opponent_settings=None if other is profile else other.settings | (settings or {}),
    )


# ---------------------------------------------------------------- content keys

def _content(value):
    """A hashable copy of a position's content. Lists and counters keep their order."""
    # Most leaves are scalar fields or lists of card names. Counters and settings
    # already have hashable keys and values, so avoid walking them item by item.
    if type(value) in (str, int, bool) or value is None:
        return value
    if isinstance(value, (Position, Side, Pokemon)):
        return tuple(_content(getattr(value, name)) for name in _CONTENT_FIELDS[type(value)])
    if isinstance(value, list):
        if not value or isinstance(value[0], str):
            return tuple(value)
        return tuple(_content(item) for item in value)
    if isinstance(value, dict):
        return tuple(value.items())
    if isinstance(value, CardDef):
        return value.name
    return value


# Every field but the cache: a field added later is part of the key without further change.
_CONTENT_FIELDS = {kind: tuple(each.name for each in fields(kind) if each.name != "cache") for kind in (Position, Side, Pokemon)}
