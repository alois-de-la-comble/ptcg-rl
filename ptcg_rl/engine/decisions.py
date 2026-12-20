"""The engine always waits on one Decision; an agent answers with an option index."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


# Options and Decisions are read-only by convention. They are not frozen dataclasses: those are about
# three times slower to build, and the engine builds several Options per decision. Equality and
# hashing are the same as if they were frozen.
@dataclass(slots=True, unsafe_hash=True)
class Option:
    kind: str  # e.g. "play_basic", "attack", "end_turn", "card", "target", "count", "skip"
    label: str  # human readable
    card: str | None = None  # name of the card this option is about
    target: tuple[int, int] | None = None  # (owner, position): position 0 = Active, i+1 = Bench i
    value: Any = field(default=None, compare=False, repr=False)  # engine-internal payload


@dataclass(slots=True, unsafe_hash=True)
class Decision:
    player: int
    kind: str  # "main", "setup_active", "setup_bench", "promote", "choose_card", ...
    prompt: str
    options: tuple[Option, ...]
    # The card effect asking: a Trainer, attack or Poké-Power name. None for the game's own questions
    # (main action, setup, promotion, mulligan draws, paying a retreat cost).
    source: str | None = None
    # The Pokémon the question is about, (owner, position), when the options alone don't say it: the
    # Pokémon Cursed Eyes takes counters from, the one losing an Energy card.
    subject: tuple[int, int] | None = None
    # The Pokémon whose Poké-Power asks, (owner, position). Only for display: the observation leaves it
    # out, so agents and trained networks see the same questions as before.
    actor: tuple[int, int] | None = None

    # The answer is private even though the effect itself is public.
    private: bool = False

    def find(self, kind: str | None = None, card: str | None = None, target=None, label: str | None = None) -> int:
        """Index of the single option matching every given filter. Convenient for tests and scripts."""
        matches = self._matching_indices(kind, card, target, label)
        if len(matches) != 1:
            raise LookupError(f"{len(matches)} options match kind={kind} card={card} target={target} label={label}: {self.options}")
        return matches[0]

    def has(self, kind: str | None = None, card: str | None = None, target=None, label: str | None = None) -> bool:
        """Whether at least one option matches every given filter (`label` matches a substring)."""
        return bool(self._matching_indices(kind, card, target, label))

    def _matching_indices(self, kind, card, target, label) -> list[int]:
        return [
            index
            for index, option in enumerate(self.options)
            if (kind is None or option.kind == kind)
            and (card is None or option.card == card)
            and (target is None or option.target == tuple(target))
            and (label is None or label in option.label)
        ]
