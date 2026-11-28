"""The engine always waits on one Decision; an agent answers with an option index."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Option:
    kind: str  # e.g. "play_basic", "attack", "end_turn", "card", "target", "count", "skip"
    label: str  # human readable
    card: str | None = None  # name of the card this option is about
    target: tuple[int, int] | None = None  # (owner, position): position 0 = Active, i+1 = Bench i
    value: Any = field(default=None, compare=False, repr=False)  # engine-internal payload


@dataclass(frozen=True)
class Decision:
    player: int
    kind: str  # "main", "setup_active", "setup_bench", "promote", "choose_card", ...
    prompt: str
    options: tuple[Option, ...]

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
