"""Plan a discard and the cards a search will put in hand as one decision."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import combinations_with_replacement

from . import forward, registry
from .position import Position


@dataclass(frozen=True)
class DiscardSearch:
    matches: Callable[[str], bool]
    limit: int
    setting: str | None

    def enabled(self, position: Position) -> bool:
        return self.setting is None or position.settings.get(self.setting, "after_search") == "after_search"

    def hands(self, position: Position, limit: int) -> Iterator[tuple[tuple[str, ...], Position]]:
        """Enumerate multisets, including stopping early. Before the first search, prizes may be unknown."""
        side = position.side(position.current)
        pool = side.deck_pool
        candidates = [name for name, count in pool.items() if count and self.matches(name)]
        # On equal scores the live options list cards before stopping.
        for size in range(min(limit, side.deck_count), -1, -1):
            for picks in combinations_with_replacement(candidates, size):
                if any(picks.count(name) > pool[name] for name in picks):
                    continue
                outcome = position.copy()
                player = outcome.side(side.index)
                player.deck_top = ()  # even an empty search shuffles
                for name in picks:
                    forward.take_from_deck(player, name)
                forward.add_to_hand(player, picks)
                yield picks, outcome

    def best_after_discard(self, position: Position, name: str, score: registry.Score) -> tuple[float, Position]:
        discarded = position.copy()
        side = discarded.side(position.current)
        forward.remove_from_hand(side, name)
        side.discard.append(name)
        return self._best_search(discarded, score)

    def _best_search(self, position: Position, score: registry.Score) -> tuple[float, Position]:
        return max(((score(outcome), outcome) for _, outcome in self.hands(position, self.limit)), key=lambda item: item[0])

    def trainer(self, position, side, evaluate):
        if not side.known_hand:
            # Only a simulated turn draw or an unseen prize may remain after the Supporter.
            # Pay the cost without inventing a card identity or a discard-pile bonus.
            if side.hand_count < 1:
                raise ValueError("A discard search requires another card in hand")
            side.hand_count -= 1
            if self.enabled(position):
                _, best = self._best_search(position, evaluate)
                return [(1.0, [best])]
        elif self.enabled(position):
            choices = (self.best_after_discard(position, name, evaluate) for name in dict.fromkeys(side.known_hand))
            _, best = max(choices, key=lambda item: item[0])
            return [(1.0, [best])]
        else:
            forward.discard_worst(position, side, evaluate)
        candidates = [name for name in side.deck_pool if self.matches(name)]
        return [(1.0, [forward.search_best(position, side.index, candidates, self.limit, evaluate)])]

    def scores(self, position: Position, decision: dict, picked: list[str], score: registry.Score) -> list[float]:
        options = decision["options"]
        if decision["kind"] == "discard":
            return [self.best_after_discard(position, option["card"], score)[0] for option in options]

        # Picks already left the deck, but the engine puts them in hand only when the search ends.
        forward.add_to_hand(position.me, picked)
        best = {}
        for cards, outcome in self.hands(position, self.limit - len(picked)):
            value = score(outcome)
            for name in cards or (None,):  # None is the option to stop
                best[name] = max(best.get(name, float("-inf")), value)
        return [best[option["card"]] for option in options]


DISCARD_SEARCHES: dict[str, DiscardSearch] = {}


def discard_search(name: str, limit: int, *, plan=False, setting=None):
    """Register one eligibility rule for simulated play, live discard and every live pick."""
    def register(matches):
        model = DiscardSearch(matches, limit, setting)
        registry.trainer(name, plan=plan)(model.trainer)
        DISCARD_SEARCHES[name] = model
        return matches
    return register
