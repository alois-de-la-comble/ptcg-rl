"""Heuristic profiles keyed by the deck names in public observations."""

from functools import cache

from .absolutions import Absolutions
from .base import DeckProfile
from .flygon_ex import FlygonEX

PROFILES: dict[str, DeckProfile] = {"absolutions": Absolutions(), "flygon_ex": FlygonEX()}


@cache
def profile_for(deck: str, opponent: str) -> DeckProfile:
    return PROFILES[deck].against(opponent)
