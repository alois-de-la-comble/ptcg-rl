"""Importing this package registers every card behaviour.

One file per set (pokemontcg.io set id, then the set's name). A card is written once, in the file of its
set, and every deck that plays it shares it. The hooks a card can use are in registry.py.
"""

from . import (  # noqa: F401
    dp1_diamond_pearl,
    ex8_deoxys,
    ex9_emerald,
    ex10_unseen_forces,
    ex11_delta_species,
    ex12_legend_maker,
    ex13_holon_phantoms,
    ex14_crystal_guardians,
    ex15_dragon_frontiers,
    ex16_power_keepers,
)
