"""EX Crystal Guardians."""

from .. import registry


@registry.effect("Jirachi ex", "Shield Beam")
def shield_beam(position, attacking, defending):
    defending.powers_locked = True


@registry.trainer("Windstorm", plan=lambda position, side: position.stadium is not None)
def windstorm(position, side, evaluate):
    if position.stadium is not None:
        position.side(position.stadium_owner).discard.append(position.stadium)
        position.stadium = position.stadium_owner = None
    return [(1.0, [position])]
