"""Mass components of a launch vehicle and the CG / inertia sum.

Positions are *stations*: distance along the long axis measured from the
liftoff nose tip (x = 0 at the nose, x grows towards the base).

Each component knows, for the current propellant state,
  * its mass                         m_i
  * the station of its own CG        x_i
  * its pitch moment of inertia about its own CG   I_i

The vehicle values then follow from the two textbook formulas

    x_CG    = sum(m_i * x_i) / sum(m_i)
    I_pitch = sum( I_i + m_i * ((x_i - x_CG)^2 + y_i^2) )      (parallel-axis theorem)

where y_i is the sideways offset of the part in the pitch plane (boosters).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Mapping, NamedTuple, Sequence

PropState = Sequence[float]   # propellant remaining per propulsion unit (kg), indexed by uid


class MassProperties(NamedTuple):
    mass: float          # kg
    cg: float            # station of the CG from the liftoff nose tip, m
    inertia: float       # pitch moment of inertia about the CG, kg m^2


@dataclass
class Component:
    """Base class: a rigid part with fixed mass."""

    name: str
    group: str              # drop group (all parts of a group separate together)
    x_top: float            # station of the forward end, m
    length: float           # m
    radius: float           # m
    lateral: float = 0.0    # offset from the axis in the pitch plane, m
    kind: str = "structure"

    @property
    def x_bottom(self) -> float:
        return self.x_top + self.length

    def mass(self, prop: PropState) -> float:  # pragma: no cover - overridden
        raise NotImplementedError

    def cg(self, prop: PropState) -> float:  # pragma: no cover - overridden
        raise NotImplementedError

    def inertia_own(self, prop: PropState) -> float:  # pragma: no cover - overridden
        raise NotImplementedError


@dataclass
class Structure(Component):
    """Fixed-mass part (tank walls, engines, interstage, payload, fairing...).

    ``cg_frac`` places the part's CG as a fraction of its length from its top.
    ``shell`` selects thin-walled (True) or solid (False) cylinder inertia.
    """

    m: float = 0.0
    cg_frac: float = 0.5
    shell: bool = True

    def mass(self, prop: PropState) -> float:
        return self.m

    def cg(self, prop: PropState) -> float:
        return self.x_top + self.cg_frac * self.length

    def inertia_own(self, prop: PropState) -> float:
        r2 = self.radius ** 2
        if self.shell:   # thin cylindrical shell about a transverse axis
            return self.m * (r2 / 2.0 + self.length ** 2 / 12.0)
        return self.m * (r2 / 4.0 + self.length ** 2 / 12.0)


@dataclass
class PointMass(Component):
    """A concentrated mass (used by the unit tests and for small items)."""

    m: float = 0.0

    def mass(self, prop: PropState) -> float:
        return self.m

    def cg(self, prop: PropState) -> float:
        return self.x_top

    def inertia_own(self, prop: PropState) -> float:
        return 0.0


@dataclass
class LiquidTank(Component):
    """One propellant tank of a liquid stage.

    Under thrust the liquid is settled at the *bottom* of the tank, so a
    tank holding mass m has a liquid column of height

        h = m / (rho * A)

    sitting on the tank bottom, and its CG is at  x_bottom - h/2.
    As the tank drains, h shrinks and the tank's CG slides down (aft).
    """

    uid: int = 0                 # propulsion unit that drains this tank
    share: float = 1.0           # fraction of the unit's propellant held here (from mixture ratio)
    density: float = 1000.0      # kg/m^3
    area: float = 1.0            # effective cross-section, m^2 (domes folded in)
    propellant: str = ""
    kind: str = "tank"

    def mass(self, prop: PropState) -> float:
        return max(0.0, prop[self.uid]) * self.share

    def level(self, prop: PropState) -> float:
        """Height of the liquid column, m."""
        return min(self.length, self.mass(prop) / (self.density * self.area))

    def fill_fraction(self, prop: PropState) -> float:
        return self.level(prop) / self.length if self.length > 0 else 0.0

    def cg(self, prop: PropState) -> float:
        return self.x_bottom - 0.5 * self.level(prop)

    def inertia_own(self, prop: PropState) -> float:
        h = self.level(prop)
        return self.mass(prop) * (self.radius ** 2 / 4.0 + h ** 2 / 12.0)


@dataclass
class SolidGrain(Component):
    """Cylindrical grain with a central bore that burns from the inside out.

    Grain mass  m = rho * pi * (R^2 - r^2) * L,  so the bore radius is
    r = sqrt(R^2 - m / (rho * pi * L)).  The grain keeps its length and stays
    centred on the motor, so its CG does not move - only its mass drops.
    """

    uid: int = 0
    share: float = 1.0
    density: float = 1770.0
    propellant: str = ""
    kind: str = "grain"

    def mass(self, prop: PropState) -> float:
        return max(0.0, prop[self.uid]) * self.share

    def bore_radius(self, prop: PropState) -> float:
        R2 = self.radius ** 2
        r2 = R2 - self.mass(prop) / (self.density * math.pi * self.length)
        return math.sqrt(min(R2, max(0.0, r2)))

    def cg(self, prop: PropState) -> float:
        return self.x_top + 0.5 * self.length

    def inertia_own(self, prop: PropState) -> float:
        r = self.bore_radius(prop)
        return self.mass(prop) * ((self.radius ** 2 + r ** 2) / 4.0 + self.length ** 2 / 12.0)


def mass_properties(components: Iterable[Component], prop: PropState,
                    attached: Mapping[str, bool] | set[str] | None = None) -> MassProperties:
    """Total mass, CG station and pitch inertia of the attached components."""
    comps = [c for c in components if attached is None or c.group in attached]
    total = 0.0
    moment = 0.0
    data = []
    for c in comps:
        m = c.mass(prop)
        x = c.cg(prop)
        total += m
        moment += m * x
        data.append((c, m, x))
    if total <= 0.0:
        return MassProperties(0.0, 0.0, 0.0)
    xcg = moment / total
    inertia = 0.0
    for c, m, x in data:
        inertia += c.inertia_own(prop) + m * ((x - xcg) ** 2 + c.lateral ** 2)
    return MassProperties(total, xcg, inertia)
