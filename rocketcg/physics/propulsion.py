"""Thrust and propellant mass flow for liquid engines and solid motors.

Liquid engines
    Thrust and Isp are interpolated between their sea-level and vacuum values
    using the ambient pressure ratio  p / p0:

        F   = F_vac   + (F_sl   - F_vac)   * p/p0
        Isp = Isp_vac + (Isp_sl - Isp_vac) * p/p0
        mdot = F / (Isp * g0)

    The flow splits between the tanks at the engine mixture ratio
    (oxidizer : fuel = MR : 1).

Solid motors
    A solid motor cannot be throttled: the grain's burning surface sets the
    mass flow.  We use a normalised thrust (mass-flow) curve k(t/t_burn) with
    an average of 1, so the whole grain is used in the published burn time:

        mdot(t) = k(t / t_burn) * m_usable / t_burn
        F       = mdot * Isp(p) * g0
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field

from ..data.loader import EngineSpec
from .atmosphere import G0, P0


def _normalise_curve(curve: list[list[float]]) -> tuple[list[float], list[float]]:
    """Scale a thrust-shape table so its average over 0..1 equals exactly 1."""
    xs = [float(p[0]) for p in curve]
    ys = [max(0.0, float(p[1])) for p in curve]
    area = sum(0.5 * (ys[i] + ys[i + 1]) * (xs[i + 1] - xs[i]) for i in range(len(xs) - 1))
    span = xs[-1] - xs[0]
    scale = span / area if area > 0 else 1.0
    return xs, [y * scale for y in ys]


@dataclass
class PropulsionUnit:
    """Everything that burns together: one liquid stage, one solid stage, or a set of boosters.

    ``uid`` indexes the unit's propellant in the simulator's state vector.
    """

    uid: int
    name: str
    kind: str                       # liquid | solid
    engine: EngineSpec
    count: int                      # number of engines / motors
    propellant_load: float          # kg loaded in the whole unit
    residual_fraction: float        # fraction left unburnt (unusable / landing reserve)
    burn_time: float                # s, cap (solid: the design burn time)
    group: str                      # drop group the unit belongs to
    stage_index: int                # -1 for boosters
    throttle_steps: list[list[float]] = field(default_factory=lambda: [[0.0, 1.0]])
    _cx: list[float] = field(default_factory=list, repr=False)
    _cy: list[float] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        if self.kind == "solid":
            curve = self.engine.thrust_curve or [[0.0, 1.0], [1.0, 1.0]]
            self._cx, self._cy = _normalise_curve(curve)

    # ------------------------------------------------------------------ #
    @property
    def residual_mass(self) -> float:
        return self.propellant_load * self.residual_fraction

    @property
    def usable(self) -> float:
        return self.propellant_load - self.residual_mass

    def throttle(self, tau: float) -> float:
        """Liquid engines: fraction of full thrust (step table, e.g. centre-engine cutoff)."""
        level = 1.0
        for t0, lv in self.throttle_steps:
            if tau >= t0:
                level = lv
        return level

    def curve(self, frac: float) -> float:
        """Solid motors: normalised mass flow at fraction ``frac`` of the burn."""
        xs, ys = self._cx, self._cy
        if frac <= xs[0]:
            return ys[0]
        if frac >= xs[-1]:
            return 0.0
        i = bisect_right(xs, frac) - 1
        f = (frac - xs[i]) / (xs[i + 1] - xs[i])
        return ys[i] + f * (ys[i + 1] - ys[i])

    def isp(self, p_amb: float) -> float:
        e = self.engine
        return e.isp_vac + (e.isp_sl - e.isp_vac) * (p_amb / P0)

    def performance(self, p_amb: float, tau: float) -> tuple[float, float]:
        """Return (thrust N, mass flow kg/s) at ambient pressure ``p_amb``, ``tau`` s after ignition."""
        e = self.engine
        pr = p_amb / P0
        if self.kind == "liquid":
            thr = self.throttle(tau)
            F = self.count * thr * (e.thrust_vac + (e.thrust_sl - e.thrust_vac) * pr)
            isp = e.isp_vac + (e.isp_sl - e.isp_vac) * pr
            return F, F / (isp * G0)
        # solid
        mdot = self.curve(tau / self.burn_time) * self.usable / self.burn_time
        isp = e.isp_vac + (e.isp_sl - e.isp_vac) * pr
        return mdot * isp * G0, mdot

    def nominal_thrust_vac(self) -> float:
        """Reference thrust used to scale plume size in the renderer."""
        e = self.engine
        if self.kind == "liquid":
            return self.count * e.thrust_vac
        return self.usable / self.burn_time * e.isp_vac * G0
