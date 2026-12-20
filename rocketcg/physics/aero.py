"""Drag: a Mach-dependent drag coefficient curve.

Drag force  D = q * Cd(M) * A_ref,  with dynamic pressure q = 1/2 rho v^2
and A_ref the largest frontal area of the vehicle (core + boosters).
"""
from __future__ import annotations

from bisect import bisect_right
from typing import Sequence


class DragModel:
    """Piecewise-linear Cd(Mach) from the table in the data file."""

    def __init__(self, table: Sequence[Sequence[float]]):
        pts = sorted((float(m), float(c)) for m, c in table)
        self.mach = [p[0] for p in pts]
        self.cd = [p[1] for p in pts]

    def cd_at(self, mach: float) -> float:
        m, c = self.mach, self.cd
        if mach <= m[0]:
            return c[0]
        if mach >= m[-1]:
            return c[-1]
        i = bisect_right(m, mach) - 1
        f = (mach - m[i]) / (m[i + 1] - m[i])
        return c[i] + f * (c[i + 1] - c[i])
