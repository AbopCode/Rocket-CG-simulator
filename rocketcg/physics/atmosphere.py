"""U.S. Standard Atmosphere 1976.

0-86 km: the standard's seven geopotential layers, each with a constant
temperature lapse rate.  Pressure follows from the hydrostatic equation:

* lapse rate L != 0 :  p = p_b * (T_b / T) ** (g0 / (R * L))
* isothermal layer  :  p = p_b * exp(-g0 * (H - H_b) / (R * T_b))

86-1000 km: the standard's tabulated values, interpolated log-linearly
(the air there is so thin it only matters for showing that drag vanishes).
"""
from __future__ import annotations

import math
from bisect import bisect_right
from typing import NamedTuple

G0 = 9.80665            # m/s^2, standard gravity
R_AIR = 287.053         # J/(kg K), specific gas constant of air (R* / M0)
GAMMA = 1.4             # ratio of specific heats
R_EARTH_GEOPOT = 6356766.0  # m, radius used for geopotential altitude
P0 = 101325.0           # Pa, sea-level pressure

# (base geopotential altitude m, base temperature K, lapse rate K/m, base pressure Pa)
_LAYERS = (
    (0.0,     288.15, -0.0065, 101325.0),
    (11000.0, 216.65,  0.0,     22632.06),
    (20000.0, 216.65,  0.001,    5474.889),
    (32000.0, 228.65,  0.0028,    868.0187),
    (47000.0, 270.65,  0.0,       110.9063),
    (51000.0, 270.65, -0.0028,     66.93887),
    (71000.0, 214.65, -0.002,       3.956420),
)
_LAYER_BASES = [l[0] for l in _LAYERS]

# Geometric altitude km, kinetic temperature K, pressure Pa, density kg/m^3 (USSA76 tables)
_UPPER = (
    (86.0, 186.87, 3.7338e-1, 6.958e-6),
    (90.0, 186.87, 1.8359e-1, 3.416e-6),
    (95.0, 188.42, 7.5966e-2, 1.393e-6),
    (100.0, 195.08, 3.2011e-2, 5.604e-7),
    (110.0, 240.00, 7.1042e-3, 9.708e-8),
    (120.0, 360.00, 2.5382e-3, 2.222e-8),
    (130.0, 469.27, 1.2505e-3, 8.152e-9),
    (150.0, 634.39, 4.5422e-4, 2.076e-9),
    (200.0, 854.56, 8.4736e-5, 2.541e-10),
    (250.0, 941.33, 2.4767e-5, 6.073e-11),
    (300.0, 976.01, 8.7704e-6, 1.916e-11),
    (400.0, 995.83, 1.4518e-6, 2.803e-12),
    (500.0, 999.24, 3.0236e-7, 5.215e-13),
    (600.0, 999.85, 8.2130e-8, 1.137e-13),
    (700.0, 999.97, 3.1908e-8, 3.070e-14),
    (800.0, 999.99, 1.7036e-8, 1.136e-14),
    (900.0, 1000.0, 1.0873e-8, 5.759e-15),
    (1000.0, 1000.0, 7.5138e-9, 3.561e-15),
)
_UPPER_Z = [u[0] * 1000.0 for u in _UPPER]


class AtmosphereState(NamedTuple):
    temperature: float   # K
    pressure: float      # Pa
    density: float       # kg/m^3
    speed_of_sound: float  # m/s


def atmosphere(h: float) -> AtmosphereState:
    """Return temperature, pressure, density and speed of sound at geometric altitude ``h`` (m)."""
    if h < 0.0:
        h = 0.0
    if h < 86000.0:
        H = R_EARTH_GEOPOT * h / (R_EARTH_GEOPOT + h)        # geopotential altitude
        i = bisect_right(_LAYER_BASES, H) - 1
        Hb, Tb, L, pb = _LAYERS[i]
        T = Tb + L * (H - Hb)
        if L == 0.0:
            p = pb * math.exp(-G0 * (H - Hb) / (R_AIR * Tb))
        else:
            p = pb * (Tb / T) ** (G0 / (R_AIR * L))
        rho = p / (R_AIR * T)
        return AtmosphereState(T, p, rho, math.sqrt(GAMMA * R_AIR * T))

    # thermosphere: log-linear interpolation in the tables
    if h >= _UPPER_Z[-1]:
        z0, T0, p0, r0 = _UPPER[-2]
        z1, T1, p1, r1 = _UPPER[-1]
    else:
        i = bisect_right(_UPPER_Z, h) - 1
        z0, T0, p0, r0 = _UPPER[i]
        z1, T1, p1, r1 = _UPPER[i + 1]
    f = (h / 1000.0 - z0) / (z1 - z0)
    T = T0 + f * (T1 - T0)
    p = math.exp(math.log(p0) + f * (math.log(p1) - math.log(p0)))
    rho = math.exp(math.log(r0) + f * (math.log(r1) - math.log(r0)))
    return AtmosphereState(T, p, rho, math.sqrt(GAMMA * R_AIR * T))
