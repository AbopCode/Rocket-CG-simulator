"""Turn a :class:`VehicleSpec` into a stack of mass components, propulsion units
and (for the renderer) simple geometric parts.

Layout rules (stations measured from the liftoff nose tip, x down the axis):

* The fairing (or launch-escape tower) is at the top, payload under/inside it.
* Stages follow from the top stage downward, with an interstage between each
  pair.  Upper-stage engines hang below their stage into the interstage;
  first-stage engines sit inside the first stage's length.
* Liquid stage: forward skirt, tank 1, intertank, tank 2, aft/engine section.
  Tank volumes come from propellant mass / density (3 % ullage), so the
  lengths follow from physics rather than guesswork.  If the tanks would not
  fit as plain cylinders the extra volume is assumed to sit in the domes
  (the effective cross-section is increased instead).
* Dry structure: 75 % spread along the stage as a thin shell, 25 % as the
  thrust structure at the bottom, engines as separate masses.
* Solid motor: case 70 % (shell), forward closure 15 %, nozzle 15 %, plus a
  hollow cylindrical grain over the middle 86 % of the motor.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from ..data.loader import Database, EngineSpec, StageSpec, VehicleSpec
from ..physics.propulsion import PropulsionUnit
from .components import (Component, LiquidTank, MassProperties, SolidGrain, Structure,
                         mass_properties)

ULLAGE_FILL = 0.97   # tanks are loaded to 97 % of their volume


# --------------------------------------------------------------------------- #
# Geometry descriptions for the renderer
# --------------------------------------------------------------------------- #
@dataclass
class Part:
    """A visual part.  ``kind`` is ``revolve`` (surface of revolution from a
    (z, r) profile) or ``box``.  Body frame: z up the axis (z = 0 at the
    lowest point at liftoff), the pitch plane is y-z."""

    name: str
    group: str
    role: str                    # hull | engine | fairing | payload | detail | tower
    skin: str
    kind: str = "revolve"
    profile: list[tuple[float, float]] = field(default_factory=list)
    theta: tuple[float, float] = (0.0, 2 * math.pi)
    offset: tuple[float, float] = (0.0, 0.0)
    cap_top: bool = False
    cap_bottom: bool = False
    center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    size: tuple[float, float, float] = (1.0, 1.0, 1.0)
    rot_z_deg: float = 0.0
    side: tuple[float, float] = (0.0, 0.0)   # outward direction when it separates


@dataclass
class TankGeom:
    tank: LiquidTank
    z_bottom: float
    color: str


@dataclass
class GrainGeom:
    grain: SolidGrain
    z_bottom: float
    offset: tuple[float, float]
    color: str


@dataclass
class EngineExit:
    uid: int
    group: str
    x: float
    y: float
    z: float                  # body z of the nozzle exit plane
    radius: float
    plume: str


@dataclass
class GroupInfo:
    key: str
    title: str               # human name, e.g. "Spent S200 boosters"
    kind: str                # booster | stage | interstage | fairing | payload


@dataclass
class VehicleModel:
    spec: VehicleSpec
    components: list[Component]
    units: list[PropulsionUnit]
    groups: dict[str, GroupInfo]
    parts: list[Part]
    tanks: list[TankGeom]
    grains: list[GrainGeom]
    exits: list[EngineExit]
    z_ref: float                       # station of the lowest point at liftoff (body z = z_ref - x)
    stack: list[tuple[float, float, float, float, str]]   # (x_top, x_bot, r_top, r_bot, group) core stack outline
    booster_area: float
    booster_unit: int | None
    stage_units: list[int]
    stage_groups: list[str]
    interstage_groups: list[str | None]
    max_diameter_core: float

    # ------------------------------------------------------------------ #
    def initial_propellant(self) -> list[float]:
        return [u.propellant_load for u in self.units]

    def mass_properties(self, prop, attached) -> MassProperties:
        return mass_properties(self.components, prop, attached)

    def dry_mass(self, attached) -> float:
        return sum(c.mass(None) for c in self.components
                   if c.group in attached and not isinstance(c, (LiquidTank, SolidGrain)))

    def group_mass(self, group: str, prop) -> float:
        return sum(c.mass(prop) for c in self.components if c.group == group)

    def group_propellant(self, group: str, prop) -> float:
        return sum(c.mass(prop) for c in self.components
                   if c.group == group and isinstance(c, (LiquidTank, SolidGrain)))

    def frontal_area(self, attached) -> float:
        d = max((max(r0, r1) for x0, x1, r0, r1, g in self.stack if g in attached), default=1.0)
        a = math.pi * d * d
        if "boosters" in attached:
            a += self.booster_area
        return a

    def base_station(self, attached) -> float:
        """Station of the lowest attached point (the current 'base')."""
        return max((c.x_bottom for c in self.components if c.group in attached), default=0.0)

    def top_station(self, attached) -> float:
        return min((c.x_top for c in self.components if c.group in attached), default=0.0)

    def radius_at(self, x: float, attached) -> float:
        best = 0.0
        for x0, x1, r0, r1, g in self.stack:
            if g in attached and x0 - 1e-6 <= x <= x1 + 1e-6:
                f = 0.0 if x1 == x0 else (x - x0) / (x1 - x0)
                best = max(best, r0 + f * (r1 - r0))
        return best or self.max_diameter_core / 2

    @property
    def liftoff_length(self) -> float:
        return self.z_ref

    def all_groups(self) -> set[str]:
        return set(self.groups)


# --------------------------------------------------------------------------- #
# Builders
# --------------------------------------------------------------------------- #
def _engine_positions(n: int, R: float, re: float) -> list[tuple[float, float]]:
    """Arrange n engine nozzles in a stage of radius R (exit radius re)."""
    if n <= 1:
        return [(0.0, 0.0)]
    if n == 2:
        d = max(re * 1.05, R * 0.48)
        return [(-d, 0.0), (d, 0.0)]
    ring_r = max(re * 1.15, R - re * 1.05)
    centre = n in (5, 7, 9) or n > 9
    k = n - 1 if centre else n
    phase = math.pi / 4 if k == 4 else 0.0
    pts = [(ring_r * math.cos(phase + 2 * math.pi * i / k), ring_r * math.sin(phase + 2 * math.pi * i / k))
           for i in range(k)]
    if centre:
        pts.append((0.0, 0.0))
    return pts


def bell_profile(z_exit: float, length: float, r_exit: float, n: int = 14) -> list[tuple[float, float]]:
    """(z, r) profile of a bell nozzle plus a short powerhead, bottom -> top."""
    r_throat = r_exit * 0.28
    nozzle_len = length * 0.72
    pts = []
    for i in range(n + 1):
        s = i / n                       # 0 at exit, 1 at throat
        r = r_throat + (r_exit - r_throat) * (1 - s) ** 1.7
        pts.append((z_exit + s * nozzle_len, r))
    zt = z_exit + nozzle_len
    pts += [(zt + 0.05 * length, r_throat * 1.25), (zt + 0.12 * length, r_exit * 0.45),
            (z_exit + length, r_exit * 0.42)]
    return pts


def ogive_profile(z_base: float, length: float, r: float, n: int = 18) -> list[tuple[float, float]]:
    """Tangent-ogive nose from z_base (radius r) to a rounded tip, bottom -> top."""
    if length <= 0:
        return [(z_base, r)]
    rho = (r * r + length * length) / (2 * r)
    pts = []
    for i in range(n + 1):
        s = i / n
        zl = s * length
        y = math.sqrt(max(rho * rho - zl * zl, 0.0)) + r - rho
        pts.append((z_base + zl, max(y, 0.0)))
    pts[-1] = (z_base + length, 0.0)
    pts[-2] = (pts[-2][0], max(pts[-2][1], r * 0.06))
    return pts


class _Builder:
    def __init__(self, spec: VehicleSpec, db: Database):
        self.spec = spec
        self.db = db
        self.components: list[Component] = []
        self.units: list[PropulsionUnit] = []
        self.parts: list[Part] = []
        self.tanks: list[tuple[LiquidTank, str]] = []
        self.grains: list[tuple[SolidGrain, tuple[float, float], str]] = []
        self.exits: list[tuple[int, str, float, float, float, float, str]] = []  # x-station based
        self.groups: dict[str, GroupInfo] = {}
        self.stack: list[tuple[float, float, float, float, str]] = []
        # parts are created with station coordinates; converted to body z at the end
        self._pending_parts: list[tuple[Part, str]] = []

    # helpers ------------------------------------------------------------
    def add(self, c: Component) -> None:
        self.components.append(c)

    def part(self, p: Part) -> None:
        self.parts.append(p)

    # -------------------------------------------------------------------
    def build(self) -> VehicleModel:
        spec = self.spec
        n = len(spec.stages)
        top_d = spec.stages[-1].diameter
        x = 0.0

        # unit ids: boosters first, then stages bottom->top
        booster_unit = None
        if spec.boosters:
            booster_unit = 0
        uid_stage = [(1 if spec.boosters else 0) + i for i in range(n)]

        # ---- fairing / tower and payload ----------------------------------
        pl = spec.payload
        f = spec.fairing
        self.groups["payload"] = GroupInfo("payload", pl.name, "payload")
        if f and f.type == "clamshell":
            self.groups["fairing"] = GroupInfo("fairing", f.name, "fairing")
            Lf, Rf = f.length, f.diameter / 2
            self.add(Structure("Payload fairing", "fairing", 0.0, Lf, Rf, m=f.mass, cg_frac=0.58, shell=True))
            self.stack.append((0.0, Lf, Rf * 0.5, Rf, "fairing"))
            xb = Lf - 0.35
            Lp = min(pl.length, Lf * 0.85)
            self.add(Structure(pl.name, "payload", xb - Lp, Lp, pl.diameter / 2, m=pl.mass, cg_frac=0.5, shell=False))
            self._payload_parts(xb - Lp, Lp, pl.diameter / 2, pl.style, top_d / 2)
            self._fairing_parts(Lf, Rf, top_d / 2, f.skin)
            x = Lf
        elif f and f.type == "tower":
            self.groups["fairing"] = GroupInfo("fairing", f.name, "fairing")
            Lt, Lp = f.length, pl.length
            self.add(Structure(f.name, "fairing", 0.0, Lt, 0.4, m=f.mass, cg_frac=0.55, shell=False))
            cgf = 0.62 if pl.style == "orion" else 0.6
            self.add(Structure(pl.name, "payload", Lt, Lp, pl.diameter / 2, m=pl.mass, cg_frac=cgf, shell=False))
            self.stack.append((Lt, Lt + Lp, pl.diameter / 2 * 0.6, pl.diameter / 2, "payload"))
            self._payload_parts(Lt, Lp, pl.diameter / 2, pl.style, top_d / 2)
            self._tower_parts(Lt, Lp, f.diameter / 2, pl.style)
            x = Lt + Lp
        else:
            Lp = pl.length
            self.add(Structure(pl.name, "payload", 0.0, Lp, pl.diameter / 2, m=pl.mass, cg_frac=0.6, shell=False))
            self.stack.append((0.0, Lp, pl.diameter / 4, pl.diameter / 2, "payload"))
            self._payload_parts(0.0, Lp, pl.diameter / 2, "nose", top_d / 2)
            x = Lp

        # ---- stages, top -> bottom ----------------------------------------
        stage_groups = [f"stage{i}" for i in range(n)]
        inter_groups: list[str | None] = [None] * n
        for i in range(n - 1, -1, -1):
            st = spec.stages[i]
            g = stage_groups[i]
            self.groups[g] = GroupInfo(g, st.name, "stage")
            self._stage(st, i, uid_stage[i], g, x)
            x += st.length
            if i > 0:
                lower = spec.stages[i - 1]
                it = lower.interstage
                if it is not None:
                    if it.jettison_after_upper_ignition is not None:
                        ig = f"interstage{i - 1}"
                        self.groups[ig] = GroupInfo(ig, it.name, "interstage")
                    else:
                        ig = stage_groups[i - 1]
                    inter_groups[i - 1] = ig
                    r_top, r_bot = st.diameter / 2, lower.diameter / 2
                    self.add(Structure(it.name, ig, x, it.length, max(r_top, r_bot), m=it.mass, cg_frac=0.5, shell=True))
                    self.stack.append((x, x + it.length, r_top, r_bot, ig))
                    self._pending_parts.append((Part(it.name, ig, "hull", it.skin, profile=[(x + it.length, r_bot), (x, r_top)]), "station"))
                    x += it.length
        core_base = x

        # ---- boosters --------------------------------------------------------
        booster_area = 0.0
        z_low = core_base
        if spec.boosters:
            b = spec.boosters
            m = self.db.engines[b.motor]
            self.groups["boosters"] = GroupInfo("boosters", f"{b.count} x {m.name}", "booster")
            unit = PropulsionUnit(booster_unit, f"{b.count} x {m.name}", "solid", m, b.count,
                                  m.propellant_mass * b.count, 0.005, m.burn_time, "boosters", -1)
            self.units.append(unit)
            Rb = m.diameter / 2
            d = spec.stages[0].diameter / 2 + Rb + 0.12
            x_bot = core_base + b.base_offset
            x_top = x_bot - m.motor_length
            z_low = max(z_low, x_bot)
            for k in range(b.count):
                ang = math.pi / 2 + 2 * math.pi * k / b.count
                ox, oy = d * math.cos(ang), d * math.sin(ang)
                ox = 0.0 if abs(ox) < 1e-9 else ox
                oy = 0.0 if abs(oy) < 1e-9 else oy
                self._solid_motor(m, booster_unit, 1.0 / b.count, "boosters", x_top, f"Booster {k + 1}",
                                  lateral=oy, offset=(ox, oy), skin=b.skin, nose=True)
            booster_area = b.count * math.pi * Rb * Rb

        # ---- convert station-based geometry to body z -------------------
        z_ref = z_low
        self._finalise_parts(z_ref)
        tanks = [TankGeom(t, z_ref - t.x_bottom, col) for t, col in self.tanks]
        grains = [GrainGeom(gr, z_ref - gr.x_bottom, off, col) for gr, off, col in self.grains]
        exits = [EngineExit(uid, g, ex, ey, z_ref - xs, r, pl_) for uid, g, ex, ey, xs, r, pl_ in self.exits]
        self.units.sort(key=lambda u: u.uid)
        return VehicleModel(
            spec=spec, components=self.components, units=self.units, groups=self.groups,
            parts=self.parts, tanks=tanks, grains=grains, exits=exits, z_ref=z_ref, stack=self.stack,
            booster_area=booster_area, booster_unit=booster_unit, stage_units=uid_stage,
            stage_groups=stage_groups, interstage_groups=inter_groups,
            max_diameter_core=max(s.diameter for s in spec.stages),
        )

    # -------------------------------------------------------------------
    def _finalise_parts(self, z_ref: float) -> None:
        for p, mode in self._pending_parts:
            if mode == "station":
                if p.kind == "revolve":
                    # profiles are written bottom -> top, so z increases along the list
                    p.profile = [(z_ref - xs, r) for xs, r in p.profile]
                else:
                    cx, cy, xs = p.center
                    p.center = (cx, cy, z_ref - xs)
            self.parts.append(p)

    def _P(self, p: Part) -> None:
        """Queue a part whose z values are stations (converted later)."""
        self._pending_parts.append((p, "station"))

    # -------------------------------------------------------------------
    def _stage(self, st: StageSpec, i: int, uid: int, g: str, x_top: float) -> None:
        eng = self.db.engines[st.engine]
        R = st.diameter / 2
        L = st.length
        x_bot = x_top + L
        self.stack.append((x_top, x_bot, R, R, g))
        if st.type == "solid":
            self.units.append(PropulsionUnit(uid, st.name, "solid", eng, st.engine_count, st.propellant_mass,
                                             st.residual_fraction, st.burn_time, g, i))
            self._solid_motor(eng, uid, 1.0, g, x_top, st.name, lateral=0.0, offset=(0.0, 0.0),
                              skin=st.skin, nose=False, length=L, radius=R,
                              inert=st.dry_mass, prop=st.propellant_mass)
            return

        self.units.append(PropulsionUnit(uid, st.name, "liquid", eng, st.engine_count, st.propellant_mass,
                                         st.residual_fraction, st.burn_time, g, i, st.throttle_steps))
        n = st.engine_count
        eng_mass = min(n * eng.mass, 0.6 * st.dry_mass)
        struct = st.dry_mass - eng_mass
        # structure: shell + thrust structure
        self.add(Structure(f"{st.short} tank walls & skin", g, x_top, L, R, m=0.75 * struct, shell=True))
        self.add(Structure(f"{st.short} thrust structure", g, x_bot - 0.1 * L, 0.1 * L, R, m=0.25 * struct, shell=False))

        # engines
        first = i == 0
        if first:
            e_top = x_bot - eng.length
            h_aft = eng.length * 0.85 + 0.04 * L
        else:
            e_top = x_bot - 0.15 * eng.length
            h_aft = 0.04 * L + 0.15 * eng.length
        self.add(Structure(f"{n} x {eng.name}", g, e_top, eng.length, min(R, eng.exit_diameter), m=eng_mass,
                           cg_frac=0.35, shell=False))
        re = eng.exit_diameter / 2
        for ex, ey in _engine_positions(n, R if first else R * 0.85, re):
            self._P(Part(f"{eng.name}", g, "engine", "engine_metal" if eng.plume != "hydrolox" else "engine_bronze",
                         profile=[(e_top + eng.length - (z - 0.0), r) for z, r in bell_profile(0.0, eng.length, re)],
                         offset=(ex, ey)))
            self.exits.append((uid, g, ex, ey, e_top + eng.length, re, eng.plume))

        # tanks
        h_fwd = 0.05 * L
        gap = 0.06 * L
        avail = L - h_fwd - h_aft - gap
        mr = eng.mixture_ratio
        shares = {eng.oxidizer: mr / (1 + mr), eng.fuel: 1 / (1 + mr)}
        rt = R * 0.97
        A = math.pi * rt * rt
        vols, lens = [], []
        for key in st.tank_order:
            rho = self.db.propellants[key].density
            V = st.propellant_mass * shares[key] / (rho * ULLAGE_FILL)
            vols.append(V)
            lens.append(V / A)
        need = sum(lens)
        if need > avail:
            s = avail / need
            lens = [l_ * s for l_ in lens]
            extra = 0.0
        else:
            extra = avail - need
        xc = x_top + h_fwd + extra * 0.5
        for k, key in enumerate(st.tank_order):
            prop = self.db.propellants[key]
            area = vols[k] / lens[k]
            tank = LiquidTank(f"{st.short} {key} tank", g, xc, lens[k], rt, uid=uid, share=shares[key],
                              density=prop.density, area=area, propellant=key)
            self.add(tank)
            self.tanks.append((tank, prop.color))
            xc += lens[k] + gap + (extra * 0.5 if k == 0 else 0.0)

        # hull parts: first-stage engines hang below the hull; upper-stage
        # engines hang below the stage into the interstage
        hull_bot = x_bot - 0.85 * eng.length if first else x_bot
        self._P(Part(st.name, g, "hull", st.skin, profile=[(hull_bot, R), (x_top, R)]))
        self._P(Part(f"{st.short} heat shield", g, "detail", "dark_metal",
                     profile=[(hull_bot, R * 0.999), (hull_bot + 0.01, 0.0)]))
        self._features(st, g, x_top, x_bot, R)

    # -------------------------------------------------------------------
    def _features(self, st: StageSpec, g: str, x_top: float, x_bot: float, R: float) -> None:
        feats = set(st.features)
        L = x_bot - x_top
        if "grid_fins" in feats:
            for k in range(4):
                a = k * math.pi / 2
                cx, cy = (R + 0.55) * math.cos(a), (R + 0.55) * math.sin(a)
                self._P(Part("Grid fin", g, "detail", "titanium", kind="box",
                             center=(cx, cy, x_top + 1.4), size=(1.1, 0.12, 1.5), rot_z_deg=math.degrees(a) + 90))
        if "landing_legs" in feats:
            for k in range(4):
                a = math.pi / 4 + k * math.pi / 2
                cx, cy = (R + 0.08) * math.cos(a), (R + 0.08) * math.sin(a)
                self._P(Part("Landing leg", g, "detail", "carbon_fibre", kind="box",
                             center=(cx, cy, x_bot - 5.5), size=(0.16, 0.9, 9.5), rot_z_deg=math.degrees(a)))
        if "fins" in feats:
            for k in range(4):
                a = math.pi / 4 + k * math.pi / 2
                cx, cy = (R + 1.6) * math.cos(a), (R + 1.6) * math.sin(a)
                self._P(Part("Fin", g, "detail", "white_paint", kind="box",
                             center=(cx, cy, x_bot - 2.6), size=(3.4, 0.35, 4.6), rot_z_deg=math.degrees(a)))
                self._P(Part("Engine fairing", g, "detail", "white_paint",
                             profile=[(x_bot - 0.3, 1.15), (x_bot - 3.2, 1.25), (x_bot - 6.5, 0.4)],
                             offset=((R - 0.6) * math.cos(a), (R - 0.6) * math.sin(a)), cap_bottom=True))
        _ = L

    # -------------------------------------------------------------------
    def _solid_motor(self, m: EngineSpec, uid: int, share: float, g: str, x_top: float, name: str, *,
                     lateral: float, offset: tuple[float, float], skin: str, nose: bool,
                     length: float | None = None, radius: float | None = None,
                     inert: float | None = None, prop: float | None = None) -> None:
        L = length or m.motor_length
        R = radius or m.diameter / 2
        inert = inert if inert is not None else m.inert_mass          # per motor
        prop_m = prop if prop is not None else m.propellant_mass       # per motor
        x_bot = x_top + L
        nose_len = min(0.12 * L, 2.2 * R) if nose else 0.0
        noz = m.nozzle_length
        case_top = x_top + nose_len
        case_bot = x_bot - noz * 0.6
        case_len = case_bot - case_top
        self.add(Structure(f"{name} case", g, case_top, case_len, R, lateral, m=0.70 * inert, shell=True))
        self.add(Structure(f"{name} forward closure", g, x_top, max(nose_len, 0.05 * L), R, lateral,
                           m=0.15 * inert, cg_frac=0.6, shell=False))
        self.add(Structure(f"{name} nozzle", g, x_bot - noz, noz, R * 0.6, lateral, m=0.15 * inert,
                           cg_frac=0.4, shell=False))
        # grain
        prop_def = self.db.propellants[m.propellant]
        Lg = case_len * 0.92
        Ro = R * 0.94
        rho = prop_def.density
        if prop_m >= rho * math.pi * Ro * Ro * Lg * 0.94:      # would leave no bore -> densify
            rho = prop_m / (math.pi * Ro * Ro * Lg * 0.94)
        gx = case_top + (case_len - Lg) / 2
        grain = SolidGrain(f"{name} grain", g, gx, Lg, Ro, lateral, uid=uid, share=share if prop is None else 1.0,
                           density=rho, propellant=m.propellant)
        self.add(grain)
        self.grains.append((grain, offset, prop_def.color))
        # visuals
        prof = [(x_bot - noz * 0.6, R * 1.04), (case_bot - 0.03 * L, R * 1.04), (case_bot - 0.03 * L, R),
                (case_top, R)]
        if nose:
            og = ogive_profile(0.0, nose_len, R)
            prof += [(case_top - zl, r_) for zl, r_ in og[1:]]
        self._P(Part(name, g, "hull", skin, profile=prof, offset=offset, cap_bottom=True))
        if nose and skin == "srb_white":
            self._P(Part(f"{name} aft skirt", g, "hull", "dark_metal",
                         profile=[(x_bot - noz * 0.6, R * 1.12), (x_bot - noz * 0.6 - 0.06 * L, R * 1.02)],
                         offset=offset))
        re = m.exit_diameter / 2
        self._P(Part(f"{name} nozzle", g, "engine", "engine_metal",
                     profile=[(x_bot - zz, r) for zz, r in bell_profile(0.0, noz, re * 0.8)], offset=offset))
        self.exits.append((uid, g, offset[0], offset[1], x_bot, re * 0.8, "solid"))

    # -------------------------------------------------------------------
    def _fairing_parts(self, Lf: float, Rf: float, r_stage: float, skin: str) -> None:
        nose_len = min(0.42 * Lf, 1.5 * 2 * Rf)
        cyl_bot = Lf
        boat = 0.0
        prof = []
        if Rf > r_stage * 1.05:
            boat = min(1.6, 0.15 * Lf)
            prof.append((Lf, r_stage))
            cyl_bot = Lf - boat
        prof.append((cyl_bot, Rf))
        prof.append((nose_len, Rf))
        og = ogive_profile(0.0, nose_len, Rf)
        prof += [(nose_len - zl, r) for zl, r in og[1:]]
        for k, (a0, a1, side) in enumerate(((0.0, math.pi, (0.0, 1.0)), (math.pi, 2 * math.pi, (0.0, -1.0)))):
            self._P(Part(f"Fairing half {k + 1}", "fairing", "fairing", skin, profile=list(prof),
                         theta=(a0, a1), side=side))

    def _tower_parts(self, Lt: float, Lp: float, Rc: float, style: str) -> None:
        cm_h = min(3.4, Lp * 0.4)
        x_cm_top = Lt
        x_cm_bot = Lt + cm_h
        # protective cover over the capsule
        cover = [(x_cm_bot + 0.1, Rc * 1.03), (x_cm_top - 0.15, Rc * 0.22)]
        self._P(Part("Capsule cover", "fairing", "tower", "white_paint", profile=cover, side=(0.0, 0.0)))
        if style == "apollo":
            self._P(Part("Escape tower truss", "fairing", "tower", "les_red",
                         profile=[(x_cm_top - 0.1, 0.55), (Lt * 0.55, 0.42)]))
            self._P(Part("Escape motor", "fairing", "tower", "white_paint",
                         profile=[(Lt * 0.55, 0.33), (Lt * 0.18, 0.33), (Lt * 0.1, 0.25), (0.0, 0.05)], cap_bottom=True))
        else:
            self._P(Part("Abort tower", "fairing", "tower", "white_paint",
                         profile=[(x_cm_top - 0.1, 0.75), (Lt * 0.62, 0.55), (Lt * 0.55, 0.62),
                                  (Lt * 0.2, 0.62), (Lt * 0.08, 0.35), (0.0, 0.04)], cap_bottom=True))

    def _payload_parts(self, x_top: float, Lp: float, Rp: float, style: str, r_stage: float) -> None:
        x_bot = x_top + Lp
        if style == "starlink":
            n = 10
            h = Lp / n
            for k in range(n):
                z = x_top + (k + 0.5) * h
                self._P(Part(f"Starlink sat {k + 1}", "payload", "payload", "solar_panel", kind="box",
                             center=(0.0, 0.0, z), size=(Rp * 1.5, Rp * 1.1, h * 0.82)))
            self._P(Part("Dispenser", "payload", "payload", "dark_metal",
                         profile=[(x_bot + 0.3, r_stage * 0.9), (x_bot, 0.7)]))
        elif style == "orion":
            sm_h = Lp * 0.48
            cm_h = min(3.4, Lp * 0.4)
            self._P(Part("Spacecraft adapter", "payload", "payload", "white_paint",
                         profile=[(x_bot, r_stage), (x_bot - (Lp - sm_h - cm_h), Rp)]))
            self._P(Part("European service module", "payload", "payload", "silver_foil",
                         profile=[(x_top + cm_h + sm_h, Rp * 0.98), (x_top + cm_h, Rp * 0.98)], cap_top=True))
            self._P(Part("Orion crew module", "payload", "payload", "capsule",
                         profile=[(x_top + cm_h, Rp), (x_top + 0.25, Rp * 0.3), (x_top, Rp * 0.2)], cap_bottom=True))
        elif style == "apollo":
            cm_h = min(3.4, Lp * 0.4)
            sm_h = 7.5
            sla_h = Lp - sm_h - cm_h
            r_cm = 1.95
            self._P(Part("Spacecraft-LM adapter", "payload", "payload", "white_paint",
                         profile=[(x_bot, r_stage), (x_bot - sla_h, r_cm)]))
            self._P(Part("Service module", "payload", "payload", "silver_foil",
                         profile=[(x_top + cm_h + sm_h, r_cm), (x_top + cm_h, r_cm)], cap_top=True))
            self._P(Part("Command module", "payload", "payload", "capsule",
                         profile=[(x_top + cm_h, r_cm), (x_top + 0.25, 0.4), (x_top, 0.3)], cap_bottom=True))
            # lunar module inside the SLA (visible in x-ray)
            self._P(Part("Lunar module", "payload", "payload", "gold_foil", kind="box",
                         center=(0.0, 0.0, x_bot - sla_h * 0.45), size=(3.2, 3.2, sla_h * 0.75)))
        else:
            self._P(Part("Payload adapter", "payload", "payload", "dark_metal",
                         profile=[(x_bot + 0.3, r_stage * 0.85), (x_bot - 0.2, Rp * 0.5)]))
            self._P(Part("Spacecraft", "payload", "payload", "gold_foil", kind="box",
                         center=(0.0, 0.0, x_top + Lp * 0.55), size=(Rp * 1.3, Rp * 1.3, Lp * 0.8)))
            self._P(Part("Solar array (stowed)", "payload", "payload", "solar_panel", kind="box",
                         center=(Rp * 0.7, 0.0, x_top + Lp * 0.55), size=(0.1, Rp * 1.2, Lp * 0.7)))


def build_vehicle(spec: VehicleSpec, db: Database) -> VehicleModel:
    """Build the mass/geometry model of a vehicle."""
    return _Builder(spec, db).build()
