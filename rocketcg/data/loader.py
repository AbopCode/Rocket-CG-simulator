"""Load the editable YAML data file into typed dataclasses.

Every number in ``rocket_data.yaml`` is stored as ``{v: value, src: "...", est: bool}``.
The loader keeps the plain value in the dataclasses (so the physics code stays
readable) and records the source note of every number in
:attr:`Database.sources`, which the UI shows in its "Data sources" tab.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DATA_FILE = Path(__file__).with_name("rocket_data.yaml")


# --------------------------------------------------------------------------- #
# Dataclasses
# --------------------------------------------------------------------------- #
@dataclass
class SourceRow:
    """One numeric value with its provenance (for the Data sources table)."""

    path: str
    value: Any
    source: str
    estimated: bool


@dataclass
class Propellant:
    key: str
    name: str
    density: float          # kg/m^3
    color: str


@dataclass
class EngineSpec:
    """A liquid engine (per-engine values) or a complete solid motor."""

    key: str
    name: str
    kind: str                       # "liquid" | "solid"
    plume: str                      # kerolox | hydrolox | hypergolic | solid
    thrust_sl: float                # N
    thrust_vac: float               # N
    isp_sl: float                   # s
    isp_vac: float                  # s
    exit_diameter: float            # m
    # liquid-only
    oxidizer: str | None = None
    fuel: str | None = None
    mixture_ratio: float = 0.0      # oxidizer / fuel by mass
    mass: float = 0.0               # engine dry mass, kg
    length: float = 0.0             # m
    # solid-only
    propellant: str | None = None
    propellant_mass: float = 0.0    # kg per motor
    inert_mass: float = 0.0         # kg per motor (case, nozzle, skirts)
    burn_time: float = 0.0          # s
    motor_length: float = 0.0       # m
    diameter: float = 0.0           # m
    nozzle_length: float = 0.0      # m
    thrust_curve: list[list[float]] = field(default_factory=list)


@dataclass
class InterstageSpec:
    name: str
    mass: float
    length: float
    skin: str = "white_paint"
    jettison_after_upper_ignition: float | None = None   # s; None = drops with stage below


@dataclass
class StageSpec:
    name: str
    short: str
    type: str                       # "liquid" | "solid"
    engine: str                     # engine / motor key
    engine_count: int
    propellant_mass: float          # kg (whole stage)
    dry_mass: float                 # kg (whole stage, incl. engines)
    length: float                   # m
    diameter: float                 # m
    burn_time: float                # s (cap)
    ignition_mode: str = "liftoff"  # liftoff | time | after_separation
    ignition_time: float = 0.0      # s (mode == time)
    ignition_delay: float = 0.0     # s after separation of the stage below
    separation_delay: float = 2.0   # s after cutoff
    residual_fraction: float = 0.01
    tank_order: list[str] = field(default_factory=list)
    throttle_steps: list[list[float]] = field(default_factory=lambda: [[0.0, 1.0]])
    skin: str = "white_paint"
    features: list[str] = field(default_factory=list)
    interstage: InterstageSpec | None = None


@dataclass
class BoosterSpec:
    motor: str
    count: int
    separation_delay: float = 1.0
    base_offset: float = 0.0
    skin: str = "srb_white"


@dataclass
class FairingSpec:
    type: str                       # clamshell | tower
    name: str
    mass: float
    length: float
    diameter: float
    jettison_mode: str = "altitude"  # altitude | q
    jettison_altitude_km: float = 110.0
    jettison_q_Pa: float = 100.0
    skin: str = "white_paint"


@dataclass
class PayloadSpec:
    name: str
    style: str
    mass: float
    length: float
    diameter: float


@dataclass
class PublishedEvent:
    key: str
    t_s: float | None = None
    alt_km: float | None = None
    t_est: bool = False
    alt_est: bool = False
    t_src: str = ""
    alt_src: str = ""


@dataclass
class VehicleSpec:
    key: str
    name: str
    mission: str
    site: str
    stages: list[StageSpec]
    fairing: FairingSpec | None
    payload: PayloadSpec
    boosters: BoosterSpec | None = None
    defaults: dict[str, float] = field(default_factory=dict)
    published_liftoff_mass: float | None = None
    published_mass_excludes_payload: bool = False
    published_height: float | None = None
    published_events: dict[str, PublishedEvent] = field(default_factory=dict)

    def copy(self) -> "VehicleSpec":
        return copy.deepcopy(self)


@dataclass
class Database:
    references: dict[str, str]
    propellants: dict[str, Propellant]
    engines: dict[str, EngineSpec]
    vehicles: dict[str, VehicleSpec]
    cd_table: list[list[float]]
    sites: dict[str, dict[str, Any]]
    sources: list[SourceRow] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Parsing helpers
# --------------------------------------------------------------------------- #
class _Reader:
    """Pulls ``{v, src, est}`` values out of the raw YAML and logs their source."""

    def __init__(self) -> None:
        self.rows: list[SourceRow] = []

    def num(self, node: Any, path: str, default: Any = None) -> Any:
        if node is None:
            return default
        if isinstance(node, dict) and "v" in node:
            self.rows.append(SourceRow(path, node["v"], str(node.get("src", "")), bool(node.get("est", False))))
            return node["v"]
        # plain number (allowed for UI defaults); still logged so nothing is hidden
        self.rows.append(SourceRow(path, node, "(no source given)", True))
        return node

    @staticmethod
    def meta(node: Any) -> tuple[str, bool]:
        if isinstance(node, dict):
            return str(node.get("src", "")), bool(node.get("est", False))
        return "", True


def _engine(r: _Reader, key: str, e: dict) -> EngineSpec:
    p = f"engines.{key}"
    spec = EngineSpec(
        key=key, name=e["name"], kind=e["kind"], plume=e.get("plume", "kerolox"),
        thrust_sl=float(r.num(e["thrust_sl_N"], f"{p}.thrust_sl_N")),
        thrust_vac=float(r.num(e["thrust_vac_N"], f"{p}.thrust_vac_N")),
        isp_sl=float(r.num(e["isp_sl_s"], f"{p}.isp_sl_s")),
        isp_vac=float(r.num(e["isp_vac_s"], f"{p}.isp_vac_s")),
        exit_diameter=float(r.num(e["exit_diameter_m"], f"{p}.exit_diameter_m")),
    )
    if spec.kind == "liquid":
        spec.oxidizer = e["oxidizer"]
        spec.fuel = e["fuel"]
        spec.mixture_ratio = float(r.num(e["mixture_ratio"], f"{p}.mixture_ratio"))
        spec.mass = float(r.num(e["mass_kg"], f"{p}.mass_kg"))
        spec.length = float(r.num(e["length_m"], f"{p}.length_m"))
    else:
        spec.propellant = e["propellant"]
        spec.propellant_mass = float(r.num(e["propellant_mass_kg"], f"{p}.propellant_mass_kg"))
        spec.inert_mass = float(r.num(e["inert_mass_kg"], f"{p}.inert_mass_kg"))
        spec.burn_time = float(r.num(e["burn_time_s"], f"{p}.burn_time_s"))
        spec.motor_length = float(r.num(e["length_m"], f"{p}.length_m"))
        spec.diameter = float(r.num(e["diameter_m"], f"{p}.diameter_m"))
        spec.nozzle_length = float(r.num(e.get("nozzle_length_m"), f"{p}.nozzle_length_m", 0.08 * spec.motor_length))
        spec.thrust_curve = [list(map(float, pt)) for pt in r.num(e["thrust_curve"], f"{p}.thrust_curve")]
        spec.length = spec.motor_length
        spec.mass = spec.inert_mass
    return spec


def _stage(r: _Reader, vkey: str, i: int, s: dict) -> StageSpec:
    p = f"vehicles.{vkey}.stages[{i}]"
    ign = s.get("ignition", {"mode": "liftoff"})
    st = StageSpec(
        name=s["name"], short=s.get("short", s["name"]), type=s["type"], engine=s["engine"],
        engine_count=int(s.get("engine_count", 1)),
        propellant_mass=float(r.num(s["propellant_mass_kg"], f"{p}.propellant_mass_kg")),
        dry_mass=float(r.num(s["dry_mass_kg"], f"{p}.dry_mass_kg")),
        length=float(r.num(s["length_m"], f"{p}.length_m")),
        diameter=float(r.num(s["diameter_m"], f"{p}.diameter_m")),
        burn_time=float(r.num(s["burn_time_s"], f"{p}.burn_time_s")),
        ignition_mode=ign.get("mode", "liftoff"),
        separation_delay=float(r.num(s.get("separation_delay_s"), f"{p}.separation_delay_s", 2.0)),
        residual_fraction=float(r.num(s.get("residual_fraction"), f"{p}.residual_fraction", 0.01)),
        tank_order=list(s.get("tank_order", [])),
        skin=s.get("skin", "white_paint"),
        features=list(s.get("features", [])),
    )
    if st.ignition_mode == "time":
        st.ignition_time = float(r.num(ign["time_s"], f"{p}.ignition.time_s"))
    elif st.ignition_mode == "after_separation":
        st.ignition_delay = float(r.num(ign.get("delay_s"), f"{p}.ignition.delay_s", 2.0))
    if "throttle_steps" in s:
        st.throttle_steps = [list(map(float, x)) for x in r.num(s["throttle_steps"], f"{p}.throttle_steps")]
    if "interstage_above" in s:
        it = s["interstage_above"]
        st.interstage = InterstageSpec(
            name=it.get("name", "Interstage"),
            mass=float(r.num(it["mass_kg"], f"{p}.interstage.mass_kg")),
            length=float(r.num(it["length_m"], f"{p}.interstage.length_m")),
            skin=it.get("skin", "white_paint"),
            jettison_after_upper_ignition=(
                float(r.num(it["jettison_after_upper_ignition_s"], f"{p}.interstage.jettison_after_upper_ignition_s"))
                if "jettison_after_upper_ignition_s" in it else None),
        )
    return st


def _vehicle(r: _Reader, key: str, v: dict) -> VehicleSpec:
    p = f"vehicles.{key}"
    stages = [_stage(r, key, i, s) for i, s in enumerate(v["stages"])]
    boosters = None
    if v.get("boosters"):
        b = v["boosters"]
        boosters = BoosterSpec(
            motor=b["motor"], count=int(b.get("count", 2)),
            separation_delay=float(r.num(b.get("separation_delay_s"), f"{p}.boosters.separation_delay_s", 1.0)),
            base_offset=float(r.num(b.get("base_offset_m"), f"{p}.boosters.base_offset_m", 0.0)),
            skin=b.get("skin", "srb_white"),
        )
    fairing = None
    if v.get("fairing"):
        f = v["fairing"]
        j = f.get("jettison", {})
        fairing = FairingSpec(
            type=f.get("type", "clamshell"), name=f.get("name", "Fairing"),
            mass=float(r.num(f["mass_kg"], f"{p}.fairing.mass_kg")),
            length=float(r.num(f["length_m"], f"{p}.fairing.length_m")),
            diameter=float(r.num(f["diameter_m"], f"{p}.fairing.diameter_m")),
            jettison_mode=j.get("mode", "altitude"),
            jettison_altitude_km=float(j.get("altitude_km", 110.0)),
            jettison_q_Pa=float(j.get("q_Pa", 100.0)),
            skin=f.get("skin", "white_paint"),
        )
    pl = v["payload"]
    payload = PayloadSpec(
        name=pl["name"], style=pl.get("style", "satellite"),
        mass=float(r.num(pl["mass_kg"], f"{p}.payload.mass_kg")),
        length=float(r.num(pl["length_m"], f"{p}.payload.length_m")),
        diameter=float(r.num(pl["diameter_m"], f"{p}.payload.diameter_m")),
    )
    pub = v.get("published", {})
    events: dict[str, PublishedEvent] = {}
    for ek, ev in (pub.get("events") or {}).items():
        pe = PublishedEvent(key=ek)
        if "t_s" in ev:
            pe.t_s = float(r.num(ev["t_s"], f"{p}.published.{ek}.t_s"))
            pe.t_src, pe.t_est = r.meta(ev["t_s"])
        if "alt_km" in ev:
            pe.alt_km = float(r.num(ev["alt_km"], f"{p}.published.{ek}.alt_km"))
            pe.alt_src, pe.alt_est = r.meta(ev["alt_km"])
        events[ek] = pe
    lm = pub.get("liftoff_mass_kg")
    return VehicleSpec(
        key=key, name=v["name"], mission=v.get("mission", ""), site=v.get("site", "KSC"),
        stages=stages, fairing=fairing, payload=payload, boosters=boosters,
        defaults=dict(v.get("defaults", {})),
        published_liftoff_mass=float(r.num(lm, f"{p}.published.liftoff_mass_kg")) if lm else None,
        published_mass_excludes_payload=bool(lm.get("excludes_payload", False)) if isinstance(lm, dict) else False,
        published_height=float(r.num(pub.get("height_m"), f"{p}.published.height_m")) if pub.get("height_m") else None,
        published_events=events,
    )


def load_database(path: str | Path | None = None) -> Database:
    """Read the YAML data file and return a :class:`Database`."""
    path = Path(path) if path else DATA_FILE
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    r = _Reader()
    props = {
        k: Propellant(k, p["name"], float(r.num(p["density"], f"propellants.{k}.density")), p.get("color", "#cccccc"))
        for k, p in raw["propellants"].items()
    }
    engines = {k: _engine(r, k, e) for k, e in raw["engines"].items()}
    vehicles = {k: _vehicle(r, k, v) for k, v in raw["vehicles"].items()}
    cd = [list(map(float, x)) for x in r.num(raw["aero"]["cd_vs_mach"], "aero.cd_vs_mach")]
    db = Database(
        references=dict(raw.get("references", {})), propellants=props, engines=engines,
        vehicles=vehicles, cd_table=cd, sites=dict(raw.get("sites", {})), sources=r.rows,
    )
    validate(db)
    return db


def validate(db: Database) -> None:
    """Basic consistency checks so a bad edit to the YAML fails loudly and early."""
    for vk, v in db.vehicles.items():
        if not v.stages:
            raise ValueError(f"{vk}: vehicle needs at least one stage")
        for s in v.stages:
            if s.engine not in db.engines:
                raise ValueError(f"{vk}/{s.name}: unknown engine '{s.engine}'")
            e = db.engines[s.engine]
            if s.type == "liquid":
                for t in s.tank_order:
                    if t not in db.propellants:
                        raise ValueError(f"{vk}/{s.name}: unknown propellant '{t}'")
                if set(s.tank_order) != {e.oxidizer, e.fuel}:
                    raise ValueError(f"{vk}/{s.name}: tank_order {s.tank_order} must list {e.oxidizer} and {e.fuel}")
            for val, nm in ((s.propellant_mass, "propellant"), (s.dry_mass, "dry mass"), (s.length, "length")):
                if val <= 0:
                    raise ValueError(f"{vk}/{s.name}: {nm} must be positive")
        if v.boosters and v.boosters.motor not in db.engines:
            raise ValueError(f"{vk}: unknown booster motor '{v.boosters.motor}'")
