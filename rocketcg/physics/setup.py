"""Helpers to build a ready-to-run simulation from the data file."""
from __future__ import annotations

from ..data.loader import Database, VehicleSpec
from ..massprops.vehicle import VehicleModel, build_vehicle
from .aero import DragModel
from .simulator import SimConfig, SimResult, simulate


def default_config(spec: VehicleSpec, db: Database) -> SimConfig:
    """Simulation settings from the vehicle's ``defaults`` block in the data file."""
    d = spec.defaults
    f = spec.fairing
    lat = float(db.sites.get(spec.site, {}).get("latitude_deg", 28.5))
    return SimConfig(
        pitch_kick_time_s=float(d.get("pitch_kick_time_s", 10.0)),
        pitch_kick_angle_deg=float(d.get("pitch_kick_angle_deg", 2.0)),
        kick_duration_s=float(d.get("kick_duration_s", 10.0)),
        payload_coast_s=float(d.get("payload_coast_s", 10.0)),
        latitude_deg=lat,
        fairing_mode=f.jettison_mode if f else "altitude",
        fairing_altitude_km=f.jettison_altitude_km if f else 110.0,
        fairing_q_Pa=f.jettison_q_Pa if f else 100.0,
    )


def run_vehicle(spec: VehicleSpec, db: Database, config: SimConfig | None = None,
                progress=None) -> SimResult:
    """Build the vehicle model and simulate one ascent."""
    model: VehicleModel = build_vehicle(spec, db)
    cfg = config or default_config(spec, db)
    return simulate(model, cfg, DragModel(db.cd_table), progress)
