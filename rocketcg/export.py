"""Exports: CSV time history (no GUI needed) and MP4 rendering helper."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable

from .physics.simulator import SimResult

COLUMNS = [
    ("t", "time_s", 1.0),
    ("alt_km", "altitude_km", 1.0),
    ("downrange_km", "downrange_km", 1.0),
    ("speed", "inertial_velocity_m_s", 1.0),
    ("vrel", "air_relative_velocity_m_s", 1.0),
    ("mach", "mach", 1.0),
    ("q_kPa", "dynamic_pressure_kPa", 1.0),
    ("accel", "sensed_acceleration_g", 1.0),
    ("F", "thrust_kN", 1e-3),
    ("D", "drag_kN", 1e-3),
    ("mass_t", "total_mass_t", 1.0),
    ("cg", "cg_from_liftoff_nose_m", 1.0),
    ("cg_from_base", "cg_from_current_base_m", 1.0),
    ("cg_shift", "cg_shift_since_liftoff_m", 1.0),
    ("length", "current_length_m", 1.0),
    ("inertia", "pitch_inertia_kg_m2", 1.0),
    ("psi_deg", "thrust_angle_from_vertical_deg", 1.0),
    ("gamma_deg", "flight_path_angle_deg", 1.0),
    ("p", "ambient_pressure_Pa", 1.0),
    ("rho", "air_density_kg_m3", 1.0),
]


def export_csv(res: SimResult, path: str | Path) -> Path:
    """Write the full time history (one row per integration step, plus event rows)."""
    path = Path(path)
    d = res.data
    units = res.model.units
    cfg = res.config
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([f"# Rocket CG Simulator - {res.model.spec.name} ({res.model.spec.mission})"])
        w.writerow([f"# pitch kick {cfg.pitch_kick_angle_deg} deg at {cfg.pitch_kick_time_s} s; "
                    f"earth rotation {'on' if cfg.earth_rotation else 'off'} (lat {cfg.latitude_deg} deg); "
                    f"dt {cfg.dt} s; stations measured from the liftoff nose tip"])
        header = [c[1] for c in COLUMNS] + [f"propellant_{u.name.replace(' ', '_')}_t" for u in units] + ["attached_groups"]
        w.writerow(header)
        for i in range(len(res.t)):
            row = [f"{d[k][i] * s:.6g}" for k, _, s in COLUMNS]
            row += [f"{res.prop[i, u.uid] / 1000:.6g}" for u in units]
            row.append("+".join(sorted(res.attached_set(i))))
            w.writerow(row)
        w.writerow([])
        w.writerow(["# events"])
        w.writerow(["time_s", "event", "altitude_km", "mass_after_t", "cg_before_m", "cg_after_m", "cg_jump_m", "explanation"])
        for e in res.events:
            w.writerow([f"{e.t:.3f}", e.title, f"{e.altitude / 1000:.3f}", f"{e.mass_after / 1000:.3f}",
                        f"{e.cg_before:.3f}", f"{e.cg_after:.3f}", f"{e.cg_jump:+.3f}", e.label])
    return path


def render_movie(scene, path: str | Path, speed: float = 10.0, fps: int = 30,
                 progress: Callable[[float], bool] | None = None) -> Path:
    """Render the ascent to an MP4 file through the scene's plotter.

    ``progress(fraction)`` may return False to cancel.
    """
    import imageio.v2 as imageio

    path = Path(path)
    pl = scene.pl
    writer = imageio.get_writer(str(path), fps=fps, quality=8, macro_block_size=1)
    try:
        t = 0.0
        dt = speed / fps
        t_end = scene.t_max
        while t <= t_end:
            scene.update(t)
            pl.render()
            img = pl.screenshot(return_img=True)
            h, w = img.shape[:2]
            writer.append_data(img[: h - h % 16, : w - w % 16])  # H.264 likes multiples of 16
            t += dt
            if progress and progress(min(1.0, t / t_end)) is False:
                break
    finally:
        writer.close()
    return path
