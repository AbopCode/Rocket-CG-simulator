"""Sanity check: compare a simulated ascent with the published figures in the data file."""
from __future__ import annotations

from dataclasses import dataclass

from .physics.simulator import SimResult


@dataclass
class SanityRow:
    item: str
    published: float | None
    simulated: float | None
    unit: str
    estimated: bool
    note: str = ""

    @property
    def diff(self) -> float | None:
        if self.published is None or self.simulated is None:
            return None
        return self.simulated - self.published

    @property
    def diff_pct(self) -> float | None:
        if self.diff is None or not self.published:
            return None
        return 100.0 * self.diff / self.published


EVENT_NAMES = {
    "booster_separation": "Booster separation",
    "max_q": "Max-Q",
    "core_ignition": "Core ignition (air-lit)",
    "fairing_jettison": "Fairing / tower jettison",
    "interstage_jettison": "Interstage jettison",
    "stage1_cutoff": "Stage 1 cutoff",
    "stage1_separation": "Stage 1 separation",
    "stage2_cutoff": "Stage 2 cutoff",
    "stage2_separation": "Stage 2 separation",
    "upper_cutoff": "Upper stage cutoff",
    "payload_separation": "Payload separation",
}


def sanity_rows(res: SimResult) -> list[SanityRow]:
    spec = res.model.spec
    rows: list[SanityRow] = []
    m0 = float(res.data["m"][0])
    if spec.published_liftoff_mass:
        sim_m = m0 - (spec.payload.mass if spec.published_mass_excludes_payload else 0.0)
        note = "model mass without payload" if spec.published_mass_excludes_payload else ""
        rows.append(SanityRow("Liftoff mass", spec.published_liftoff_mass / 1000, sim_m / 1000, "t", False, note))
    if spec.published_height:
        rows.append(SanityRow("Vehicle height", spec.published_height, res.model.liftoff_length, "m", False))
    for key, pe in spec.published_events.items():
        ev = res.event(key)
        name = EVENT_NAMES.get(key, key)
        if pe.t_s is not None:
            rows.append(SanityRow(f"{name} time", pe.t_s, ev.t if ev else None, "s", pe.t_est,
                                  "" if ev else "event did not occur"))
        if pe.alt_km is not None:
            rows.append(SanityRow(f"{name} altitude", pe.alt_km, ev.altitude / 1000 if ev else None, "km",
                                  pe.alt_est, "" if ev else "event did not occur"))
    return rows


def sanity_report(res: SimResult) -> str:
    """Plain-text table (printed to the console at the end of each run)."""
    spec = res.model.spec
    lines = [f"Sanity check - {spec.name} ({spec.mission})", "-" * 86,
             f"{'Item':34s}{'Published':>12s}{'Simulated':>12s}{'Diff':>10s}{'Diff %':>9s}  Note"]
    for r in sanity_rows(res):
        pub = f"{r.published:.1f}" if r.published is not None else "-"
        sim = f"{r.simulated:.1f}" if r.simulated is not None else "-"
        dif = f"{r.diff:+.1f}" if r.diff is not None else "-"
        pct = f"{r.diff_pct:+.1f}%" if r.diff_pct is not None else "-"
        note = ("(published value approximate) " if r.estimated else "") + r.note
        lines.append(f"{r.item + ' [' + r.unit + ']':34s}{pub:>12s}{sim:>12s}{dif:>10s}{pct:>9s}  {note}")
    lines.append("-" * 86)
    if res.warnings:
        lines += ["Warnings:"] + [f"  * {w}" for w in res.warnings]
    lines.append("Differences are expected: the model uses a simple gravity turn, constant-throttle liquids and "
                 "skips coast phases.")
    return "\n".join(lines)
