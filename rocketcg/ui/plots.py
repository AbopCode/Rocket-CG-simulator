"""Matplotlib charts embedded in Qt: live time histories and the comparison chart."""
from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from ..physics.simulator import SimResult

EVENT_COLORS = {
    "separation": "#d9534f",
    "jettison": "#8e5bd6",
    "cutoff": "#f0ad4e",
    "ignition": "#3aa655",
    "final": "#222222",
    "info": "#5b8fd6",
}
SHOWN_INFO = {"max_q", "liftoff"}

STYLE = {
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
}


def _marker_events(res: SimResult):
    return [e for e in res.events if e.kind != "info" or e.key in SHOWN_INFO]


class LivePlots(FigureCanvasQTAgg):
    """Six stacked histories with event markers and a moving time cursor."""

    PANELS = (
        ("cg", "Centre of gravity", "m"),
        ("mass_t", "Total mass", "t"),
        ("alt_km", "Altitude", "km"),
        ("speed", "Velocity (inertial)", "m/s"),
        ("accel", "Acceleration", "g"),
        ("q_kPa", "Dynamic pressure", "kPa"),
    )

    def __init__(self, parent=None):
        import matplotlib as mpl
        with mpl.rc_context(STYLE):
            self.fig = Figure(figsize=(5.2, 7.5), dpi=100, layout="constrained")
            super().__init__(self.fig)
            self.axes = self.fig.subplots(3, 2).ravel()
        self.setParent(parent)
        self.cursors = []
        self.res: SimResult | None = None
        self._bg = None

    def set_result(self, res: SimResult) -> None:
        import matplotlib as mpl
        self.res = res
        d = res.data
        t = res.t
        self.cursors = []
        with mpl.rc_context(STYLE):
            for ax, (key, title, unit) in zip(self.axes, self.PANELS):
                ax.clear()
                if key == "cg":
                    ax.plot(t, d["cg"], color="#e0a800", lw=1.8, label="from nose")
                    ax.plot(t, d["cg_from_base"], color="#3b7dd8", lw=1.2, ls="--", label="from base")
                    ax.legend(loc="best", fontsize=7, frameon=False)
                    ax.set_ylabel("station [m]")
                else:
                    ax.plot(t, d[key], color="#3b7dd8", lw=1.5)
                    ax.set_ylabel(unit)
                ax.set_title(title, loc="left")
                ax.set_xlim(0, t[-1])
                for e in _marker_events(res):
                    ax.axvline(e.t, color=EVENT_COLORS.get(e.kind, "#888"), lw=0.8, alpha=0.75, ls=":")
                self.cursors.append(ax.axvline(0.0, color="#d62728", lw=1.3))
            for ax in self.axes[-2:]:
                ax.set_xlabel("time since liftoff [s]")
            # event labels on the CG panel
            ax = self.axes[0]
            ymin, ymax = ax.get_ylim()
            for e in _marker_events(res):
                if e.kind in ("separation", "jettison", "final") or e.key == "max_q":
                    ax.text(e.t, ymax, " " + e.title.replace(" separation", " sep").replace(" jettison", " jett."),
                            rotation=90, va="top", ha="right", fontsize=6.5,
                            color=EVENT_COLORS.get(e.kind, "#555"))
        self.draw()

    def set_time(self, t: float) -> None:
        for c in self.cursors:
            c.set_xdata([t, t])
        self.draw_idle()


class CompareChart(FigureCanvasQTAgg):
    """CG history of two vehicles on one chart."""

    def __init__(self, parent=None):
        import matplotlib as mpl
        with mpl.rc_context(STYLE):
            self.fig = Figure(figsize=(5.2, 7.5), dpi=100, layout="constrained")
            super().__init__(self.fig)
            self.ax1, self.ax2, self.ax3 = self.fig.subplots(3, 1)
        self.setParent(parent)

    def plot(self, results: list[SimResult]) -> None:
        import matplotlib as mpl
        colors = ["#e07b00", "#1f6fd1"]
        with mpl.rc_context(STYLE):
            for ax in (self.ax1, self.ax2, self.ax3):
                ax.clear()
            for res, col in zip(results, colors):
                d = res.data
                name = res.model.spec.name
                L0 = res.model.liftoff_length
                self.ax1.plot(res.t, d["cg_shift"], color=col, lw=1.8, label=name)
                self.ax2.plot(res.t, 100 * d["cg"] / L0, color=col, lw=1.8, label=name)
                self.ax3.plot(res.t, 100 * d["m"] / d["m"][0], color=col, lw=1.5, label=name)
                last_label_t = -1e9
                tmax = max(r.duration for r in results)
                for e in res.events:
                    if e.kind in ("separation", "jettison"):
                        i = res.index_at(e.t)
                        self.ax1.plot([e.t], [d["cg_shift"][i]], "o", ms=4, color=col)
                        if e.t - last_label_t < 0.07 * tmax:
                            continue  # too close to the previous label: marker only
                        last_label_t = e.t
                        self.ax1.annotate(e.title.split()[0], (e.t, d["cg_shift"][i]), fontsize=6.5, color=col,
                                          xytext=(3, 4), textcoords="offset points")
                bo = res.event("booster_burnout") or res.event("booster_separation")
                if bo:
                    self.ax1.axvspan(0, bo.t, color=col, alpha=0.07)
            self.ax1.set_title("CG shift since liftoff  (- = towards the nose)", loc="left")
            self.ax1.set_ylabel("m")
            self.ax1.legend(fontsize=7.5, frameon=False)
            self.ax2.set_title("CG station as % of liftoff length (from nose)", loc="left")
            self.ax2.set_ylabel("%")
            self.ax2.invert_yaxis()
            self.ax3.set_title("Mass remaining", loc="left")
            self.ax3.set_ylabel("% of liftoff mass")
            self.ax3.set_xlabel("time since liftoff [s]")
            self.ax1.text(0.99, 0.02, "shaded: solid boosters burning", transform=self.ax1.transAxes,
                          ha="right", va="bottom", fontsize=7, color="#666")
        self.draw()


def results_rows(res: SimResult) -> list[dict]:
    """Rows for the results table: CG and mass at each event and the shift between events."""
    rows = []
    prev_cg = None
    cg0 = float(res.data["cg"][0])
    for e in res.events:
        if e.kind == "info" and e.key not in ("liftoff", "max_q", "mach_1"):
            continue
        rows.append(dict(
            t=e.t, title=e.title, alt=e.altitude / 1000, speed=e.speed, mass=e.mass_after / 1000,
            cg=e.cg_after, cg_base=e.base_after - e.cg_after, jump=e.cg_jump,
            since_prev=(e.cg_after - prev_cg) if prev_cg is not None else 0.0,
            since_liftoff=e.cg_after - cg0, label=e.label, kind=e.kind))
        prev_cg = e.cg_after
    return rows


def np_safe(x) -> float:
    return float(np.asarray(x))
