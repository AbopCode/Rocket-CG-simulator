"""2D point-mass ascent simulation with staging events and CG tracking.

Frame: an inertial x-z plane through the Earth's centre.  The launch site
starts at (0, R_E); "up" is the radial direction and "downrange" (east) is
perpendicular to it.

Equations of motion (per unit mass):

    a = (F / m) * thrust_direction  -  (D / m) * v_rel_hat  -  mu * r / |r|^3
    dm_i/dt = -mdot_i            for every burning propulsion unit i

Guidance (deliberately simple, so it can be explained on one slide):

1. Vertical rise until the pitch-over time.
2. Pitch-over kick: the thrust is tilted (ramped over ``kick_duration_s``) to
   the kick angle and held there until the velocity vector catches up.
3. Gravity turn: thrust along the (air-relative) velocity, so gravity slowly
   bends the path over with zero angle of attack.
4. Optional altitude hold above 90 km: if the vehicle would start to fall
   back, the nose is raised just enough to stop the descent (a stand-in for
   real closed-loop guidance).

Integration: fixed-step 4th-order Runge-Kutta.  Every event (burnout,
separation, fairing jettison, ignition...) is a function g(t, y) that is
positive before the event and crosses zero when it happens.  When a sign
change shows up inside a step, the step is shortened (regula falsi) so the
simulation lands exactly on the event, applies it, and records the state
just before and just after - which is why the CG plot shows a clean jump.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ..massprops.vehicle import VehicleModel
from .aero import DragModel
from .atmosphere import G0, atmosphere

MU_EARTH = 3.986004418e14     # m^3/s^2
R_EARTH = 6371000.0           # m (mean radius)
OMEGA_EARTH = 7.2921159e-5    # rad/s

WAIT, BURN, DONE = 0, 1, 2


@dataclass
class SimConfig:
    """User-adjustable simulation settings."""

    pitch_kick_time_s: float = 10.0
    pitch_kick_angle_deg: float = 2.0
    kick_duration_s: float = 10.0
    earth_rotation: bool = False
    latitude_deg: float = 28.5
    dt: float = 0.1
    fairing_mode: str = "altitude"          # altitude | q
    fairing_altitude_km: float = 110.0
    fairing_q_Pa: float = 100.0
    payload_coast_s: float = 10.0
    altitude_hold: bool = True
    max_time_s: float = 4000.0


@dataclass
class SimEvent:
    t: float
    key: str
    title: str
    label: str
    kind: str                     # info | ignition | cutoff | separation | jettison | final
    altitude: float = 0.0
    speed: float = 0.0
    mass_before: float = 0.0
    mass_after: float = 0.0
    cg_before: float = 0.0
    cg_after: float = 0.0
    base_after: float = 0.0
    groups: tuple[str, ...] = ()

    @property
    def cg_jump(self) -> float:
        return self.cg_after - self.cg_before


@dataclass
class SimResult:
    model: VehicleModel
    config: SimConfig
    t: np.ndarray
    data: dict[str, np.ndarray]
    prop: np.ndarray               # (N, n_units) propellant remaining, kg
    thrust_units: np.ndarray       # (N, n_units) thrust of each unit, N
    attached: np.ndarray           # (N,) bit mask of attached groups
    group_bits: dict[str, int]
    events: list[SimEvent]
    warnings: list[str] = field(default_factory=list)
    status: str = "ok"

    def index_at(self, t: float) -> int:
        i = int(np.searchsorted(self.t, t, side="right")) - 1
        return max(0, min(i, len(self.t) - 1))

    def attached_set(self, i: int) -> set[str]:
        mask = int(self.attached[i])
        return {g for g, b in self.group_bits.items() if mask & b}

    def event(self, key: str) -> SimEvent | None:
        for e in self.events:
            if e.key == key:
                return e
        return None

    @property
    def duration(self) -> float:
        return float(self.t[-1])


# --------------------------------------------------------------------------- #
def _fmt_t(mass: float) -> str:
    return f"{mass / 1000:.1f} t"


class Simulator:
    """Runs one ascent for one vehicle model."""

    def __init__(self, model: VehicleModel, config: SimConfig, drag: DragModel):
        self.m = model
        self.cfg = config
        self.drag = drag
        self.units = model.units
        self.nu = len(self.units)
        self.status = [WAIT] * self.nu
        self.t_ign = [0.0] * self.nu
        self.attached: set[str] = set(model.groups)
        self.group_bits = {g: 1 << k for k, g in enumerate(model.groups)}
        self.scheduled: list[tuple[float, str, object]] = []
        self.events: list[SimEvent] = []
        self.warnings: list[str] = []
        self.done = False
        self.status_text = "ok"
        self.kick_logged = False
        self.q_peak = 0.0
        self.w_eff = OMEGA_EARTH * math.cos(math.radians(config.latitude_deg)) if config.earth_rotation else 0.0
        self.kick_t = config.pitch_kick_time_s
        self.kick_a = math.radians(config.pitch_kick_angle_deg)
        self.kick_d = max(0.5, config.kick_duration_s)
        self._refresh()

    # ------------------------------------------------------------------ #
    # Discrete state helpers
    # ------------------------------------------------------------------ #
    def _refresh(self) -> None:
        """Cache what the derivative function needs; called after every event."""
        self.burning = [(u.uid, u, self.t_ign[u.uid]) for u in self.units
                        if self.status[u.uid] == BURN and u.group in self.attached]
        self.prop_uids = [u.uid for u in self.units if u.group in self.attached]
        self.dry = self.m.dry_mass(self.attached)
        self.area = self.m.frontal_area(self.attached)

    def _mp(self, y):
        return self.m.mass_properties(y[4:], self.attached)

    # ------------------------------------------------------------------ #
    # Equations of motion
    # ------------------------------------------------------------------ #
    def thrust_angle(self, t, h, r, ux, uz, ex, ez, vx, vz, vrx, vrz, F, m) -> float:
        """Thrust direction as an angle from local vertical towards downrange (rad)."""
        if t < self.kick_t:
            return 0.0
        psi_k = self.kick_a * min(1.0, (t - self.kick_t) / self.kick_d)
        # velocity used for the gravity turn: air-relative low down, inertial in space
        w = min(1.0, max(0.0, (h - 50e3) / 50e3))
        vr_n = math.hypot(vrx, vrz) or 1.0
        v_n = math.hypot(vx, vz) or 1.0
        rx = (1 - w) * vrx / vr_n + w * vx / v_n
        rz = (1 - w) * vrz / vr_n + w * vz / v_n
        psi_v = math.atan2(rx * ex + rz * ez, rx * ux + rz * uz)
        psi = max(psi_k, psi_v)
        if self.cfg.altitude_hold and h > 90e3 and F > 0:
            v_up = vx * ux + vz * uz
            v_h = vx * ex + vz * ez
            g = MU_EARTH / (r * r)
            s = (g - v_h * v_h / r - v_up / 25.0) * m / F
            gam_cmd = math.asin(max(-1.0, min(math.sin(math.radians(60.0)), s)))
            if gam_cmd > math.pi / 2 - psi:
                psi = math.pi / 2 - gam_cmd
        return psi

    def rhs(self, t: float, y: list[float], aux: bool = False):
        x, z, vx, vz = y[0], y[1], y[2], y[3]
        r = math.hypot(x, z)
        ux, uz = x / r, z / r          # local "up"
        ex, ez = uz, -ux               # local "downrange"
        h = r - R_EARTH
        T_, p, rho, a_snd = atmosphere(h)
        w = self.w_eff                 # atmosphere co-rotates with the Earth
        vrx = vx - w * r * ex
        vrz = vz - w * r * ez
        vrel = math.hypot(vrx, vrz)

        dy = [0.0] * len(y)
        F = 0.0
        thrusts = [0.0] * self.nu if aux else None
        for uid, unit, tig in self.burning:
            if y[4 + uid] > 0.0:
                f, md = unit.performance(p, t - tig)
                F += f
                dy[4 + uid] = -md
                if aux:
                    thrusts[uid] = f
        m = self.dry + sum(max(0.0, y[4 + u]) for u in self.prop_uids)

        psi = self.thrust_angle(t, h, r, ux, uz, ex, ez, vx, vz, vrx, vrz, F, m)
        dx_ = math.sin(psi) * ex + math.cos(psi) * ux
        dz_ = math.sin(psi) * ez + math.cos(psi) * uz

        q = 0.5 * rho * vrel * vrel
        mach = vrel / a_snd
        D = q * self.drag.cd_at(mach) * self.area
        if vrel > 1e-6:
            drx, drz = -vrx / vrel, -vrz / vrel
        else:
            drx = drz = 0.0
        ngx = (F * dx_ + D * drx) / m          # non-gravitational acceleration
        ngz = (F * dz_ + D * drz) / m
        gk = -MU_EARTH / (r ** 3)
        ax = ngx + gk * x
        az = ngz + gk * z
        if h <= 0.0 and t < 60.0 and (ax * ux + az * uz) < 0.0:
            ax = az = 0.0              # still sitting on the pad (T < W)
        dy[0], dy[1], dy[2], dy[3] = vx, vz, ax, az
        if not aux:
            return dy
        v_up = vx * ux + vz * uz
        v_h = vx * ex + vz * ez
        info = dict(h=h, F=F, D=D, q=q, mach=mach, m=m, p=p, rho=rho, psi=psi, vrel=vrel,
                    speed=math.hypot(vx, vz), gamma=math.atan2(v_up, v_h),
                    accel=math.hypot(ngx, ngz) / G0, thrusts=thrusts,
                    downrange=R_EARTH * math.atan2(x, z))
        return dy, info

    def rk4(self, t: float, y: list[float], h: float) -> list[float]:
        k1 = self.rhs(t, y)
        y2 = [yi + 0.5 * h * ki for yi, ki in zip(y, k1)]
        k2 = self.rhs(t + 0.5 * h, y2)
        y3 = [yi + 0.5 * h * ki for yi, ki in zip(y, k2)]
        k3 = self.rhs(t + 0.5 * h, y3)
        y4 = [yi + h * ki for yi, ki in zip(y, k3)]
        k4 = self.rhs(t + h, y4)
        return [yi + h / 6.0 * (a + 2 * b + 2 * c + d) for yi, a, b, c, d in zip(y, k1, k2, k3, k4)]

    # ------------------------------------------------------------------ #
    # Event functions: positive before the event, <= 0 once it happened
    # ------------------------------------------------------------------ #
    def event_functions(self) -> list[tuple[tuple, Callable[[float, list[float]], float]]]:
        fns: list[tuple[tuple, Callable]] = []
        for uid, unit, tig in self.burning:
            res = unit.residual_mass
            fns.append((("deplete", uid), lambda t, y, uid=uid, res=res: y[4 + uid] - res))
            fns.append((("burn_time", uid), lambda t, y, tend=tig + unit.burn_time: tend - t))
        for k, (t_at, _a, _arg) in enumerate(self.scheduled):
            fns.append((("sched", k), lambda t, y, t_at=t_at: t_at - t))
        f = self.m.spec.fairing
        if f and "fairing" in self.attached:
            if self.cfg.fairing_mode == "q":
                if self.q_peak > max(2000.0, 5 * self.cfg.fairing_q_Pa):
                    fns.append((("fairing",), lambda t, y: self._q(y) - self.cfg.fairing_q_Pa))
            else:
                alt = self.cfg.fairing_altitude_km * 1000.0
                fns.append((("fairing",), lambda t, y, alt=alt: alt - (math.hypot(y[0], y[1]) - R_EARTH)))
        if not self.kick_logged:
            fns.append((("kick",), lambda t, y: self.kick_t - t))
        return fns

    def _q(self, y) -> float:
        x, z, vx, vz = y[0], y[1], y[2], y[3]
        r = math.hypot(x, z)
        ex, ez = z / r, -x / r
        vrx = vx - self.w_eff * r * ex
        vrz = vz - self.w_eff * r * ez
        return 0.5 * atmosphere(r - R_EARTH).density * (vrx * vrx + vrz * vrz)

    def _locate(self, g, t, y, h, ga, gb) -> float:
        """Regula falsi (Illinois variant) for the step size that lands on g = 0."""
        a, b = 0.0, h
        side = 0
        for _ in range(40):
            c = (a * gb - b * ga) / (gb - ga) if gb != ga else 0.5 * (a + b)
            c = min(max(c, a), b)
            gc = g(t + c, self.rk4(t, y, c))
            if gc <= 0.0:
                b, gb = c, gc
                if side == -1:
                    ga *= 0.5
                side = -1
            else:
                a, ga = c, gc
                if side == 1:
                    gb *= 0.5
                side = 1
            if b - a < 1e-7 or abs(gb) < 1e-9:
                break
        return b

    # ------------------------------------------------------------------ #
    # Event actions
    # ------------------------------------------------------------------ #
    def _event(self, t, y, key, title, label, kind, before=None, groups=()):
        after = self._mp(y)
        before = before or after
        h = math.hypot(y[0], y[1]) - R_EARTH
        ev = SimEvent(t, key, title, label, kind, h, math.hypot(y[2], y[3]),
                      before.mass, after.mass, before.cg, after.cg,
                      self.m.base_station(self.attached), tuple(groups))
        self.events.append(ev)
        return ev

    def _stage_key(self, i: int) -> str:
        return f"stage{i + 1}"

    def ignite(self, t, y, uid: int) -> None:
        u = self.units[uid]
        if u.group not in self.attached or self.status[uid] != WAIT:
            return
        self.status[uid] = BURN
        self.t_ign[uid] = t
        if u.stage_index < 0:
            key, title = "booster_ignition", f"{u.name} ignition"
            label = "Solid boosters ignite - once lit they cannot be throttled or shut down."
        else:
            i = u.stage_index
            st = self.m.spec.stages[i]
            key = "core_ignition" if (i == 0 and t > 0) else f"{self._stage_key(i)}_ignition"
            title = f"{st.short} ignition"
            if t > 0 and i == 0:
                label = f"{st.short} engines light in flight (air-lit) while the boosters are still burning."
            elif t > 0:
                label = f"{st.short} lights its {u.count} x {u.engine.name.split('(')[0].strip()} - liquid propellant starts draining from the bottom of each tank."
            else:
                label = f"{st.short} ignites at liftoff."
            # an interstage that is jettisoned a fixed time after this ignition
            if i > 0:
                lower = self.m.spec.stages[i - 1]
                if lower.interstage and lower.interstage.jettison_after_upper_ignition is not None:
                    self.scheduled.append((t + lower.interstage.jettison_after_upper_ignition,
                                           "separate", f"interstage{i - 1}"))
        if t > 0:
            self._event(t, y, key, title, label, "ignition")

    def cutoff(self, t, y, uid: int, reason: str) -> None:
        if self.status[uid] != BURN:
            return
        self.status[uid] = DONE
        u = self.units[uid]
        left = max(0.0, y[4 + uid])
        why = "propellant depleted" if reason == "deplete" else "planned burn time reached"
        if u.stage_index < 0:
            self._event(t, y, "booster_burnout", "Booster burnout",
                        f"{u.name.split(' x ')[0]} boosters burn out ({why}): the grains are used up, the cases are now dead weight.",
                        "cutoff")
            self.scheduled.append((t + self.m.spec.boosters.separation_delay, "separate", "boosters"))
            return
        i = u.stage_index
        st = self.m.spec.stages[i]
        last = i == len(self.m.spec.stages) - 1
        res_txt = f" ({_fmt_t(left)} left in the tanks)" if left > 50 else ""
        if last:
            self._event(t, y, "upper_cutoff", f"{st.short} cutoff",
                        f"{st.short} engine cutoff - {why}{res_txt}. The vehicle now coasts to payload release.",
                        "cutoff")
            self.scheduled.append((t + self.cfg.payload_coast_s, "payload_sep", None))
        else:
            name = "MECO" if i == 0 else f"{st.short} cutoff"
            self._event(t, y, f"{self._stage_key(i)}_cutoff", name,
                        f"{st.short} cutoff - {why}{res_txt}.", "cutoff")
            self.scheduled.append((t + st.separation_delay, "separate", self.m.stage_groups[i]))

    def separate(self, t, y, group: str) -> None:
        if group not in self.attached:
            return
        before = self._mp(y)
        drop = {group}
        if group == "stage0":
            drop |= {g for g in ("boosters",) if g in self.attached}
        if group.startswith("stage"):
            i = int(group[5:])
            # a separately-jettisoned interstage (e.g. Saturn V S-IC/S-II) stays on the
            # stage above; anything else listed for this stage goes with it
            ig = self.m.interstage_groups[i]
            if ig and ig in self.attached and not ig.startswith("interstage"):
                drop.add(ig)
        prop = y[4:]
        dropped = sum(self.m.group_mass(g, prop) for g in drop)
        residual = sum(self.m.group_propellant(g, prop) for g in drop)
        part_cg = (sum(c.mass(prop) * c.cg(prop) for c in self.m.components if c.group in drop) / dropped
                   if dropped > 0 else before.cg)
        for u in self.units:
            if u.group in drop:
                self.status[u.uid] = DONE
        self.attached -= drop
        self._refresh()
        after = self._mp(y)
        dcg = after.cg - before.cg
        where = "below (aft of)" if part_cg > before.cg else "above (forward of)"
        towards = "towards the nose" if dcg < 0 else "towards the tail"
        res_txt = (f", incl. {_fmt_t(residual)} unburnt propellant" if residual > 500 and group != "boosters" else "")
        if group == "boosters":
            key, title, what = "booster_separation", "Booster separation", f"Spent boosters ({_fmt_t(dropped)}{res_txt})"
        elif group.startswith("interstage"):
            key, title, what = "interstage_jettison", "Interstage jettison", f"{self.m.groups[group].title} ({_fmt_t(dropped)})"
        else:
            i = int(group[5:])
            st = self.m.spec.stages[i]
            key = f"{self._stage_key(i)}_separation"
            title = f"{st.short} separation"
            what = f"Spent {st.short} stage ({_fmt_t(dropped)}{res_txt})"
            nxt = i + 1
            if nxt < len(self.m.spec.stages):
                ns = self.m.spec.stages[nxt]
                if ns.ignition_mode == "after_separation":
                    self.scheduled.append((t + ns.ignition_delay, "ignite", self.m.stage_units[nxt]))
        verb = "drop" if group == "boosters" else "drops"
        label = (f"{what} {verb} away. Its mass sat {where} the CG, so the CG jumps "
                 f"{abs(dcg):.2f} m {towards}.")
        self._event(t, y, key, title, label, "separation", before, tuple(sorted(drop)))

    def jettison_fairing(self, t, y, note: str = "") -> None:
        if "fairing" not in self.attached:
            return
        before = self._mp(y)
        f = self.m.spec.fairing
        self.attached.discard("fairing")
        self._refresh()
        after = self._mp(y)
        dcg = after.cg - before.cg
        h = (math.hypot(y[0], y[1]) - R_EARTH) / 1000
        towards = "towards the tail" if dcg > 0 else "towards the nose"
        what = "Launch escape tower" if f.type == "tower" else "Payload fairing"
        label = (f"{what} ({_fmt_t(f.mass)}) jettisoned at {h:.0f} km{note}: mass removed from the very top, "
                 f"so the CG moves {abs(dcg):.2f} m {towards}.")
        self._event(t, y, "fairing_jettison", f"{what} jettison", label, "jettison", before, ("fairing",))

    def payload_sep(self, t, y) -> None:
        if "fairing" in self.attached:
            self.jettison_fairing(t, y, " (forced: still attached at payload release)")
        before = self._mp(y)
        self.attached.discard("payload")
        self._refresh()
        after = self._mp(y)
        pl = self.m.spec.payload
        label = (f"{pl.name} ({_fmt_t(pl.mass)}) released. The spent upper stage's own CG is "
                 f"{abs(after.cg - before.cg):.2f} m further aft. Simulation ends.")
        self._event(t, y, "payload_separation", "Payload separation", label, "final", before, ("payload",))
        self.done = True

    def apply(self, key: tuple, t: float, y: list[float]) -> None:
        kind = key[0]
        if kind in ("deplete", "burn_time"):
            self.cutoff(t, y, key[1], kind)
        elif kind == "sched":
            # executed via the scheduled list (indices shift), handled in run()
            pass
        elif kind == "fairing":
            self.jettison_fairing(t, y)
        elif kind == "kick":
            self.kick_logged = True
            self._event(t, y, "pitch_over", "Pitch-over",
                        f"Pitch-over kick: the vehicle tilts {self.cfg.pitch_kick_angle_deg:.1f} deg downrange; "
                        f"from here gravity bends the path (gravity turn).", "info")

    def _do(self, action: str, arg, t: float, y: list[float]) -> None:
        if action == "ignite":
            self.ignite(t, y, arg)
        elif action == "separate":
            self.separate(t, y, arg)
        elif action == "payload_sep" and not self.done:
            self.payload_sep(t, y)

    # ------------------------------------------------------------------ #
    # Main loop
    # ------------------------------------------------------------------ #
    def run(self, progress: Callable[[float], None] | None = None) -> SimResult:
        cfg = self.cfg
        y = [0.0, R_EARTH, self.w_eff * R_EARTH, 0.0] + self.m.initial_propellant()
        t = 0.0
        rec: dict[str, list] = {k: [] for k in (
            "t", "h", "downrange", "speed", "vrel", "mach", "q", "F", "D", "m", "accel", "psi", "gamma",
            "p", "rho", "cg", "inertia", "base", "top", "x", "z")}
        prop_rec: list[list[float]] = []
        thr_rec: list[list[float]] = []
        att_rec: list[int] = []

        def record():
            _, info = self.rhs(t, y, aux=True)
            mp = self._mp(y)
            self.q_peak = max(self.q_peak, info["q"])
            rec["t"].append(t)
            for k in ("h", "downrange", "speed", "vrel", "mach", "q", "F", "D", "accel", "psi", "gamma", "p", "rho"):
                rec[k].append(info[k])
            rec["m"].append(mp.mass)
            rec["cg"].append(mp.cg)
            rec["inertia"].append(mp.inertia)
            rec["base"].append(self.m.base_station(self.attached))
            rec["top"].append(self.m.top_station(self.attached))
            rec["x"].append(y[0])
            rec["z"].append(y[1])
            prop_rec.append([max(0.0, v) for v in y[4:]])
            thr_rec.append(info["thrusts"])
            att_rec.append(sum(self.group_bits[g] for g in self.attached))

        # liftoff
        for u in self.units:
            st_mode = "liftoff" if u.stage_index < 0 else self.m.spec.stages[u.stage_index].ignition_mode
            if st_mode == "liftoff":
                self.ignite(t, y, u.uid)
            elif st_mode == "time":
                self.scheduled.append((self.m.spec.stages[u.stage_index].ignition_time, "ignite", u.uid))
        self._refresh()
        mp0 = self._mp(y)
        _, info0 = self.rhs(0.0, y, aux=True)
        tw = info0["F"] / (mp0.mass * G0)
        self._event(0.0, y, "liftoff", "Liftoff",
                    f"Liftoff: {_fmt_t(mp0.mass)}, thrust-to-weight {tw:.2f}. CG starts {mp0.cg:.2f} m from the nose.",
                    "info")
        if tw < 1.0:
            self.warnings.append(f"Thrust-to-weight at liftoff is {tw:.2f} (< 1): the vehicle cannot lift off.")
        record()

        last_prog = 0.0
        while t < cfg.max_time_s and not self.done:
            due = [s_ for s_ in self.scheduled if s_[0] <= t + 1e-12]     # zero-delay actions
            if due:
                self.scheduled = [s_ for s_ in self.scheduled if s_[0] > t + 1e-12]
                for _t_at, action, arg in sorted(due, key=lambda a: a[0]):
                    self._do(action, arg, t, y)
                self._refresh()
                record()
                continue
            h = cfg.dt
            fns = self.event_functions()
            g0 = [g(t, y) for _, g in fns]
            y1 = self.rk4(t, y, h)
            g1 = [g(t + h, y1) for _, g in fns]
            hits = [k for k in range(len(fns)) if g0[k] > 0.0 and g1[k] <= 0.0]
            if not hits:
                t += h
                y = y1
                record()
            else:
                taus = {k: self._locate(fns[k][1], t, y, h, g0[k], g1[k]) for k in hits}
                tau = min(taus.values())
                y = self.rk4(t, y, tau)
                t += tau
                record()                       # state just before the event(s)
                fired = [k for k in hits if fns[k][1](t, y) <= 1e-9 or taus[k] <= tau + 1e-9]
                sched_fired = sorted((fns[k][0][1] for k in fired if fns[k][0][0] == "sched"), reverse=True)
                actions = [self.scheduled.pop(i) for i in sched_fired]
                for k in fired:
                    if fns[k][0][0] != "sched":
                        self.apply(fns[k][0], t, y)
                for _t_at, action, arg in sorted(actions, key=lambda a: a[0]):
                    self._do(action, arg, t, y)
                self._refresh()
                record()                       # state just after (shows the CG jump)
            hh = math.hypot(y[0], y[1]) - R_EARTH
            if t > 5.0 and hh < -10.0:
                self.status_text = "impact"
                self.warnings.append("The vehicle fell back to Earth - try a smaller pitch-over angle or a later kick.")
                self._event(t, y, "impact", "Trajectory failed", "Vehicle hit the ground: guidance settings too aggressive.", "final")
                break
            if (not self.burning and not self.scheduled and not self.done
                    and all(s != WAIT or self.units[i].group not in self.attached for i, s in enumerate(self.status))):
                # nothing left to happen: release payload now
                self.payload_sep(t, y)
                record()
            if progress and t - last_prog > 20:
                last_prog = t
                progress(t)
        if t >= cfg.max_time_s and not self.done:
            self.status_text = "timeout"
            self.warnings.append("Maximum simulation time reached before payload separation.")

        data = {k: np.asarray(v, dtype=float) for k, v in rec.items()}
        self._post_process(data)
        return SimResult(self.m, cfg, data["t"], data, np.asarray(prop_rec), np.asarray(thr_rec),
                         np.asarray(att_rec, dtype=np.int64), dict(self.group_bits), self.events,
                         self.warnings, self.status_text)

    # ------------------------------------------------------------------ #
    def _post_process(self, d: dict[str, np.ndarray]) -> None:
        d["alt_km"] = d["h"] / 1000.0
        d["downrange_km"] = d["downrange"] / 1000.0
        d["q_kPa"] = d["q"] / 1000.0
        d["mass_t"] = d["m"] / 1000.0
        d["cg_shift"] = d["cg"] - d["cg"][0]
        d["cg_from_base"] = d["base"] - d["cg"]
        d["length"] = d["base"] - d["top"]
        d["psi_deg"] = np.degrees(d["psi"])
        d["gamma_deg"] = np.degrees(d["gamma"])
        # Max-Q and Mach 1 are found afterwards from the recorded history
        i = int(np.argmax(d["q"]))
        mp = (d["m"][i], d["cg"][i])
        self.events.append(SimEvent(
            float(d["t"][i]), "max_q", "Max-Q",
            f"Maximum dynamic pressure {d['q'][i] / 1000:.1f} kPa at {d['h'][i] / 1000:.1f} km, Mach {d['mach'][i]:.2f}: "
            f"the highest aerodynamic load on the structure.", "info",
            float(d["h"][i]), float(d["speed"][i]), mp[0], mp[0], mp[1], mp[1], float(d["base"][i])))
        sup = np.nonzero(d["mach"] >= 1.0)[0]
        if len(sup):
            j = int(sup[0])
            self.events.append(SimEvent(
                float(d["t"][j]), "mach_1", "Mach 1", "The vehicle goes supersonic (transonic drag peak).", "info",
                float(d["h"][j]), float(d["speed"][j]), d["m"][j], d["m"][j], d["cg"][j], d["cg"][j], float(d["base"][j])))
        order = {"info": 0, "cutoff": 1, "separation": 2, "jettison": 2, "ignition": 3, "final": 4}
        self.events.sort(key=lambda e: (e.t, order.get(e.kind, 2)))


def simulate(model: VehicleModel, config: SimConfig, drag: DragModel,
             progress: Callable[[float], None] | None = None) -> SimResult:
    """Convenience wrapper: run one ascent and return the result."""
    return Simulator(model, config, drag).run(progress)
