"""The 3D scene: vehicle, plumes, CG marker, x-ray internals, sky and HUD.

The vehicle is drawn in its body frame (z up the axis, z = 0 at the lowest
point at liftoff) and tilted by the flight attitude about a fixed pivot.
Everything is driven by :meth:`RocketScene.update`, which takes a time and
looks the state up in the pre-computed :class:`SimResult`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import textwrap

import numpy as np
import pyvista as pv
import vtk

from ..massprops.vehicle import Part, VehicleModel
from ..physics.atmosphere import G0, P0
from ..physics.simulator import SimResult
from . import materials as mat
from . import meshes as ms
from . import textures as tx

POST_ROLL_S = 12.0          # keep animating this long after payload separation
CG_COLOR = "#ffd21f"
CG_GHOST = "#9fe7ff"


# --------------------------------------------------------------------------- #
# small matrix helpers (4x4 homogeneous)
# --------------------------------------------------------------------------- #
def T(x=0.0, y=0.0, z=0.0) -> np.ndarray:
    m = np.eye(4)
    m[:3, 3] = (x, y, z)
    return m


def S(sx=1.0, sy=1.0, sz=1.0) -> np.ndarray:
    return np.diag([sx, sy, sz, 1.0])


def Rx(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    m = np.eye(4)
    m[1:3, 1:3] = [[c, -s], [s, c]]
    return m


def R_axis(axis, ang: float) -> np.ndarray:
    k = np.asarray(axis, dtype=float)
    n = np.linalg.norm(k)
    if n < 1e-12 or abs(ang) < 1e-12:
        return np.eye(4)
    k = k / n
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    R = np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K
    m = np.eye(4)
    m[:3, :3] = R
    return m


def _lerp_color(a: str, b: str, f: float) -> tuple[float, float, float]:
    ca = np.array(pv.Color(a).float_rgb)
    cb = np.array(pv.Color(b).float_rgb)
    return tuple(ca + (cb - ca) * float(np.clip(f, 0, 1)))


SKY = [  # altitude km, bottom colour, top colour
    (0.0, "#d6e6f3", "#4f8fd6"),
    (8.0, "#a9c9ea", "#2b62b4"),
    (25.0, "#6a93c9", "#10306b"),
    (50.0, "#335a93", "#050f2c"),
    (90.0, "#16305a", "#01030c"),
    (200.0, "#0b1a36", "#000004"),
]


def sky_colors(alt_km: float):
    for (h0, b0, t0), (h1, b1, t1) in zip(SKY[:-1], SKY[1:]):
        if alt_km <= h1:
            f = (alt_km - h0) / (h1 - h0)
            return _lerp_color(b0, b1, f), _lerp_color(t0, t1, f)
    return pv.Color(SKY[-1][1]).float_rgb, pv.Color(SKY[-1][2]).float_rgb


# --------------------------------------------------------------------------- #
@dataclass
class VActor:
    actor: vtk.vtkActor
    group: str
    role: str
    base: np.ndarray = field(default_factory=lambda: np.eye(4))
    opacity: float = 1.0
    xray_opacity: float | None = 0.14


class _Label:
    """Billboard text that always faces the camera."""

    def __init__(self, renderer, text="", size=18, color="white", bold=True):
        self.a = vtk.vtkBillboardTextActor3D()
        self.a.SetInput(text)
        p = self.a.GetTextProperty()
        p.SetFontSize(size)
        p.SetColor(pv.Color(color).float_rgb)
        p.SetBold(bold)
        p.SetShadow(True)
        p.SetJustificationToLeft()
        p.SetVerticalJustificationToCentered()
        renderer.AddActor(self.a)

    def set(self, pos, text=None, visible=True):
        self.a.SetPosition(*pos)
        if text is not None:
            self.a.SetInput(text)
        self.a.SetVisibility(bool(visible))


class _HudText:
    def __init__(self, renderer, x, y, size=15, color="white", just="left", bold=False, bg=None, bg_op=0.0):
        self.a = vtk.vtkTextActor()
        p = self.a.GetTextProperty()
        p.SetFontSize(size)
        p.SetColor(pv.Color(color).float_rgb)
        p.SetBold(bold)
        p.SetFontFamilyToArial()
        p.SetShadow(bg is None)
        if just == "right":
            p.SetJustificationToRight()
        elif just == "center":
            p.SetJustificationToCentered()
        p.SetVerticalJustificationToTop()
        if bg:
            p.SetBackgroundColor(pv.Color(bg).float_rgb)
            p.SetBackgroundOpacity(bg_op)
            p.SetFrame(False)
        self.a.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
        self.a.GetPositionCoordinate().SetValue(x, y)
        renderer.AddViewProp(self.a)

    def set(self, text: str, opacity: float = 1.0):
        self.a.SetInput(text)
        self.a.GetTextProperty().SetOpacity(opacity)
        bg = self.a.GetTextProperty().GetBackgroundOpacity()
        if bg > 0:
            self.a.GetTextProperty().SetBackgroundOpacity(min(0.6, 0.6 * opacity))


# --------------------------------------------------------------------------- #
class RocketScene:
    """Builds and animates the 3D view inside a PyVista plotter."""

    QUALITIES = ("high", "medium", "basic")

    def __init__(self, plotter: pv.Plotter, quality: str = "high"):
        self.pl = plotter
        self.quality = quality if quality in self.QUALITIES else "high"
        self.res: SimResult | None = None
        self.model: VehicleModel | None = None
        self.actors: list[VActor] = []
        self.xray = False
        self.show_tilt = True
        self.show_ruler = True
        self.show_plumes = True
        self.camera_mode = "side"
        self._cam_state = None
        self._rng = np.random.default_rng(1)
        self._env_ok = False
        self._setup_world()

    # ------------------------------------------------------------------ #
    # World: lights, environment, ground, stars, HUD
    # ------------------------------------------------------------------ #
    @property
    def pbr(self) -> bool:
        return self.quality in ("high", "medium")

    def _setup_world(self) -> None:
        pl = self.pl
        pl.remove_all_lights()
        sun_int = 3.4 if self.pbr else 1.0
        self.sun = pv.Light(position=(400.0, 330.0, 300.0), focal_point=(0, 0, 0), color="#fff3dc",
                            intensity=sun_int, light_type="scene light")
        self.sun.positional = False
        fill = pv.Light(position=(500.0, -260.0, 60.0), focal_point=(0, 0, 0), color="#a8c8ff",
                        intensity=0.55 if self.pbr else 0.35, light_type="scene light")
        fill.positional = False
        pl.add_light(self.sun)
        pl.add_light(fill)
        if self.pbr:
            try:
                cube = pv.Texture()
                cube.cube_map = True          # must be set before the six faces are connected
                for i, face in enumerate(tx.environment_faces(128)):
                    cube.SetInputDataObject(i, pv.Texture(np.ascontiguousarray(face)).to_image())
                cube.mipmap = True
                cube.interpolate = True
                pl.set_environment_texture(cube, is_srgb=True, show_background=False)
                self._env_ok = True
            except Exception as exc:   # pragma: no cover - depends on GPU / VTK build
                print(f"[render] environment texture unavailable: {exc}")
        if self.quality == "high":
            # screen-space ambient occlusion: soft contact shadows in creases and
            # between boosters and core (VTK's shadow-map pass darkens PBR scenes)
            try:
                pl.enable_ssao(radius=1.2, bias=0.02, kernel_size=64, blur=True)
            except Exception as exc:   # pragma: no cover
                print(f"[render] SSAO unavailable: {exc}")
        try:
            pl.enable_depth_peeling(number_of_peels=6, occlusion_ratio=0.0)
        except Exception:
            pass
        try:
            pl.enable_anti_aliasing("fxaa")
        except Exception:
            pass

        # ground + launch pad
        g = ms.ground_plane(3000.0)
        gtex = pv.Texture(np.ascontiguousarray(tx.ground_texture(1024)[::-1]))
        self.ground = pl.add_mesh(g, texture=gtex, smooth_shading=False, ambient=0.25, diffuse=0.8,
                                  specular=0.0, name="ground")
        self.pad_actors = []
        self.stars = pl.add_mesh(ms.stars(), scalars="rgba", rgba=True, ambient=1.0, diffuse=0.0,
                                 specular=0.0, show_scalar_bar=False, name="stars")
        self.sky_set(0.0)

        # HUD
        r = pl.renderer
        self.hud_left = _HudText(r, 0.012, 0.935, 15, "white", bold=False, bg="#000000", bg_op=0.35)
        self.hud_right = _HudText(r, 0.988, 0.935, 15, "white", "right", bg="#000000", bg_op=0.35)
        self.hud_title = _HudText(r, 0.5, 0.985, 19, "white", "center", bold=True)
        self.banner = _HudText(r, 0.5, 0.165, 17, "#ffe38a", "center", bold=True, bg="#000000", bg_op=0.55)
        self.banner2 = _HudText(r, 0.5, 0.115, 14, "white", "center", bg="#000000", bg_op=0.55)

    def sky_set(self, alt_km: float) -> None:
        bottom, top = sky_colors(alt_km)
        self.pl.set_background(bottom, top=top)
        self.stars.GetProperty().SetOpacity(float(np.clip((alt_km - 25.0) / 60.0, 0.0, 1.0)))

    # ------------------------------------------------------------------ #
    # Vehicle construction
    # ------------------------------------------------------------------ #
    def clear_vehicle(self) -> None:
        for va in self.actors:
            self.pl.remove_actor(va.actor, render=False)
        for lab in getattr(self, "_labels", []):
            self.pl.renderer.RemoveActor(lab.a)
        for a in self.pad_actors:
            self.pl.remove_actor(a, render=False)
        self.actors = []
        self._labels = []
        self.pad_actors = []
        self.plumes = []
        self.tank_actors = []
        self.grain_actors = []

    def _add(self, mesh, group, role, base=None, xray_opacity=0.14, **kw) -> VActor:
        tex = kw.pop("texture", None) if kw.get("pbr") else None
        actor = self.pl.add_mesh(mesh, reset_camera=False, render=False, show_scalar_bar=False, **kw)
        if tex is not None:
            # PBR materials read their colour from the base-colour texture slot
            tex.SetUseSRGBColorSpace(True)
            actor.GetProperty().SetBaseColorTexture(tex)
        va = VActor(actor, group, role, np.eye(4) if base is None else base,
                    float(kw.get("opacity", 1.0)), xray_opacity)
        self.actors.append(va)
        return va

    def _part_mesh(self, p: Part) -> pv.PolyData:
        m = mat.get(p.skin)
        if p.kind == "box":
            return ms.box(p.center, p.size, p.rot_z_deg)
        return ms.revolve(p.profile, p.theta, 72 if p.role in ("hull", "fairing") else 40, p.offset,
                          p.cap_top, p.cap_bottom, m.uv, m.tile_m)

    def load(self, res: SimResult) -> None:
        """Build all vehicle actors for a simulation result."""
        self.clear_vehicle()
        self.res = res
        self.model = model = res.model
        pbr = self.pbr
        textured = self.quality != "basic" or True
        L = model.z_ref
        self.pivot = L * 0.5

        # hull / engines / payload parts
        for p in model.parts:
            mesh = self._part_mesh(p)
            kw = mat.mesh_kwargs(p.skin, pbr, textured)
            xo = 0.14 if p.role in ("hull", "fairing", "tower", "detail") else (None if p.role == "payload" else 0.5)
            va = self._add(mesh, p.group, p.role, xray_opacity=xo, **kw)
            va.side = p.side  # type: ignore[attr-defined]

        # launch pad (only near the ground)
        rmax = model.max_diameter_core / 2 + (model.booster_area > 0) * 4.0
        mount = pv.Cube(center=(0, 0, -2.0), x_length=rmax * 2.6, y_length=rmax * 2.6, z_length=4.0)
        tower_x = -(rmax + 14.0)
        tower = pv.Cube(center=(tower_x, 0, L * 0.45 - 2), x_length=7, y_length=7, z_length=L * 0.95)
        arm = pv.Cube(center=(tower_x * 0.55, 0, L * 0.78), x_length=abs(tower_x) * 0.9, y_length=2.5, z_length=2.0)
        pad = pv.Disc(center=(0, 0, 0.05), inner=0.0, outer=rmax * 6 + 25, normal=(0, 0, 1), c_res=64)
        for mesh, skin in ((mount, "dark_metal"), (tower, "les_red"), (arm, "dark_metal"), (pad, "light_concrete")):
            a = self.pl.add_mesh(mesh, reset_camera=False, render=False, **mat.mesh_kwargs(skin, pbr, False))
            self.pad_actors.append(a)

        # plumes
        self.plumes = []
        for ex in model.exits:
            pl_ = ms.Plume(ex.plume)
            base = T(ex.x, ex.y, ex.z) @ S(ex.radius, ex.radius, ex.radius)
            va = self._add(pl_.mesh, ex.group, "plume", base, xray_opacity=None, scalars="rgba", rgba=True,
                           ambient=1.0, diffuse=0.0, specular=0.0, smooth_shading=True)
            smoke = None
            if ex.plume == "solid":
                sm = ms.Smoke()
                sbase = T(ex.x, ex.y, ex.z - ex.radius * 26) @ S(ex.radius, ex.radius, ex.radius * 2.5)
                smoke = (sm, self._add(sm.mesh, ex.group, "plume", sbase, xray_opacity=None, scalars="rgba",
                                       rgba=True, ambient=1.0, diffuse=0.0, specular=0.0))
            unit = model.units[ex.uid]
            self.plumes.append((ex, pl_, va, smoke, unit.nominal_thrust_vac() / max(1, unit.count)))

        # x-ray internals: tanks and grains
        cyl = ms.unit_cylinder()
        self.tank_actors = []
        for tg in model.tanks:
            tk = tg.tank
            r = tk.radius * 0.97
            shell = self._add(cyl.copy(), tk.group, "xray", T(0, 0, tg.z_bottom) @ S(r, r, tk.length),
                              xray_opacity=None, color=tg.color, opacity=0.13, smooth_shading=True,
                              ambient=0.4, specular=0.0)
            liquid = self._add(cyl.copy(), tk.group, "xray", np.eye(4), xray_opacity=None, color=tg.color,
                               opacity=0.88, smooth_shading=True, ambient=0.45, diffuse=0.7, specular=0.4)
            self.tank_actors.append((tg, shell, liquid, r))
        self.grain_actors = []
        for gg in model.grains:
            an = ms.Annulus()
            gr = gg.grain
            base = T(gg.offset[0], gg.offset[1], gg.z_bottom) @ S(gr.radius, gr.radius, gr.length)
            va = self._add(an.mesh, gr.group, "xray", base, xray_opacity=None, color=gg.color, opacity=0.95,
                           smooth_shading=False, ambient=0.35)
            self.grain_actors.append((gg, an, va))

        # CG marker: glowing core, halo, ring on the hull, pin + label, ghost ring at liftoff CG
        sph = pv.Sphere(radius=1.0, theta_resolution=32, phi_resolution=32)
        self.cg_core = self._add(sph, "_cg", "cg", xray_opacity=None, color=CG_COLOR, ambient=1.0, diffuse=0.0, specular=0.0)
        self.cg_halo1 = self._add(sph.copy(), "_cg", "cg", xray_opacity=None, color="#ffb300", opacity=0.30, ambient=1.0, diffuse=0.0, specular=0.0)
        self.cg_halo2 = self._add(sph.copy(), "_cg", "cg", xray_opacity=None, color="#ff8c00", opacity=0.12, ambient=1.0, diffuse=0.0, specular=0.0)
        torus = pv.ParametricTorus(ringradius=1.0, crosssectionradius=0.045)
        self.cg_ring = self._add(torus, "_cg", "cg", xray_opacity=None, color=CG_COLOR, ambient=1.0, diffuse=0.0, specular=0.0)
        self.cg_ghost = self._add(torus.copy(), "_cg", "cg", xray_opacity=None, color=CG_GHOST, opacity=0.7, ambient=1.0, diffuse=0.0, specular=0.0)
        pin = pv.Cylinder(center=(0, 0.5, 0), direction=(0, 1, 0), radius=0.5, height=1.0, resolution=16)
        self.cg_pin = self._add(pin, "_cg", "cg", xray_opacity=None, color=CG_COLOR, ambient=1.0, diffuse=0.0, specular=0.0)
        self.ghost_pin = self._add(pin.copy(), "_cg", "cg", xray_opacity=None, color=CG_GHOST, opacity=0.7, ambient=1.0, diffuse=0.0, specular=0.0)
        r_ = self.pl.renderer
        self.cg_label = _Label(r_, "CG", 18, CG_COLOR)
        self.ghost_label = _Label(r_, "CG at liftoff", 13, CG_GHOST, bold=False)
        self._labels = [self.cg_label, self.ghost_label]

        # station ruler (metres from the liftoff nose tip)
        self.ruler_y = -(model.max_diameter_core / 2 + (8.5 if model.booster_area > 0 else 2.5))
        step = 10.0 if L > 60 else 5.0
        pts, lines = [], []
        n_ticks = int(L // step) + 1
        pts += [(0, self.ruler_y, L), (0, self.ruler_y, 0.0)]
        lines += [2, 0, 1]
        self.ticks = []
        for k in range(n_ticks):
            st = k * step
            z = L - st
            i0 = len(pts)
            big = (k % 2 == 0) or step == 10.0
            w = 1.2 if big else 0.6
            pts += [(0, self.ruler_y, z), (0, self.ruler_y - w, z)]
            lines += [2, i0, i0 + 1]
            if big:
                lab = _Label(r_, f"{st:.0f} m" if st > 0 else "0 m (nose tip)", 11, "#e8eef7", bold=False)
                self._labels.append(lab)
                self.ticks.append((lab, z))
        # drawn as thin tubes (line primitives do not mix with the shadow pass)
        ruler = pv.PolyData(np.asarray(pts, dtype=float), lines=np.asarray(lines)).tube(
            radius=0.0025 * L + 0.04, n_sides=8)
        self.ruler = self._add(ruler, "_ruler", "ruler", xray_opacity=None, color="#e8eef7",
                               ambient=1.0, diffuse=0.0, specular=0.0)
        self.ruler_title = _Label(r_, "station from nose", 11, "#b9c7d8", bold=False)
        self._labels.append(self.ruler_title)

        self._prepare_drift()
        self.apply_xray()
        self.hud_title.set(f"{model.spec.name}  -  {model.spec.mission}")
        self._cam_state = None
        self.update(0.0)
        self.set_camera(self.camera_mode, immediate=True)

    # ------------------------------------------------------------------ #
    # Separated parts: relative motion after separation
    # ------------------------------------------------------------------ #
    def _prepare_drift(self) -> None:
        res = self.res
        t = res.t
        a = res.data["accel"] * G0                     # non-gravitational accel of the vehicle
        dt = np.diff(t)
        V = np.concatenate([[0.0], np.cumsum(0.5 * (a[1:] + a[:-1]) * dt)])
        X = np.concatenate([[0.0], np.cumsum(0.5 * (V[1:] + V[:-1]) * dt)])
        self._V, self._X = V, X
        self.sep_time: dict[str, float] = {}
        for e in res.events:
            for g in e.groups:
                self.sep_time.setdefault(g, e.t)
        # bounding info per group for rotations
        self.group_box: dict[str, tuple[np.ndarray, float, float]] = {}
        for va in self.actors:
            if va.group.startswith("_") or va.role in ("plume", "xray"):
                continue
            b = self._local_bounds(va)
            c, zmin, zmax = self.group_box.get(va.group, (None, 1e9, -1e9))
            zmin, zmax = min(zmin, b[4]), max(zmax, b[5])
            self.group_box[va.group] = (np.array([0.0, 0.0, 0.5 * (zmin + zmax)]), zmin, zmax)

    @staticmethod
    def _local_bounds(va: VActor) -> tuple[float, ...]:
        """Bounds of an actor in the vehicle body frame (mesh bounds through its base matrix)."""
        b = va.actor.GetMapper().GetInput().GetBounds()
        corners = np.array([[x, y, z, 1.0] for x in b[:2] for y in b[2:4] for z in b[4:]])
        c = (va.base @ corners.T).T
        return (c[:, 0].min(), c[:, 0].max(), c[:, 1].min(), c[:, 1].max(), c[:, 2].min(), c[:, 2].max())

    def _local_center(self, va: VActor) -> np.ndarray:
        b = self._local_bounds(va)
        return np.array([0.5 * (b[0] + b[1]), 0.5 * (b[2] + b[3]), 0.5 * (b[4] + b[5])])

    def _axial_drift(self, g: str, t: float) -> float:
        ts = self.sep_time[g]
        tt = min(t, self.res.t[-1])
        X, V, tg = self._X, self._V, self.res.t
        s = np.interp(tt, tg, X) - np.interp(ts, tg, X) - np.interp(ts, tg, V) * (tt - ts)
        return float(s + 1.0 * (t - ts))           # + ~1 m/s separation push

    def group_matrix(self, g: str, t: float, side=(0.0, 0.0)) -> tuple[np.ndarray, bool]:
        """Extra transform for a part of group g at time t; returns (matrix, visible)."""
        if g not in self.sep_time or t < self.sep_time[g]:
            return np.eye(4), True
        tau = t - self.sep_time[g]
        if tau > 40.0:
            return np.eye(4), False
        kind = self.model.groups[g].kind if g in self.model.groups else "stage"
        c, zmin, zmax = self.group_box.get(g, (np.zeros(3), 0.0, 1.0))
        s = self._axial_drift(g, t)
        if kind == "booster":
            return T(0, 0, -s), True
        if kind == "fairing":
            if self.model.spec.fairing and self.model.spec.fairing.type == "tower":
                fwd = 14.0 * min(tau, 3.0) ** 2 + 84.0 * max(0.0, tau - 3.0)
                return T(0, 3.0 * tau, fwd) @ R_axis((1, 0, 0), -math.radians(min(60.0, 8.0 * tau))), True
            if side == (0.0, 0.0):
                return T(0, 0, -s), True
            d = np.array([side[0], side[1], 0.0])
            r = self.model.spec.fairing.diameter / 2
            hinge = np.array([d[0] * r, d[1] * r, zmin])
            ang = math.radians(min(95.0, 45.0 * tau * tau))
            axis = (-d[1], d[0], 0.0)
            Rm = T(*hinge) @ R_axis(axis, ang) @ T(*(-hinge))
            return T(d[0] * 3.5 * tau, d[1] * 3.5 * tau, -s * 0.6) @ Rm, True
        if kind == "payload":
            return T(0, 0, 0.4 * tau), True
        # stages and interstages: fall back with a slow tumble
        Rm = T(*c) @ R_axis((1, 0, 0), math.radians(1.2 * tau)) @ T(*(-c))
        return T(0, 0, -s) @ Rm, True

    def _booster_matrix(self, va: VActor, t: float) -> tuple[np.ndarray, bool]:
        g = va.group
        if g not in self.sep_time or t < self.sep_time[g]:
            return np.eye(4), True
        tau = t - self.sep_time[g]
        if tau > 40.0:
            return np.eye(4), False
        s = self._axial_drift(g, t)
        if not hasattr(va, "_bc"):
            va._bc = tuple(self._local_center(va))  # type: ignore[attr-defined]
        cx, cy, cz = va._bc  # type: ignore[attr-defined]
        d = np.array([cx, cy, 0.0])
        n = np.linalg.norm(d)
        d = d / n if n > 1e-6 else np.array([0.0, 1.0, 0.0])
        lat = 4.0 * tau + 0.6 * tau * tau
        ang = math.radians(min(35.0, 6.0 * tau))
        Rm = T(cx, cy, cz) @ R_axis((-d[1], d[0], 0.0), ang) @ T(-cx, -cy, -cz)
        return T(d[0] * lat, d[1] * lat, -s) @ Rm, True

    # ------------------------------------------------------------------ #
    # Per-frame update
    # ------------------------------------------------------------------ #
    @property
    def t_max(self) -> float:
        return (self.res.duration + POST_ROLL_S) if self.res else 0.0

    def _interp(self, key: str, i: int, f: float) -> float:
        d = self.res.data[key]
        if f <= 0 or i + 1 >= len(d):
            return float(d[i])
        return float(d[i] + (d[i + 1] - d[i]) * f)

    def update(self, t: float) -> None:
        res = self.res
        if res is None:
            return
        model = self.model
        tt = min(t, res.duration)
        i = res.index_at(tt)
        f = 0.0
        if i + 1 < len(res.t) and res.t[i + 1] > res.t[i]:
            f = (tt - res.t[i]) / (res.t[i + 1] - res.t[i])
        attached = res.attached_set(i)
        alt = self._interp("h", i, f)
        psi = self._interp("psi", i, f) if self.show_tilt else 0.0
        cg = self._interp("cg", i, f)
        prop = res.prop[i] + (res.prop[min(i + 1, len(res.t) - 1)] - res.prop[i]) * f
        zp = self.pivot
        pose = T(0, 0, zp) @ Rx(-psi) @ T(0, 0, -zp)
        self._pose = pose

        # scenery
        self.sky_set(alt / 1000.0)
        show_ground = alt < 2500.0
        self.ground.SetVisibility(bool(show_ground))
        self.ground.SetPosition(0, 0, -alt)
        for a in self.pad_actors:
            a.SetVisibility(bool(show_ground))
            a.SetPosition(0, 0, -alt)

        # vehicle parts
        for va in self.actors:
            g = va.group
            if g.startswith("_") or va.role in ("plume", "xray"):
                continue
            kind = model.groups[g].kind if g in model.groups else ""
            if kind == "booster":
                M, vis = self._booster_matrix(va, t)
            else:
                M, vis = self.group_matrix(g, t, getattr(va, "side", (0.0, 0.0)))
            va.actor.SetVisibility(bool(vis))
            va.actor.user_matrix = pose @ M @ va.base

        self._update_plumes(t, i, attached, pose)
        self._update_xray(t, prop, attached, pose)
        self._update_cg(cg, attached, pose, res, i)
        self._update_ruler(pose, attached)
        self._update_hud(t, tt, i, f, attached)
        self._update_camera(cg, attached, pose)

    def _update_plumes(self, t, i, attached, pose) -> None:
        res = self.res
        p = self._interp("p", i, 0.0)
        e = 1.0 - min(1.0, p / P0)
        for ex, plume, va, smoke, nominal in self.plumes:
            thr = res.thrust_units[i, ex.uid] if t <= res.duration else 0.0
            on = self.show_plumes and thr > 0 and ex.group in attached
            va.actor.SetVisibility(bool(on))
            if smoke:
                smoke[1].actor.SetVisibility(bool(on and p > 2000.0))
            if not on:
                continue
            unit = self.model.units[ex.uid]
            intensity = float(np.clip(thr / max(1.0, unit.nominal_thrust_vac()), 0.0, 1.4))
            diamonds = (p / P0) * (0.9 if ex.plume in ("kerolox", "hydrolox") else 0.0)
            plume.update(e, intensity, 0.05 * (self._rng.random() - 0.5), diamonds)
            va.actor.user_matrix = pose @ va.base
            if smoke:
                smoke[0].update(p / P0)
                smoke[1].actor.user_matrix = pose @ smoke[1].base

    def _update_xray(self, t, prop, attached, pose) -> None:
        show = self.xray
        for tg, shell, liquid, r in self.tank_actors:
            tk = tg.tank
            M, vis = self.group_matrix(tk.group, t)
            vis = vis and show
            shell.actor.SetVisibility(bool(vis))
            lvl = tk.fill_fraction(prop) * tk.length
            liquid.actor.SetVisibility(bool(vis and lvl > 0.01))
            if vis:
                shell.actor.user_matrix = pose @ M @ shell.base
                liquid.actor.user_matrix = pose @ M @ T(0, 0, tg.z_bottom) @ S(r * 0.985, r * 0.985, max(lvl, 1e-3))
        for gg, an, va in self.grain_actors:
            gr = gg.grain
            if gr.group == "boosters":
                M, vis = (self._booster_matrix(va, t) if gr.group in self.sep_time else (np.eye(4), True))
            else:
                M, vis = self.group_matrix(gr.group, t)
            vis = vis and show and gr.mass(prop) > 1.0
            va.actor.SetVisibility(bool(vis))
            if vis:
                an.set_bore(gr.bore_radius(prop) / gr.radius)
                va.actor.user_matrix = pose @ M @ va.base

    def _update_cg(self, cg, attached, pose, res, i) -> None:
        model = self.model
        L = model.z_ref
        z = L - cg
        R = model.radius_at(cg, attached)
        rm = max(0.35, 0.09 * model.max_diameter_core)
        Mc = pose @ T(0, 0, z)
        self.cg_core.actor.user_matrix = Mc @ S(rm, rm, rm)
        self.cg_halo1.actor.user_matrix = Mc @ S(rm * 1.7, rm * 1.7, rm * 1.7)
        self.cg_halo2.actor.user_matrix = Mc @ S(rm * 2.6, rm * 2.6, rm * 2.6)
        for a in (self.cg_core, self.cg_halo1, self.cg_halo2):
            a.actor.SetVisibility(bool(self.xray))
        rr = R + 0.25
        self.cg_ring.actor.user_matrix = Mc @ S(rr, rr, rr)
        pin_len = 2.2 * R + 4.0
        self.cg_pin.actor.user_matrix = Mc @ T(0, rr, 0) @ S(0.09 * rm / 0.35, pin_len, 0.09 * rm / 0.35)
        tip = Mc @ np.array([0, rr + pin_len + 0.6, 0, 1.0])
        shift = cg - res.data["cg"][0]
        self.cg_label.set(tip[:3], f"CG  {cg:.1f} m from nose\n      shift {shift:+.2f} m")
        # liftoff CG ghost
        cg0 = float(res.data["cg"][0])
        z0 = L - cg0
        top = model.top_station(attached)
        base = model.base_station(attached)
        ghost_vis = top <= cg0 <= base and abs(cg - cg0) > 0.05
        R0 = model.radius_at(cg0, attached) + 0.2
        Mg = pose @ T(0, 0, z0)
        self.cg_ghost.actor.user_matrix = Mg @ S(R0, R0, R0)
        self.ghost_pin.actor.user_matrix = Mg @ T(0, R0, 0) @ S(0.06 * rm / 0.35, 1.2 * R + 2.0, 0.06 * rm / 0.35)
        # keep the two labels from overlapping when the CG has not moved far
        sep = 0.045 * L
        dz = 0.0 if abs(z0 - z) > sep else math.copysign(sep - abs(z0 - z), (z0 - z) or -1.0)
        gtip = Mg @ np.array([0, R0 + 1.2 * R + 2.6, dz, 1.0])
        self.ghost_label.set(gtip[:3], "CG at liftoff", ghost_vis)
        for a in (self.cg_ghost, self.ghost_pin):
            a.actor.SetVisibility(bool(ghost_vis))
        self._cg_world = (pose @ np.array([0, 0, z, 1.0]))[:3]

    def _update_ruler(self, pose, attached) -> None:
        vis = self.show_ruler
        self.ruler.actor.SetVisibility(bool(vis))
        self.ruler.actor.user_matrix = pose
        for lab, z in self.ticks:
            p = pose @ np.array([0, self.ruler_y - 3.6, z, 1.0])
            lab.set(p[:3], visible=vis)
        p = pose @ np.array([0, self.ruler_y - 3.6, self.model.z_ref + 3.0, 1.0])
        self.ruler_title.set(p[:3], visible=False)  # folded into the "0 m (nose tip)" tick

    def _update_hud(self, t, tt, i, f, attached) -> None:
        d = self.res.data
        res = self.res
        g = lambda k: self._interp(k, i, f)  # noqa: E731
        burning = [self.model.units[u].name for u in range(len(self.model.units))
                   if res.thrust_units[i, u] > 0 and t <= res.duration]
        phase = "\n  ".join(n.split("(")[0].strip() for n in burning) or ("coasting" if t > 1 else "on the pad")
        self.hud_left.set(
            f"T+ {t:7.1f} s\n"
            f"Altitude   {g('h') / 1000:8.1f} km\n"
            f"Downrange  {g('downrange') / 1000:8.1f} km\n"
            f"Velocity   {g('speed'):8.0f} m/s\n"
            f"Mach       {g('mach'):8.2f}\n"
            f"Dyn. press {g('q') / 1000:8.2f} kPa\n"
            f"Accel      {g('accel'):8.2f} g\n"
            f"Burning:\n  {phase}")
        self.hud_right.set(
            f"Mass         {g('m') / 1000:9.1f} t\n"
            f"CG from nose {g('cg'):9.2f} m\n"
            f"CG from base {g('cg_from_base'):9.2f} m\n"
            f"CG shift     {g('cg_shift'):+9.2f} m\n"
            f"Length now   {d['length'][i]:9.1f} m\n"
            f"Pitch MoI  {g('inertia'):.3e} kg m2")
        ev = None
        for e in res.events:
            if e.t <= t + 1e-9:
                if e.kind != "info" or e.key in ("liftoff", "max_q", "pitch_over"):
                    ev = e
            else:
                break
        if ev and t - ev.t < 8.0:
            op = 1.0 if t - ev.t < 6.0 else max(0.0, (8.0 - (t - ev.t)) / 2.0)
            jump = f"   (CG {ev.cg_jump:+.2f} m)" if abs(ev.cg_jump) > 0.01 else ""
            self.banner.set(f"T+{ev.t:.1f} s   {ev.title}{jump}", op)
            self.banner2.set(textwrap.fill(ev.label, 64), op)
        else:
            self.banner.set("", 0.0)
            self.banner2.set("", 0.0)

    # ------------------------------------------------------------------ #
    # Camera
    # ------------------------------------------------------------------ #
    def set_camera(self, mode: str, immediate: bool = True) -> None:
        self.camera_mode = mode
        if immediate:
            self._cam_state = None
        if self.res is not None:
            self._update_camera(None, None, getattr(self, "_pose", np.eye(4)), force=True)
            self.pl.render()

    def _update_camera(self, cg, attached, pose, force=False) -> None:
        if self.camera_mode == "free" and not force:
            return
        if self.camera_mode == "free":
            return
        res = self.res
        model = self.model
        if attached is None:
            i = res.index_at(0.0)
            attached = res.attached_set(i)
        top = model.top_station(attached)
        base = model.base_station(attached)
        Lnow = max(base - top, 5.0)
        mid_z = model.z_ref - 0.5 * (top + base)
        mid = (pose @ np.array([0, 0, mid_z, 1.0]))[:3]
        axis = pose[:3, :3] @ np.array([0.0, 0.0, 1.0])
        cgw = getattr(self, "_cg_world", mid)
        if self.camera_mode == "side":
            focal = mid
            pos = focal + np.array([2.25 * Lnow + 25.0, 0.0, 0.06 * Lnow])
            up = np.array([0.0, 0.0, 1.0])
        elif self.camera_mode == "chase":
            focal = cgw
            side = np.array([1.0, 0.0, 0.0])
            pos = cgw - axis * (0.85 * Lnow + 10) + side * (0.45 * Lnow + 8) + np.array([0, -0.15 * Lnow, 0])
            up = axis
        else:  # cg close-up
            focal = cgw
            D = model.max_diameter_core
            pos = cgw + np.array([3.2 * D + 10.0, -1.2 * D, 0.6 * D])
            up = axis
        cam = self.pl.camera
        if self._cam_state is None or force:
            self._cam_state = (pos, focal, up)
        else:
            p0, f0, u0 = self._cam_state
            k = 0.12
            self._cam_state = (p0 + (pos - p0) * k, f0 + (focal - f0) * k, u0 + (up - u0) * k)
        p, fo, u = self._cam_state
        cam.position = tuple(p)
        cam.focal_point = tuple(fo)
        cam.up = tuple(u / (np.linalg.norm(u) or 1.0))
        cam.view_angle = 30.0
        self.pl.renderer.ResetCameraClippingRange()

    # ------------------------------------------------------------------ #
    # Display options
    # ------------------------------------------------------------------ #
    def set_xray(self, on: bool) -> None:
        self.xray = on
        self.apply_xray()

    def apply_xray(self) -> None:
        for va in self.actors:
            if va.xray_opacity is None:
                continue
            va.actor.GetProperty().SetOpacity(va.xray_opacity if self.xray else va.opacity)
