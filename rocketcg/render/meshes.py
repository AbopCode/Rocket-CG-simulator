"""Procedural meshes: surfaces of revolution, boxes, plumes, grains and scenery."""
from __future__ import annotations

import math

import numpy as np
import pyvista as pv


def revolve(profile: list[tuple[float, float]], theta: tuple[float, float] = (0.0, 2 * math.pi),
            n_theta: int = 64, offset: tuple[float, float] = (0.0, 0.0), cap_top: bool = False,
            cap_bottom: bool = False, uv: str = "normalized", tile: float = 4.0,
            normals: bool = True) -> pv.PolyData:
    """Surface of revolution about the z axis from a (z, r) profile listed bottom -> top.

    Texture coordinates: u around the circumference, v along the profile,
    either normalised to 0..1 or in metres / ``tile`` (for repeating textures).
    """
    prof = np.asarray(profile, dtype=float)
    nz = len(prof)
    full = abs((theta[1] - theta[0]) - 2 * math.pi) < 1e-9
    nt = max(8, int(n_theta * (theta[1] - theta[0]) / (2 * math.pi)))
    ang = np.linspace(theta[0], theta[1], nt + 1)
    ox, oy = offset
    z = prof[:, 0][:, None]
    r = prof[:, 1][:, None]
    X = r * np.cos(ang)[None, :] + ox
    Y = r * np.sin(ang)[None, :] + oy
    Z = np.repeat(z, nt + 1, axis=1)
    pts = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)

    seg = np.hypot(np.diff(prof[:, 0]), np.diff(prof[:, 1]))
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    rmean = max(1e-3, float(np.mean(prof[:, 1])))
    if uv == "metric":
        vv = cum / tile
        uu = (ang - theta[0]) * rmean / tile
        uu = np.round(uu[-1]) / max(uu[-1], 1e-9) * uu if full and uu[-1] > 0.5 else uu
    else:
        vv = cum / max(cum[-1], 1e-9)
        uu = (ang - theta[0]) / (2 * math.pi)
    tc = np.stack(np.meshgrid(uu, vv), axis=-1).reshape(-1, 2)

    idx = np.arange(nz * (nt + 1)).reshape(nz, nt + 1)
    a = idx[:-1, :-1].ravel()
    b = idx[:-1, 1:].ravel()
    c = idx[1:, 1:].ravel()
    d = idx[1:, :-1].ravel()
    faces = [np.column_stack([np.full(a.size, 4), a, b, c, d]).ravel()]

    extra_pts, extra_tc = [], []
    base = len(pts)
    for cap, j, flip in ((cap_bottom, 0, True), (cap_top, nz - 1, False)):
        if not cap or prof[j, 1] < 1e-6:
            continue
        ci = base + len(extra_pts)
        extra_pts.append([ox, oy, prof[j, 0]])
        extra_tc.append([0.5, float(vv[j])])
        ring = idx[j]
        tri = []
        for k in range(nt):
            p, q = ring[k], ring[k + 1]
            tri.append([3, ci, q, p] if flip else [3, ci, p, q])
        faces.append(np.asarray(tri).ravel())
    if extra_pts:
        pts = np.vstack([pts, np.asarray(extra_pts)])
        tc = np.vstack([tc, np.asarray(extra_tc)])
    mesh = pv.PolyData(pts, np.concatenate(faces))
    mesh.active_texture_coordinates = tc.astype(np.float32)
    if not normals:
        return mesh
    mesh = mesh.compute_normals(cell_normals=False, split_vertices=True, feature_angle=50.0,
                                consistent_normals=False, auto_orient_normals=False)
    return mesh


def box(center, size, rot_z_deg: float = 0.0) -> pv.PolyData:
    b = pv.Cube(center=(0, 0, 0), x_length=size[0], y_length=size[1], z_length=size[2])
    if rot_z_deg:
        b = b.rotate_z(rot_z_deg, inplace=False)
    b = b.translate(center, inplace=False)
    b = b.texture_map_to_plane(inplace=False)
    return b.compute_normals(split_vertices=True, feature_angle=30.0)


def unit_cylinder(n: int = 48) -> pv.PolyData:
    """Closed cylinder, radius 1, z from 0 to 1 (scaled by the actor's matrix)."""
    return revolve([(0.0, 1.0), (1.0, 1.0)], n_theta=n, cap_top=True, cap_bottom=True)


class Annulus:
    """Hollow cylinder (solid-rocket grain) whose bore radius can be changed in place.

    Unit geometry: outer radius 1, z from 0 to 1; the actor matrix scales it.
    """

    def __init__(self, n: int = 48):
        self.n = n
        ang = np.linspace(0, 2 * math.pi, n, endpoint=False)
        self.cs = np.column_stack([np.cos(ang), np.sin(ang)])
        ob = np.column_stack([self.cs, np.zeros(n)])
        ot = np.column_stack([self.cs, np.ones(n)])
        ib = ob.copy()
        it = ot.copy()
        pts = np.vstack([ob, ot, ib, it])
        f = []
        for k in range(n):
            k1 = (k + 1) % n
            f += [4, k, k1, n + k1, n + k]                       # outer wall
            f += [4, 2 * n + k, 3 * n + k, 3 * n + k1, 2 * n + k1]  # inner wall (faces the bore)
            f += [4, k, 2 * n + k, 2 * n + k1, k1]               # bottom ring
            f += [4, n + k, n + k1, 3 * n + k1, 3 * n + k]       # top ring
        self.mesh = pv.PolyData(pts, np.asarray(f))
        self.set_bore(0.4)

    def set_bore(self, frac: float) -> None:
        n = self.n
        frac = float(np.clip(frac, 0.0, 0.995))
        pts = self.mesh.points
        pts[2 * n:3 * n, :2] = self.cs * frac
        pts[3 * n:4 * n, :2] = self.cs * frac
        self.mesh.points = pts
        self.mesh.Modified()


# --------------------------------------------------------------------------- #
# Exhaust plumes
# --------------------------------------------------------------------------- #
PLUME_STYLE = {
    #            colours from exit -> tail (RGB 0-255),            alpha at exit, len SL, len vac (exit radii)
    "kerolox":    ([(255, 246, 214), (255, 178, 70), (238, 110, 30), (110, 55, 30)], 0.95, 24.0, 26.0),
    "hydrolox":   ([(235, 238, 255), (190, 200, 255), (170, 150, 255), (140, 120, 240)], 0.6, 18.0, 22.0),
    "hypergolic": ([(255, 226, 190), (255, 150, 80), (225, 90, 60), (150, 60, 50)], 0.9, 22.0, 24.0),
    "solid":      ([(255, 254, 245), (255, 236, 190), (255, 205, 130), (230, 180, 120)], 1.0, 30.0, 30.0),
}


class Plume:
    """Exhaust plume whose shape blends from a tight sea-level column to a wide
    vacuum bloom as the ambient pressure drops (under-expanded exhaust)."""

    NS, NT = 28, 32

    def __init__(self, style: str):
        self.style = style if style in PLUME_STYLE else "kerolox"
        cols, a0, Lsl, Lvac = PLUME_STYLE[self.style]
        self.cols = np.asarray(cols, dtype=float)
        self.a0 = a0
        s = np.linspace(0.0, 1.0, self.NS)
        self.s = s
        r_sl = 1.0 + 0.35 * s - 0.25 * s ** 2.5
        r_vac = 1.0 + 6.5 * s ** 0.55
        if self.style == "solid":
            r_sl = 1.0 + 0.9 * s ** 0.8
            r_vac = 1.0 + 5.0 * s ** 0.55
        self.r_sl, self.r_vac = r_sl, r_vac
        self.L_sl, self.L_vac = Lsl, Lvac
        prof = [(-si * Lsl, ri) for si, ri in zip(s, r_sl)][::-1]
        self.mesh = revolve(prof, n_theta=self.NT, normals=False)
        self.mesh.clear_data()
        self.mesh.point_data["rgba"] = np.zeros((self.mesh.n_points, 4), dtype=np.uint8)
        self._ang = np.linspace(0, 2 * math.pi, self.NT + 1)
        self.update(0.0, 1.0)

    def update(self, expansion: float, intensity: float, flicker: float = 0.0, diamonds: float = 0.0) -> None:
        e = float(np.clip(expansion, 0.0, 1.0))
        s = self.s[::-1]
        r = ((1 - e) * self.r_sl + e * self.r_vac)[::-1]
        L = ((1 - e) * self.L_sl + e * self.L_vac) * (0.75 + 0.25 * intensity) * (1.0 + flicker)
        z = -s * L
        X = r[:, None] * np.cos(self._ang)[None, :]
        Y = r[:, None] * np.sin(self._ang)[None, :]
        Z = np.repeat(z[:, None], self.NT + 1, axis=1)
        pts = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)
        self.mesh.points = pts
        # colour and transparency along the plume
        k = np.clip(s * (len(self.cols) - 1), 0, len(self.cols) - 1 - 1e-6)
        i0 = k.astype(int)
        f = (k - i0)[:, None]
        rgb = self.cols[i0] * (1 - f) + self.cols[i0 + 1] * f
        alpha = self.a0 * (1 - s) ** (1.3 + 1.2 * e) * (1 - 0.55 * e) * min(1.0, intensity + 0.2)
        if diamonds > 0.01:
            bumps = sum(np.exp(-((s * 16.0 - j) ** 2) / 0.06) for j in range(1, 7)) * diamonds
            rgb = np.clip(rgb + bumps[:, None] * np.array([40, 60, 20]), 0, 255)
            alpha = np.clip(alpha + 0.35 * bumps * (1 - s), 0, 1)
        rgba = np.column_stack([rgb, alpha * 255])
        rgba = np.repeat(rgba[:, None, :], self.NT + 1, axis=1).reshape(-1, 4)
        self.mesh.point_data["rgba"][:] = rgba.astype(np.uint8)
        self.mesh.Modified()


class Smoke:
    """Thick smoke column trailing a solid motor while in the dense atmosphere."""

    def __init__(self):
        s = np.linspace(0, 1, 24)
        r = 1.3 + 7.0 * s ** 0.7
        prof = [(-si * 40.0, ri) for si, ri in zip(s, r)][::-1]
        self.mesh = revolve(prof, n_theta=28, normals=False)
        self.mesh.clear_data()
        sv = np.repeat(s[::-1][:, None], 29, axis=1).ravel()
        self.sv = sv
        self.mesh.point_data["rgba"] = np.zeros((self.mesh.n_points, 4), dtype=np.uint8)
        self.update(1.0)

    def update(self, density: float) -> None:
        a = np.clip(density, 0, 1) * 0.55 * (1 - self.sv) ** 1.2 * np.clip(self.sv * 6, 0, 1)
        col = np.column_stack([235 - 25 * self.sv, 233 - 25 * self.sv, 228 - 25 * self.sv, a * 255])
        self.mesh.point_data["rgba"][:] = col.astype(np.uint8)
        self.mesh.Modified()


def stars(n: int = 1600, radius: float = 2600.0, seed: int = 3) -> pv.PolyData:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1)[:, None]
    b = rng.random(n) ** 3
    pts = pv.PolyData(v * radius)
    pts.point_data["size"] = 1.1 + 2.6 * b
    pts.point_data["rgba"] = np.column_stack([np.full((n, 3), 255), 90 + 165 * b]).astype(np.uint8)
    dot = pv.Sphere(radius=1.0, theta_resolution=5, phi_resolution=4)
    glyphs = pts.glyph(geom=dot, scale="size", orient=False)
    return glyphs


def ground_plane(size: float = 4000.0) -> pv.PolyData:
    p = pv.Plane(center=(0, 0, 0), direction=(0, 0, 1), i_size=size, j_size=size, i_resolution=1, j_resolution=1)
    return p
