"""Procedural textures (generated with numpy - no image files needed).

All images are uint8 RGB arrays (height, width, 3).  Row 0 is the *bottom*
of the texture (v = 0) - textures are flipped when handed to VTK.
"""
from __future__ import annotations

import numpy as np

_RNG = np.random.default_rng(7)


def _hex(c: str) -> np.ndarray:
    c = c.lstrip("#")
    return np.array([int(c[i:i + 2], 16) for i in (0, 2, 4)], dtype=float)


def _smooth_noise(h: int, w: int, scale: int, rng=_RNG) -> np.ndarray:
    """Tileable value noise in [0, 1] (bilinear upsampling of random grid)."""
    gh, gw = max(2, h // scale), max(2, w // scale)
    g = rng.random((gh, gw))
    g = np.concatenate([g, g[:, :1]], axis=1)
    g = np.concatenate([g, g[:1, :]], axis=0)
    ys = np.linspace(0, gh, h, endpoint=False)
    xs = np.linspace(0, gw, w, endpoint=False)
    y0 = ys.astype(int)
    x0 = xs.astype(int)
    fy = (ys - y0)[:, None]
    fx = (xs - x0)[None, :]
    fy = fy * fy * (3 - 2 * fy)
    fx = fx * fx * (3 - 2 * fx)
    a = g[y0][:, x0]
    b = g[y0][:, x0 + 1]
    c = g[y0 + 1][:, x0]
    d = g[y0 + 1][:, x0 + 1]
    return a * (1 - fx) * (1 - fy) + b * fx * (1 - fy) + c * (1 - fx) * fy + d * fx * fy


def _fbm(h: int, w: int, octaves=((64, 0.5), (16, 0.3), (4, 0.2))) -> np.ndarray:
    n = np.zeros((h, w))
    for s, a in octaves:
        n += a * _smooth_noise(h, w, s)
    return n


def _to_img(arr: np.ndarray) -> np.ndarray:
    return np.clip(arr, 0, 255).astype(np.uint8)


def white_paint(size=256) -> np.ndarray:
    base = _hex("#eef0f2")
    n = _fbm(size, size, ((64, 0.6), (8, 0.4)))
    img = base[None, None, :] * (0.95 + 0.06 * n[..., None])
    return _to_img(img)


def light_grey(size=256) -> np.ndarray:
    base = _hex("#c9ccd1")
    n = _fbm(size, size)
    return _to_img(base[None, None, :] * (0.93 + 0.08 * n[..., None]))


def orange_foam(size=512) -> np.ndarray:
    """SLS core-stage spray-on foam: patchy rust-orange."""
    base = _hex("#c8702a")
    dark = _hex("#9a4c18")
    n = _fbm(size, size, ((96, 0.45), (24, 0.35), (5, 0.2)))
    streak = _smooth_noise(size, size, 40)
    t = np.clip(0.55 * n + 0.45 * streak, 0, 1)[..., None]
    img = base * (1 - 0.45 * t) + dark * 0.45 * t
    fine = _RNG.random((size, size, 1)) * 14 - 7
    return _to_img(img + fine)


def carbon_fibre(size=256, cells=16) -> np.ndarray:
    """2x2 twill weave in dark grey."""
    y, x = np.mgrid[0:size, 0:size]
    cs = size // cells
    cx, cy = x // cs, y // cs
    fx, fy = (x % cs) / cs, (y % cs) / cs
    warp = ((cx + cy) // 2) % 2 == 0
    shade = np.where(warp, 0.55 + 0.45 * np.sin(np.pi * fx), 0.55 + 0.45 * np.sin(np.pi * fy))
    base = _hex("#2a2b2e")
    img = base[None, None, :] * (0.6 + 0.8 * shade[..., None])
    return _to_img(img)


def brushed_metal(size=256, tint="#b8bcc4") -> np.ndarray:
    base = _hex(tint)
    streaks = _RNG.random((1, size))
    streaks = np.repeat(streaks, size, axis=0)
    n = _smooth_noise(size, size, 8)
    img = base[None, None, :] * (0.82 + 0.12 * streaks[..., None] + 0.08 * n[..., None])
    return _to_img(img)


def gold_foil(size=256) -> np.ndarray:
    base = _hex("#d6a53a")
    n = _fbm(size, size, ((12, 0.5), (4, 0.5)))
    img = base[None, None, :] * (0.65 + 0.6 * n[..., None])
    return _to_img(img)


def solar_panel(size=256, cells=12) -> np.ndarray:
    y, x = np.mgrid[0:size, 0:size]
    cs = size // cells
    grid = ((x % cs) < 2) | ((y % cs) < 2)
    base = np.where(grid[..., None], _hex("#8a8f99"), _hex("#16264a"))
    n = _smooth_noise(size, size, 32)
    return _to_img(base * (0.9 + 0.2 * n[..., None]))


def _quadrants(u: np.ndarray, invert: bool) -> np.ndarray:
    q = ((u * 4).astype(int) % 2 == 0)
    return ~q if invert else q


def saturn_pattern(kind: str, w=512, h=1024) -> np.ndarray:
    """Black-and-white Saturn V roll pattern; v=0 is the bottom of the stage."""
    v = np.linspace(0, 1, h, endpoint=False)[:, None]
    u = np.linspace(0, 1, w, endpoint=False)[None, :]
    black = np.zeros((h, w), dtype=bool)
    if kind == "saturn_sic":
        black |= (v < 0.2) & _quadrants(u, False)
        black |= (v >= 0.44) & (v < 0.56) & _quadrants(u, True)
        black |= (v >= 0.93) & _quadrants(u, False)
        black |= (v >= 0.2) & (v < 0.215)
    elif kind == "saturn_sivb":
        black |= (v < 0.42) & _quadrants(u, False)
        black |= (v >= 0.42) & (v < 0.44)
    elif kind == "saturn_sii":
        black |= (v > 0.975)
    img = np.where(black[..., None], _hex("#141416"), _hex("#f2f2ef"))
    n = _fbm(h, w, ((64, 0.6), (8, 0.4)))
    return _to_img(img * (0.94 + 0.08 * n[..., None]))


def ground_texture(size=1024) -> np.ndarray:
    """Scrubby coastal ground with a concrete pad in the centre."""
    n = _fbm(size, size, ((128, 0.5), (32, 0.3), (6, 0.2)))
    grass = _hex("#55663a") * (0.75 + 0.5 * n[..., None])
    sand = _hex("#a89a78") * (0.85 + 0.3 * n[..., None])
    m = _smooth_noise(size, size, 160)[..., None]
    img = grass * (1 - m * 0.6) + sand * (m * 0.6)
    return _to_img(img)


def environment_faces(size=128) -> list[np.ndarray]:
    """Six cube-map faces (+x, -x, +y, -y, +z, -z) of a soft sky / ground light probe."""
    faces = []
    sky_top = _hex("#9db9dc")
    horizon = _hex("#fbf8f0")
    ground = _hex("#8a8678")
    sun = _hex("#fff6dc")
    a = np.linspace(-1, 1, size)
    uu, vv = np.meshgrid(a, -a)
    dirs = {
        0: (np.ones_like(uu), vv, -uu),
        1: (-np.ones_like(uu), vv, uu),
        2: (uu, np.ones_like(uu), -vv),
        3: (uu, -np.ones_like(uu), vv),
        4: (uu, vv, np.ones_like(uu)),
        5: (-uu, vv, -np.ones_like(uu)),
    }
    sun_dir = np.array([0.55, 0.45, 0.70])
    sun_dir /= np.linalg.norm(sun_dir)
    for k in range(6):
        x, y, z = dirs[k]
        nrm = np.sqrt(x * x + y * y + z * z)
        x, y, z = x / nrm, y / nrm, z / nrm
        up = y   # cube-map convention: +y is up
        t_sky = np.clip(up, 0, 1)[..., None]
        t_gnd = np.clip(-up, 0, 1)[..., None]
        col = horizon * (1 - t_sky ** 0.6) + sky_top * t_sky ** 0.6
        col = np.where(up[..., None] < 0, horizon * (1 - t_gnd ** 0.4) + ground * t_gnd ** 0.4, col)
        cosang = x * sun_dir[0] + y * sun_dir[2] + z * sun_dir[1]
        glow = np.clip(cosang, 0, 1) ** 64
        col = col + sun * glow[..., None] * 1.5
        faces.append(_to_img(col))
    return faces
