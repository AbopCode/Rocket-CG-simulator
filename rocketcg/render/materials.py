"""Physically based materials for every 'skin' named in the data file."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import numpy as np
import pyvista as pv

from . import textures as tx


@dataclass(frozen=True)
class Material:
    color: str
    metallic: float
    roughness: float
    texture: str | None = None          # key in TEXTURES
    uv: str = "normalized"              # normalized | metric
    tile_m: float = 4.0                 # metres per texture repeat (metric mode)


TEXTURES: dict[str, Callable[[], np.ndarray]] = {
    "white_paint": tx.white_paint,
    "light_grey": tx.light_grey,
    "orange_foam": tx.orange_foam,
    "carbon_fibre": tx.carbon_fibre,
    "brushed_metal": tx.brushed_metal,
    "brushed_dark": lambda: tx.brushed_metal(tint="#4a4c52"),
    "gold_foil": tx.gold_foil,
    "solar_panel": tx.solar_panel,
    "saturn_sic": lambda: tx.saturn_pattern("saturn_sic"),
    "saturn_sii": lambda: tx.saturn_pattern("saturn_sii"),
    "saturn_sivb": lambda: tx.saturn_pattern("saturn_sivb"),
}

MATERIALS: dict[str, Material] = {
    "white_paint":   Material("#f0f1f3", 0.0, 0.62, "white_paint", "metric", 6.0),
    "srb_white":     Material("#eceae4", 0.0, 0.68, "white_paint", "metric", 6.0),
    "light_grey_paint": Material("#d8dade", 0.0, 0.6, "light_grey", "metric", 6.0),
    "s200_grey":     Material("#d2d4d8", 0.05, 0.5, "light_grey", "metric", 6.0),
    "orange_foam":   Material("#c8702a", 0.0, 0.88, "orange_foam", "metric", 7.0),
    "carbon_fibre":  Material("#2b2c30", 0.35, 0.33, "carbon_fibre", "metric", 1.2),
    "saturn_sic":    Material("#ffffff", 0.0, 0.45, "saturn_sic", "normalized"),
    "saturn_sii":    Material("#ffffff", 0.0, 0.45, "saturn_sii", "normalized"),
    "saturn_sivb":   Material("#ffffff", 0.0, 0.45, "saturn_sivb", "normalized"),
    "engine_metal":  Material("#3c3d42", 0.9, 0.42, "brushed_dark", "metric", 1.5),
    "engine_bronze": Material("#6e5a48", 0.95, 0.38, "brushed_dark", "metric", 1.5),
    "dark_metal":    Material("#2c2d31", 0.75, 0.5),
    "brushed_metal": Material("#b8bcc4", 1.0, 0.32, "brushed_metal", "metric", 2.0),
    "titanium":      Material("#a2a5ad", 1.0, 0.48, "brushed_metal", "metric", 1.0),
    "gold_foil":     Material("#d6a53a", 1.0, 0.3, "gold_foil", "metric", 1.0),
    "silver_foil":   Material("#cfd1d6", 1.0, 0.22, "brushed_metal", "metric", 1.5),
    "solar_panel":   Material("#1b2a4a", 0.5, 0.2, "solar_panel", "metric", 1.0),
    "capsule":       Material("#c9ccd2", 0.65, 0.32, "brushed_metal", "metric", 1.5),
    "les_red":       Material("#a33a2c", 0.2, 0.5),
    "light_concrete": Material("#b9b6ae", 0.0, 0.9, "light_grey", "metric", 8.0),
}


@lru_cache(maxsize=None)
def texture(key: str) -> pv.Texture:
    img = TEXTURES[key]()
    tex = pv.Texture(np.ascontiguousarray(img[::-1]))
    tex.repeat = True
    tex.interpolate = True
    tex.mipmap = True
    return tex


def get(skin: str) -> Material:
    return MATERIALS.get(skin, MATERIALS["white_paint"])


def mesh_kwargs(skin: str, pbr: bool, textured: bool = True) -> dict:
    """Keyword arguments for ``Plotter.add_mesh`` for a given skin."""
    m = get(skin)
    kw: dict = dict(smooth_shading=True)
    if textured and m.texture:
        kw["texture"] = texture(m.texture)
    else:
        kw["color"] = m.color
    if pbr:
        kw.update(pbr=True, metallic=m.metallic, roughness=m.roughness)
    else:
        kw.update(specular=0.25 + 0.5 * m.metallic, specular_power=20 + 40 * (1 - m.roughness),
                  diffuse=0.85, ambient=0.18)
    return kw
