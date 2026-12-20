"""Simulation tests: physical limits and event ordering for every preset."""
from __future__ import annotations

import numpy as np
import pytest

from rocketcg.physics.atmosphere import atmosphere

from .conftest import PRESETS


@pytest.mark.parametrize("key", PRESETS)
def test_runs_to_payload_separation(results, key):
    res = results[key]
    assert res.status == "ok", res.warnings
    assert res.events[-1].key == "payload_separation"
    assert res.event("impact") is None


@pytest.mark.parametrize("key", PRESETS)
def test_mass_and_propellant_never_negative(results, key):
    res = results[key]
    assert np.all(res.data["m"] > 0.0)
    assert np.all(res.prop >= -1e-6), "a propellant load went negative"
    # mass may only drop (burning, separations) - never grow
    assert np.all(np.diff(res.data["m"]) <= 1e-6)


@pytest.mark.parametrize("key", PRESETS)
def test_cg_stays_inside_the_vehicle(results, key):
    res = results[key]
    cg = res.data["cg"]
    assert np.all(cg > 0.0)
    assert np.all(cg < res.model.liftoff_length)


def _t(res, key):
    e = res.event(key)
    assert e is not None, f"missing event {key}"
    return e.t


@pytest.mark.parametrize("key", PRESETS)
def test_staging_events_in_order(results, key):
    res = results[key]
    times = [e.t for e in res.events]
    assert times == sorted(times), "event list is not in time order"
    assert res.events[0].key == "liftoff"

    t_payload = _t(res, "payload_separation")
    t_upper = _t(res, "upper_cutoff") if res.event("upper_cutoff") else None
    n = len(res.model.spec.stages)

    if res.model.spec.boosters is not None:
        assert _t(res, "booster_burnout") < _t(res, "booster_separation")
        assert _t(res, "booster_separation") < _t(res, "stage1_separation")

    for i in range(1, n):  # every stage but the top one
        cut, sep = _t(res, f"stage{i}_cutoff"), _t(res, f"stage{i}_separation")
        assert cut <= sep, f"stage {i} separated before cutoff"
        nxt = res.event(f"stage{i + 1}_ignition")
        if nxt is not None:
            assert sep <= nxt.t
        if i > 1:
            assert _t(res, f"stage{i - 1}_separation") < cut

    if t_upper is not None:
        assert _t(res, f"stage{n - 1}_separation") < t_upper < t_payload
    fair = res.event("fairing_jettison")
    if fair is not None:
        assert fair.t < t_payload


def test_cg_jumps_at_separation(results):
    """Dropping a spent lower stage pushes the CG toward the nose (smaller station)."""
    for key, res in results.items():
        seps = [e for e in res.events if e.key.startswith("stage") and e.key.endswith("_separation")]
        assert seps, key
        for e in seps:
            assert e.cg_after < e.cg_before, f"{key} {e.key}"
            assert e.mass_after < e.mass_before, f"{key} {e.key}"


def test_standard_atmosphere_sea_level():
    a = atmosphere(0.0)
    assert a.pressure == pytest.approx(101325.0, rel=1e-6)
    assert a.temperature == pytest.approx(288.15, rel=1e-6)
    assert a.density == pytest.approx(1.225, rel=1e-3)
    assert a.speed_of_sound == pytest.approx(340.3, rel=1e-3)
    # 11 km *geometric* altitude (USSA76 table): 22.700 kPa, 216.77 K.
    # (The familiar 22.632 kPa / 216.65 K is at 11 km geopotential height.)
    b = atmosphere(11000.0)
    assert b.pressure == pytest.approx(22700.0, rel=1e-3)
    assert b.temperature == pytest.approx(216.77, rel=1e-3)
