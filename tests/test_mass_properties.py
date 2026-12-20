"""Mass-property tests: liftoff mass, the two-mass CG case, tanks and grains."""
from __future__ import annotations

import math

import pytest

from rocketcg.massprops.components import LiquidTank, PointMass, SolidGrain, mass_properties
from rocketcg.massprops.vehicle import build_vehicle

from .conftest import PRESETS


def data_file_liftoff_mass(spec, db) -> float:
    """Liftoff mass summed straight from the data file (no model code involved)."""
    total = 0.0
    for st in spec.stages:
        total += st.dry_mass + st.propellant_mass
        if st.interstage is not None:
            total += st.interstage.mass
    if spec.boosters is not None:
        motor = db.engines[spec.boosters.motor]
        total += spec.boosters.count * (motor.propellant_mass + motor.inert_mass)
    if spec.fairing is not None:
        total += spec.fairing.mass
    total += spec.payload.mass
    return total


@pytest.mark.parametrize("key", PRESETS)
def test_liftoff_mass_matches_data_file(db, key):
    spec = db.vehicles[key]
    model = build_vehicle(spec, db)
    expected = data_file_liftoff_mass(spec, db)
    got = model.mass_properties(model.initial_propellant(), model.all_groups()).mass
    assert got == pytest.approx(expected, rel=1e-9), f"{key}: model {got:.1f} kg vs data file {expected:.1f} kg"


@pytest.mark.parametrize("key", PRESETS)
def test_simulation_starts_at_liftoff_mass(db, results, key):
    spec = db.vehicles[key]
    assert results[key].data["m"][0] == pytest.approx(data_file_liftoff_mass(spec, db), rel=1e-9)


def test_two_mass_cg():
    """x_cg = (m1 x1 + m2 x2) / (m1 + m2): 3 kg at 0 m and 1 kg at 4 m -> 1 m."""
    parts = [PointMass("A", "g", x_top=0.0, length=0.0, radius=0.0, m=3.0),
             PointMass("B", "g", x_top=4.0, length=0.0, radius=0.0, m=1.0)]
    mp = mass_properties(parts, prop=[])
    assert mp.mass == pytest.approx(4.0)
    assert mp.cg == pytest.approx(1.0)
    # I = 3*1^2 + 1*3^2 = 12 kg m^2 about the CG
    assert mp.inertia == pytest.approx(12.0)


def test_dropping_a_mass_moves_the_cg():
    parts = [PointMass("upper", "upper", x_top=10.0, length=0.0, radius=0.0, m=1000.0),
             PointMass("lower", "lower", x_top=30.0, length=0.0, radius=0.0, m=3000.0)]
    both = mass_properties(parts, [], attached={"upper", "lower"})
    after = mass_properties(parts, [], attached={"upper"})
    assert both.cg == pytest.approx(25.0)
    assert after.cg == pytest.approx(10.0)   # jumps forward to the remaining mass


def test_liquid_tank_cg_moves_aft_as_it_drains():
    """Settled liquid: the level falls, so the tank CG slides toward the tank bottom."""
    area = math.pi * 2.0 ** 2
    tank = LiquidTank("LOX", "s1", x_top=10.0, length=10.0, radius=2.0, uid=0, share=1.0,
                      density=1141.0, area=area)
    full = 1141.0 * area * 10.0
    cgs = [tank.cg([full * f]) for f in (1.0, 0.75, 0.5, 0.25, 0.01)]
    assert cgs[0] == pytest.approx(15.0)              # full tank: CG at mid-tank
    assert all(b > a for a, b in zip(cgs, cgs[1:]))   # station grows = moves aft
    assert cgs[-1] == pytest.approx(20.0, abs=0.06)   # nearly empty: CG at the bottom


def test_solid_grain_cg_stays_put_and_bore_grows():
    grain = SolidGrain("grain", "b", x_top=5.0, length=20.0, radius=1.5, uid=0, density=1770.0)
    full = 1770.0 * math.pi * (1.5 ** 2 - 0.3 ** 2) * 20.0
    bores = [grain.bore_radius([full * f]) for f in (1.0, 0.6, 0.2)]
    assert bores[0] == pytest.approx(0.3, rel=1e-6)
    assert bores[0] < bores[1] < bores[2] < 1.5
    assert {round(grain.cg([full * f]), 9) for f in (1.0, 0.5, 0.1)} == {15.0}
