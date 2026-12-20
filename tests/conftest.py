"""Shared fixtures: the data file is loaded once and every preset is simulated once."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rocketcg.data import load_database  # noqa: E402
from rocketcg.physics.setup import run_vehicle  # noqa: E402

PRESETS = ["SLS_B1", "LVM3", "F9_B5", "SATURN_V"]


@pytest.fixture(scope="session")
def db():
    return load_database()


@pytest.fixture(scope="session")
def results(db):
    return {key: run_vehicle(db.vehicles[key], db) for key in PRESETS}
