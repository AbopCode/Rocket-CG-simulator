"""Dialog for building a custom vehicle stage by stage from the engine library."""
from __future__ import annotations

import math

import yaml
from qtpy import QtCore, QtWidgets

from ..data.loader import (BoosterSpec, Database, FairingSpec, InterstageSpec, PayloadSpec, StageSpec,
                           VehicleSpec)
from ..physics.atmosphere import G0
from ..massprops.vehicle import ULLAGE_FILL

SOLID_SKINS = {"SLS_SRB": "srb_white", "S200": "s200_grey"}


def _liquid_length(db: Database, eng_key: str, prop: float, diameter: float, first: bool) -> float:
    e = db.engines[eng_key]
    mr = e.mixture_ratio
    v = (prop * mr / (1 + mr) / db.propellants[e.oxidizer].density
         + prop / (1 + mr) / db.propellants[e.fuel].density) / ULLAGE_FILL
    a = math.pi * (0.97 * diameter / 2) ** 2
    eng_part = 0.85 * e.length if first else 0.15 * e.length
    return round((v / a + eng_part) / 0.85 + 0.5, 1)


def build_custom_spec(db: Database, name: str, rows: list[dict], boosters: dict | None,
                      payload_t: float, fairing: dict) -> VehicleSpec:
    """Create a :class:`VehicleSpec` from simple stage descriptions (bottom -> top).

    Each row: ``{"type": "liquid"|"solid", "engine": key, "count": n,
    "prop_t": t, "dry_t": t, "diameter": m}`` (solid rows take their numbers from the motor).
    """
    stages: list[StageSpec] = []
    for i, r in enumerate(rows):
        e = db.engines[r["engine"]]
        first = i == 0
        if r["type"] == "solid":
            st = StageSpec(
                name=f"Stage {i + 1} ({e.name})", short=f"S{i + 1}", type="solid", engine=e.key, engine_count=1,
                propellant_mass=e.propellant_mass, dry_mass=e.inert_mass, length=e.motor_length,
                diameter=e.diameter, burn_time=e.burn_time, skin=SOLID_SKINS.get(e.key, "light_grey" if i % 2 else "white_paint"))
        else:
            n = int(r["count"])
            prop = float(r["prop_t"]) * 1000
            mdot = n * e.thrust_vac / (e.isp_vac * G0)
            order = [e.fuel, e.oxidizer] if e.fuel == "LH2" else [e.oxidizer, e.fuel]
            st = StageSpec(
                name=f"Stage {i + 1} ({n} x {e.name.split('(')[0].strip()})", short=f"S{i + 1}", type="liquid",
                engine=e.key, engine_count=n, propellant_mass=prop, dry_mass=float(r["dry_t"]) * 1000,
                length=_liquid_length(db, e.key, prop, float(r["diameter"]), first),
                diameter=float(r["diameter"]), burn_time=round(1.3 * prop / mdot, 1),
                tank_order=order, skin="white_paint" if i % 2 == 0 else "light_grey_paint")
        st.ignition_mode = "liftoff" if first else "after_separation"
        st.ignition_delay = 2.0
        st.separation_delay = 2.0
        st.residual_fraction = 0.01
        stages.append(st)
    # interstages (drop with the stage below)
    for i in range(len(stages) - 1):
        up = stages[i + 1]
        eu = db.engines[up.engine]
        above = sum(s.propellant_mass + s.dry_mass for s in stages[i + 1:]) + payload_t * 1000
        up_len = eu.length * 1.1 if up.type == "liquid" else 0.0
        stages[i].interstage = InterstageSpec(name=f"Interstage {i + 1}/{i + 2}", mass=round(0.012 * above, -1),
                                              length=round(0.35 * up.diameter + up_len + 0.5, 1),
                                              skin="carbon_fibre" if i == 0 else "white_paint")
    b = None
    if boosters and boosters.get("motor"):
        b = BoosterSpec(motor=boosters["motor"], count=int(boosters.get("count", 2)), separation_delay=1.0,
                        base_offset=0.0, skin=SOLID_SKINS.get(boosters["motor"], "srb_white"))
    top_d = stages[-1].diameter
    fd = max(float(fairing["diameter"]), top_d)
    fl = float(fairing["length"])
    f = FairingSpec(type="clamshell", name="Payload fairing", mass=float(fairing["mass_t"]) * 1000, length=fl,
                    diameter=fd, jettison_mode="altitude", jettison_altitude_km=110.0, jettison_q_Pa=100.0)
    pl = PayloadSpec(name="Payload", style="satellite", mass=payload_t * 1000, length=round(min(5.0, 0.6 * fl), 1),
                     diameter=round(0.75 * fd, 1))
    return VehicleSpec(key="CUSTOM", name=name, mission="Custom vehicle", site="SHAR", stages=stages, fairing=f,
                       payload=pl, boosters=b,
                       defaults=dict(pitch_kick_time_s=8.0, pitch_kick_angle_deg=2.5, kick_duration_s=10.0,
                                     payload_coast_s=10.0))


def spec_to_yaml(spec: VehicleSpec) -> str:
    """Write a vehicle in the data-file schema (all numbers flagged as estimates)."""
    def n(v, note="Custom vehicle built in the app"):
        return {"v": round(float(v), 3), "src": f"EST - {note}", "est": True}
    stages = []
    for s in spec.stages:
        d = {"name": s.name, "short": s.short, "type": s.type, "engine": s.engine, "engine_count": s.engine_count,
             "propellant_mass_kg": n(s.propellant_mass), "dry_mass_kg": n(s.dry_mass), "length_m": n(s.length),
             "diameter_m": n(s.diameter), "burn_time_s": n(s.burn_time),
             "ignition": {"mode": s.ignition_mode} if s.ignition_mode == "liftoff"
             else {"mode": "after_separation", "delay_s": n(s.ignition_delay)},
             "separation_delay_s": n(s.separation_delay), "residual_fraction": n(s.residual_fraction),
             "skin": s.skin}
        if s.type == "liquid":
            d["tank_order"] = list(s.tank_order)
        if s.interstage:
            d["interstage_above"] = {"name": s.interstage.name, "mass_kg": n(s.interstage.mass),
                                     "length_m": n(s.interstage.length), "skin": s.interstage.skin}
        stages.append(d)
    v = {"name": spec.name, "mission": spec.mission, "site": spec.site, "stages": stages,
         "fairing": {"type": "clamshell", "name": spec.fairing.name, "mass_kg": n(spec.fairing.mass),
                     "length_m": n(spec.fairing.length), "diameter_m": n(spec.fairing.diameter),
                     "jettison": {"mode": "altitude", "altitude_km": spec.fairing.jettison_altitude_km, "q_Pa": 100}},
         "payload": {"name": spec.payload.name, "style": spec.payload.style, "mass_kg": n(spec.payload.mass),
                     "length_m": n(spec.payload.length), "diameter_m": n(spec.payload.diameter)},
         "defaults": dict(spec.defaults)}
    if spec.boosters:
        v["boosters"] = {"motor": spec.boosters.motor, "count": spec.boosters.count,
                         "separation_delay_s": n(spec.boosters.separation_delay),
                         "base_offset_m": n(spec.boosters.base_offset), "skin": spec.boosters.skin}
    key = "".join(ch if ch.isalnum() else "_" for ch in spec.name.upper())
    return yaml.safe_dump({key: v}, sort_keys=False, width=120)


# --------------------------------------------------------------------------- #
class CustomBuilderDialog(QtWidgets.QDialog):
    COLS = ("Type", "Engine / motor", "Count", "Propellant [t]", "Dry mass [t]", "Diameter [m]")

    def __init__(self, db: Database, parent=None):
        super().__init__(parent)
        self.db = db
        self.setWindowTitle("Build a custom vehicle")
        self.resize(860, 560)
        self.spec: VehicleSpec | None = None
        self.liquids = [k for k, e in db.engines.items() if e.kind == "liquid"]
        self.solids = [k for k, e in db.engines.items() if e.kind == "solid"]

        lay = QtWidgets.QVBoxLayout(self)
        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("Name:"))
        self.name = QtWidgets.QLineEdit("My launcher")
        top.addWidget(self.name, 1)
        top.addWidget(QtWidgets.QLabel("Start from:"))
        self.template = QtWidgets.QComboBox()
        self.template.addItems(["Solid first stage + 2 liquid stages", "All-liquid two-stage",
                                "Boosters + liquid core + upper stage"])
        self.template.currentIndexChanged.connect(self._load_template)
        top.addWidget(self.template)
        lay.addLayout(top)

        lay.addWidget(QtWidgets.QLabel("<b>Stages</b> (row 1 = first stage at the bottom). Solid stages take mass "
                                       "and size from the motor; liquid stage length is sized from tank volume."))
        self.table = QtWidgets.QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QtWidgets.QHeaderView.Fixed)
        self.table.setColumnWidth(1, 260)
        lay.addWidget(self.table, 1)
        row = QtWidgets.QHBoxLayout()
        add = QtWidgets.QPushButton("+ Add stage on top")
        add.clicked.connect(lambda: self._add_row({"type": "liquid", "engine": "CE20", "count": 1, "prop_t": 20,
                                                   "dry_t": 3, "diameter": 3.0}))
        rem = QtWidgets.QPushButton("- Remove top stage")
        rem.clicked.connect(self._remove_row)
        row.addWidget(add)
        row.addWidget(rem)
        row.addStretch(1)
        lay.addLayout(row)

        form = QtWidgets.QGridLayout()
        self.b_motor = QtWidgets.QComboBox()
        self.b_motor.addItem("None", None)
        for k in self.solids:
            self.b_motor.addItem(db.engines[k].name, k)
        self.b_count = QtWidgets.QSpinBox()
        self.b_count.setRange(2, 6)
        self.b_count.setSingleStep(2)
        self.payload = self._dspin(0.1, 200, 3.0, 1, " t")
        self.f_d = self._dspin(1.0, 12, 4.0, 1, " m")
        self.f_l = self._dspin(3.0, 30, 9.0, 1, " m")
        self.f_m = self._dspin(0.2, 20, 1.5, 1, " t")
        form.addWidget(QtWidgets.QLabel("Strap-on boosters:"), 0, 0)
        form.addWidget(self.b_motor, 0, 1)
        form.addWidget(QtWidgets.QLabel("count:"), 0, 2)
        form.addWidget(self.b_count, 0, 3)
        form.addWidget(QtWidgets.QLabel("Payload mass:"), 1, 0)
        form.addWidget(self.payload, 1, 1)
        form.addWidget(QtWidgets.QLabel("Fairing  diameter / length / mass:"), 2, 0)
        fl = QtWidgets.QHBoxLayout()
        for w in (self.f_d, self.f_l, self.f_m):
            fl.addWidget(w)
        form.addLayout(fl, 2, 1, 1, 3)
        lay.addLayout(form)
        for w in (self.b_motor, self.b_count, self.payload, self.f_d, self.f_l, self.f_m):
            sig = w.currentIndexChanged if isinstance(w, QtWidgets.QComboBox) else w.valueChanged
            sig.connect(self._update_summary)

        self.summary = QtWidgets.QLabel()
        self.summary.setWordWrap(True)
        self.summary.setStyleSheet(
            "QLabel{background:#f3f6fa;color:#1b2430;border:1px solid #cfd8e3;padding:6px;}")
        lay.addWidget(self.summary)

        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        self.yaml_btn = bb.addButton("Export YAML...", QtWidgets.QDialogButtonBox.ActionRole)
        self.yaml_btn.clicked.connect(self._export_yaml)
        bb.button(QtWidgets.QDialogButtonBox.Ok).setText("Use this vehicle")
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self._load_template(0)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _dspin(lo, hi, val, dec, suffix=""):
        s = QtWidgets.QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setDecimals(dec)
        s.setValue(val)
        s.setSuffix(suffix)
        return s

    def _load_template(self, idx: int) -> None:
        self.table.setRowCount(0)
        if idx == 0:
            rows = [{"type": "solid", "engine": "S200", "count": 1, "prop_t": 207, "dry_t": 31, "diameter": 3.2},
                    {"type": "liquid", "engine": "Vikas", "count": 1, "prop_t": 40, "dry_t": 5, "diameter": 2.8},
                    {"type": "liquid", "engine": "CE20", "count": 1, "prop_t": 15, "dry_t": 3, "diameter": 2.8}]
            self.b_motor.setCurrentIndex(0)
            self.payload.setValue(2.0)
            self.f_d.setValue(3.4)
        elif idx == 1:
            rows = [{"type": "liquid", "engine": "Merlin1D", "count": 9, "prop_t": 400, "dry_t": 26, "diameter": 3.7},
                    {"type": "liquid", "engine": "MVac", "count": 1, "prop_t": 100, "dry_t": 4.5, "diameter": 3.7}]
            self.b_motor.setCurrentIndex(0)
            self.payload.setValue(10.0)
            self.f_d.setValue(5.0)
        else:
            rows = [{"type": "liquid", "engine": "RS25", "count": 2, "prop_t": 300, "dry_t": 35, "diameter": 6.0},
                    {"type": "liquid", "engine": "J2", "count": 1, "prop_t": 60, "dry_t": 8, "diameter": 5.0}]
            self.b_motor.setCurrentIndex(self.b_motor.findData("S200"))
            self.b_count.setValue(2)
            self.payload.setValue(10.0)
            self.f_d.setValue(5.0)
        for r in rows:
            self._add_row(r)
        self._update_summary()

    def _add_row(self, r: dict) -> None:
        i = self.table.rowCount()
        self.table.insertRow(i)
        typ = QtWidgets.QComboBox()
        typ.addItems(["liquid", "solid"])
        typ.setCurrentText(r["type"])
        eng = QtWidgets.QComboBox()
        cnt = QtWidgets.QSpinBox()
        cnt.setRange(1, 12)
        cnt.setValue(int(r["count"]))
        prop = self._dspin(0.5, 3000, r["prop_t"], 1)
        dry = self._dspin(0.1, 300, r["dry_t"], 1)
        dia = self._dspin(0.5, 12, r["diameter"], 2)
        for c, w in enumerate((typ, eng, cnt, prop, dry, dia)):
            self.table.setCellWidget(i, c, w)

        def fill_engines():
            eng.blockSignals(True)
            eng.clear()
            keys = self.solids if typ.currentText() == "solid" else self.liquids
            for k in keys:
                eng.addItem(self.db.engines[k].name, k)
            j = eng.findData(r["engine"])
            eng.setCurrentIndex(max(0, j))
            eng.blockSignals(False)
            solid = typ.currentText() == "solid"
            for w in (cnt, prop, dry, dia):
                w.setEnabled(not solid)
            sync_solid()

        def sync_solid():
            if typ.currentText() == "solid":
                m = self.db.engines[eng.currentData()]
                cnt.setValue(1)
                prop.setValue(m.propellant_mass / 1000)
                dry.setValue(m.inert_mass / 1000)
                dia.setValue(m.diameter)
            self._update_summary()

        typ.currentIndexChanged.connect(fill_engines)
        eng.currentIndexChanged.connect(sync_solid)
        for w in (cnt, prop, dry, dia):
            w.valueChanged.connect(self._update_summary)
        fill_engines()

    def _remove_row(self) -> None:
        if self.table.rowCount() > 1:
            self.table.removeRow(self.table.rowCount() - 1)
            self._update_summary()

    def rows(self) -> list[dict]:
        out = []
        for i in range(self.table.rowCount()):
            w = [self.table.cellWidget(i, c) for c in range(len(self.COLS))]
            out.append({"type": w[0].currentText(), "engine": w[1].currentData(), "count": w[2].value(),
                        "prop_t": w[3].value(), "dry_t": w[4].value(), "diameter": w[5].value()})
        return out

    def _build(self) -> VehicleSpec:
        boosters = {"motor": self.b_motor.currentData(), "count": self.b_count.value()} if self.b_motor.currentData() else None
        return build_custom_spec(self.db, self.name.text().strip() or "Custom vehicle", self.rows(), boosters,
                                 self.payload.value(),
                                 {"diameter": self.f_d.value(), "length": self.f_l.value(), "mass_t": self.f_m.value()})

    def _update_summary(self, *_):
        if self.table.rowCount() == 0:
            return
        try:
            spec = self._build()
        except Exception as exc:  # pragma: no cover - UI feedback only
            self.summary.setText(f"<span style='color:#b00'>Invalid: {exc}</span>")
            return
        db = self.db
        m_stack = spec.payload.mass + spec.fairing.mass
        m_stages = [s.propellant_mass + s.dry_mass + (s.interstage.mass if s.interstage else 0) for s in spec.stages]
        m0 = m_stack + sum(m_stages)
        F = 0.0
        if spec.boosters:
            mo = db.engines[spec.boosters.motor]
            m0 += spec.boosters.count * (mo.propellant_mass + mo.inert_mass)
            F += spec.boosters.count * mo.propellant_mass / mo.burn_time * mo.isp_sl * G0
        s0 = spec.stages[0]
        e0 = db.engines[s0.engine]
        if s0.type == "liquid":
            F += s0.engine_count * e0.thrust_sl
        else:
            F += e0.propellant_mass / e0.burn_time * e0.isp_sl * G0
        tw = F / (m0 * G0)
        dv_txt = []
        total = 0.0
        for k, s in enumerate(spec.stages):
            above = m_stack + sum(m_stages[k + 1:])
            mi = above + m_stages[k]
            mf = mi - s.propellant_mass * (1 - s.residual_fraction)
            dv = db.engines[s.engine].isp_vac * G0 * math.log(mi / mf)
            total += dv
            dv_txt.append(f"S{k + 1}: {dv / 1000:.2f}")
        col = "#0a7d2c" if tw >= 1.15 else ("#b06d00" if tw >= 1.0 else "#b00020")
        note = " (boosters add more)" if spec.boosters else ""
        self.summary.setText(
            f"Liftoff mass <b>{m0 / 1000:.1f} t</b> &nbsp;|&nbsp; liftoff thrust-to-weight "
            f"<b style='color:{col}'>{tw:.2f}</b> &nbsp;|&nbsp; ideal vacuum &Delta;v by stage (km/s): "
            f"{', '.join(dv_txt)} &rarr; <b>{total / 1000:.2f} km/s</b>{note}<br>"
            f"Orbit needs roughly 9.3-9.5 km/s including losses. T/W must be above 1 to leave the pad "
            f"(1.2-1.5 is typical).")

    def _accept(self) -> None:
        try:
            self.spec = self._build()
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Invalid vehicle", str(exc))
            return
        self.accept()

    def _export_yaml(self) -> None:
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export vehicle as YAML", "custom_vehicle.yaml",
                                                        "YAML (*.yaml)")
        if path:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("# Paste this block under `vehicles:` in rocket_data.yaml\n")
                fh.write(spec_to_yaml(self._build()))


_ = QtCore
