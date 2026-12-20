"""Main application window: controls | 3D view + timeline | plots and tables."""
from __future__ import annotations

import time
import traceback
from pathlib import Path

from qtpy import QtCore, QtGui, QtWidgets
from pyvistaqt import QtInteractor

from ..data.loader import Database, VehicleSpec
from ..export import export_csv, render_movie
from ..physics.setup import default_config, run_vehicle
from ..physics.simulator import SimConfig, SimResult
from ..render.scene import RocketScene
from ..sanity import sanity_report
from .custom_builder import CustomBuilderDialog
from .plots import EVENT_COLORS, CompareChart, LivePlots, results_rows

SPEEDS = [1, 2, 5, 10, 20, 50]
QUALITY_LABELS = {"high": "High (PBR + ambient occlusion)", "medium": "Medium (PBR)", "basic": "Basic (fast, safe)"}


def _spin(lo, hi, val, dec=1, step=1.0, suffix=""):
    s = QtWidgets.QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setSingleStep(step)
    s.setValue(val)
    s.setSuffix(suffix)
    s.setKeyboardTracking(False)
    return s


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, db: Database, quality: str = "high", start_vehicle: str | None = None):
        super().__init__()
        self.db = db
        self.quality = quality
        self.res: SimResult | None = None
        self.t = 0.0
        self.playing = False
        self._last_tick = time.perf_counter()
        self._last_plot = 0.0
        self._custom_count = 0
        self.setWindowTitle("Rocket CG Simulator - centre of gravity during ascent")
        self.resize(1680, 980)

        # ---------------- central layout -------------------------------
        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.setCentralWidget(split)
        split.addWidget(self._build_controls())

        mid = QtWidgets.QWidget()
        self.mid_lay = QtWidgets.QVBoxLayout(mid)
        self.mid_lay.setContentsMargins(0, 0, 0, 0)
        self.mid_lay.setSpacing(2)
        self._make_view()
        self.mid_lay.addWidget(self._build_transport())
        split.addWidget(mid)

        self.tabs = QtWidgets.QTabWidget()
        self.plots = LivePlots()
        self.tabs.addTab(self.plots, "Live plots")
        self.tabs.addTab(self._build_events_tab(), "Results table")
        self.tabs.addTab(self._build_compare_tab(), "Compare")
        self.sanity_text = QtWidgets.QPlainTextEdit()
        self.sanity_text.setReadOnly(True)
        self.sanity_text.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
        self.tabs.addTab(self.sanity_text, "Sanity check")
        self.tabs.addTab(self._build_sources_tab(), "Data sources")
        split.addWidget(self.tabs)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 3)
        split.setStretchFactor(2, 2)
        split.setSizes([340, 860, 520])

        self.status = self.statusBar()
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(16)
        self.timer.timeout.connect(self._tick)
        self.timer.start()

        if start_vehicle and start_vehicle in db.vehicles:
            self.vehicle_combo.setCurrentIndex(self.vehicle_combo.findData(start_vehicle))
        self._vehicle_changed()
        self.run_simulation()

    # ------------------------------------------------------------------ #
    # Widgets
    # ------------------------------------------------------------------ #
    def _make_view(self) -> None:
        self.view = QtInteractor(self, multi_samples=4)
        self.view.setMinimumSize(480, 400)
        self.scene = RocketScene(self.view, self.quality)
        self.mid_lay.insertWidget(0, self.view, 1)
        # Grabbing the view with the mouse switches to the free camera, so the
        # preset camera does not snap back while the animation plays.
        for ev in ("LeftButtonPressEvent", "MiddleButtonPressEvent", "RightButtonPressEvent",
                   "MouseWheelForwardEvent", "MouseWheelBackwardEvent"):
            self.view.iren.add_observer(ev, self._user_camera)

    def _user_camera(self, *_) -> None:
        if self.scene.camera_mode != "free" and hasattr(self, "cam_buttons"):
            self.scene.camera_mode = "free"
            self.cam_buttons["free"].setChecked(True)
            self.status.showMessage("Free camera (you moved the view). Click Side / Chase / CG close-up to go back.")

    def _build_controls(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.setSpacing(6)

        g = QtWidgets.QGroupBox("Vehicle")
        f = QtWidgets.QVBoxLayout(g)
        self.vehicle_combo = QtWidgets.QComboBox()
        for k, v in self.db.vehicles.items():
            self.vehicle_combo.addItem(v.name, k)
        self.vehicle_combo.currentIndexChanged.connect(self._vehicle_changed)
        f.addWidget(self.vehicle_combo)
        self.mission_lbl = QtWidgets.QLabel()
        self.mission_lbl.setWordWrap(True)
        self.mission_lbl.setStyleSheet("color:#555;")
        f.addWidget(self.mission_lbl)
        b = QtWidgets.QPushButton("Build custom vehicle...")
        b.clicked.connect(self._custom)
        f.addWidget(b)
        lay.addWidget(g)

        g = QtWidgets.QGroupBox("Launch site")
        fl = QtWidgets.QFormLayout(g)
        self.site_combo = QtWidgets.QComboBox()
        for k, s in self.db.sites.items():
            self.site_combo.addItem(f"{s['name']} ({s['latitude_deg']} N)", k)
        self.site_combo.addItem("Custom latitude", None)
        self.site_combo.currentIndexChanged.connect(self._site_changed)
        self.lat = _spin(-90, 90, 13.7, 1, 0.5, " deg")
        self.rot = QtWidgets.QCheckBox("Include Earth rotation")
        fl.addRow(self.site_combo)
        fl.addRow("Latitude", self.lat)
        fl.addRow(self.rot)
        lay.addWidget(g)

        g = QtWidgets.QGroupBox("Guidance: vertical rise -> kick -> gravity turn")
        fl = QtWidgets.QFormLayout(g)
        self.kick_t = _spin(1, 60, 8, 1, 0.5, " s")
        self.kick_a = _spin(0.05, 20, 2.0, 2, 0.1, " deg")
        self.kick_d = _spin(1, 30, 10, 1, 1, " s")
        self.hold = QtWidgets.QCheckBox("Hold altitude above 90 km")
        self.hold.setChecked(True)
        self.hold.setToolTip("If the vehicle starts to fall back in vacuum, raise the nose just enough to stop it\n"
                             "(a simple stand-in for real closed-loop guidance).")
        fl.addRow("Pitch-over time", self.kick_t)
        fl.addRow("Pitch-over angle", self.kick_a)
        fl.addRow("Kick duration", self.kick_d)
        fl.addRow(self.hold)
        lay.addWidget(g)

        g = QtWidgets.QGroupBox("Events and payload")
        fl = QtWidgets.QFormLayout(g)
        self.f_mode = QtWidgets.QComboBox()
        self.f_mode.addItem("at altitude", "altitude")
        self.f_mode.addItem("when q drops below", "q")
        self.f_mode.currentIndexChanged.connect(self._fmode_changed)
        self.f_alt = _spin(30, 300, 110, 0, 5, " km")
        self.f_q = _spin(1, 5000, 100, 0, 10, " Pa")
        self.payload = _spin(0.1, 200, 5, 2, 0.5, " t")
        self.coast = _spin(0, 600, 10, 0, 5, " s")
        self.dt = QtWidgets.QComboBox()
        for v in (0.05, 0.1, 0.2):
            self.dt.addItem(f"{v} s", v)
        self.dt.setCurrentIndex(1)
        fl.addRow("Fairing jettison", self.f_mode)
        fl.addRow("  altitude", self.f_alt)
        fl.addRow("  dynamic pressure", self.f_q)
        fl.addRow("Payload mass", self.payload)
        fl.addRow("Coast before release", self.coast)
        fl.addRow("RK4 time step", self.dt)
        lay.addWidget(g)

        self.run_btn = QtWidgets.QPushButton("Run simulation")
        self.run_btn.setMinimumHeight(38)
        self.run_btn.setStyleSheet("QPushButton{font-weight:bold;font-size:14px;background:#1f6fd1;color:white;"
                                   "border-radius:5px;} QPushButton:hover{background:#2b80ea;}")
        self.run_btn.clicked.connect(self.run_simulation)
        lay.addWidget(self.run_btn)

        g = QtWidgets.QGroupBox("Display")
        gl = QtWidgets.QGridLayout(g)
        self.xray = QtWidgets.QCheckBox("X-ray (tanks and grains)")
        self.xray.toggled.connect(lambda on: (self.scene.set_xray(on), self._refresh_view()))
        self.tilt = QtWidgets.QCheckBox("Tilt with flight path")
        self.tilt.setChecked(True)
        self.tilt.toggled.connect(lambda on: (setattr(self.scene, "show_tilt", on), self._refresh_view()))
        self.ruler = QtWidgets.QCheckBox("Station ruler")
        self.ruler.setChecked(True)
        self.ruler.toggled.connect(lambda on: (setattr(self.scene, "show_ruler", on), self._refresh_view()))
        self.plumes = QtWidgets.QCheckBox("Exhaust plumes")
        self.plumes.setChecked(True)
        self.plumes.toggled.connect(lambda on: (setattr(self.scene, "show_plumes", on), self._refresh_view()))
        gl.addWidget(self.xray, 0, 0, 1, 2)
        gl.addWidget(self.tilt, 1, 0, 1, 2)
        gl.addWidget(self.ruler, 2, 0)
        gl.addWidget(self.plumes, 2, 1)
        cams = [("Side", "side"), ("Chase", "chase"), ("CG close-up", "cg"), ("Free orbit", "free")]
        self.cam_group = QtWidgets.QButtonGroup(self)
        self.cam_buttons: dict[str, QtWidgets.QPushButton] = {}
        for i, (lbl, mode) in enumerate(cams):
            rb = QtWidgets.QPushButton(lbl)
            self.cam_buttons[mode] = rb
            rb.setCheckable(True)
            rb.setChecked(mode == "side")
            rb.clicked.connect(lambda _=False, m=mode: self._camera(m))
            self.cam_group.addButton(rb)
            gl.addWidget(rb, 3 + i // 2, i % 2)
        self.quality_combo = QtWidgets.QComboBox()
        for k, lbl in QUALITY_LABELS.items():
            self.quality_combo.addItem(lbl, k)
        self.quality_combo.setCurrentIndex(self.quality_combo.findData(self.quality))
        self.quality_combo.currentIndexChanged.connect(self._quality_changed)
        gl.addWidget(QtWidgets.QLabel("Render quality"), 5, 0)
        gl.addWidget(self.quality_combo, 6, 0, 1, 2)
        lay.addWidget(g)

        g = QtWidgets.QGroupBox("Export")
        gl = QtWidgets.QGridLayout(g)
        for i, (lbl, fn) in enumerate((("CSV history", self._export_csv), ("3D view PNG", self._export_png),
                                       ("Plots PNG", self._export_plots), ("MP4 video", self._export_mp4))):
            b = QtWidgets.QPushButton(lbl)
            b.clicked.connect(fn)
            gl.addWidget(b, i // 2, i % 2)
        lay.addWidget(g)
        lay.addStretch(1)

        sc = QtWidgets.QScrollArea()
        sc.setWidget(w)
        sc.setWidgetResizable(True)
        sc.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        sc.setMinimumWidth(max(300, w.sizeHint().width() + sc.verticalScrollBar().sizeHint().width() + 4))
        sc.setFrameShape(QtWidgets.QFrame.NoFrame)
        return sc

    def _build_transport(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        lay = QtWidgets.QHBoxLayout(w)
        lay.setContentsMargins(6, 2, 6, 4)
        st = self.style()
        self.btn_restart = QtWidgets.QToolButton()
        self.btn_restart.setIcon(st.standardIcon(QtWidgets.QStyle.SP_MediaSkipBackward))
        self.btn_restart.setToolTip("Back to liftoff")
        self.btn_restart.clicked.connect(lambda: self.seek(0.0))
        self.btn_prev = QtWidgets.QToolButton()
        self.btn_prev.setIcon(st.standardIcon(QtWidgets.QStyle.SP_MediaSeekBackward))
        self.btn_prev.setToolTip("Previous event")
        self.btn_prev.clicked.connect(lambda: self._jump_event(-1))
        self.btn_play = QtWidgets.QToolButton()
        self.btn_play.setIcon(st.standardIcon(QtWidgets.QStyle.SP_MediaPlay))
        self.btn_play.setToolTip("Play / pause (space)")
        self.btn_play.clicked.connect(self.toggle_play)
        self.btn_next = QtWidgets.QToolButton()
        self.btn_next.setIcon(st.standardIcon(QtWidgets.QStyle.SP_MediaSeekForward))
        self.btn_next.setToolTip("Next event (jumps just before it)")
        self.btn_next.clicked.connect(lambda: self._jump_event(+1))
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setRange(0, 10000)
        self.slider.sliderMoved.connect(lambda v: self.seek(v / 10000 * self.scene.t_max, from_slider=True))
        self.slider.sliderPressed.connect(lambda: self.seek(self.slider.value() / 10000 * self.scene.t_max, True))
        self.time_lbl = QtWidgets.QLabel("T+ 0.0 s")
        self.time_lbl.setMinimumWidth(130)
        self.time_lbl.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
        self.speed = QtWidgets.QComboBox()
        for s in SPEEDS:
            self.speed.addItem(f"{s}x", s)
        self.speed.setCurrentIndex(3)
        for wd in (self.btn_restart, self.btn_prev, self.btn_play, self.btn_next):
            wd.setIconSize(QtCore.QSize(22, 22))
            lay.addWidget(wd)
        lay.addWidget(self.slider, 1)
        lay.addWidget(self.time_lbl)
        lay.addWidget(QtWidgets.QLabel("Speed"))
        lay.addWidget(self.speed)
        QtWidgets.QShortcut(QtGui.QKeySequence(QtCore.Qt.Key_Space), self, self.toggle_play)
        QtWidgets.QShortcut(QtGui.QKeySequence(QtCore.Qt.Key_Right), self, lambda: self._jump_event(+1))
        QtWidgets.QShortcut(QtGui.QKeySequence(QtCore.Qt.Key_Left), self, lambda: self._jump_event(-1))
        QtWidgets.QShortcut(QtGui.QKeySequence("X"), self, lambda: self.xray.toggle())
        return w

    def _build_events_tab(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.addWidget(QtWidgets.QLabel("CG position and mass at each event. Double-click a row to jump there."))
        cols = ["T+ [s]", "Event", "Alt [km]", "Mass [t]", "CG from nose [m]", "CG from base [m]",
                "Jump at event [m]", "Shift since previous [m]", "Shift since liftoff [m]"]
        self.ev_table = QtWidgets.QTableWidget(0, len(cols))
        self.ev_table.setHorizontalHeaderLabels(cols)
        self.ev_table.verticalHeader().setVisible(False)
        self.ev_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.ev_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.ev_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        self.ev_table.horizontalHeader().setStretchLastSection(True)
        self.ev_table.cellDoubleClicked.connect(self._event_row_clicked)
        self.ev_table.currentCellChanged.connect(lambda r, *_: self._show_event_label(r))
        lay.addWidget(self.ev_table, 1)
        self.ev_label = QtWidgets.QLabel()
        self.ev_label.setWordWrap(True)
        self.ev_label.setStyleSheet("QLabel{background:#fff8e1;border:1px solid #f0d58a;padding:6px;}")
        lay.addWidget(self.ev_label)
        return w

    def _build_compare_tab(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        row = QtWidgets.QHBoxLayout()
        self.cmp_a = QtWidgets.QComboBox()
        self.cmp_b = QtWidgets.QComboBox()
        self._fill_compare_combos()
        btn = QtWidgets.QPushButton("Compare")
        btn.clicked.connect(self._compare)
        row.addWidget(self.cmp_a, 1)
        row.addWidget(QtWidgets.QLabel("vs"))
        row.addWidget(self.cmp_b, 1)
        row.addWidget(btn)
        lay.addLayout(row)
        tip = QtWidgets.QLabel("Tip: compare LVM3 (two big solid boosters) with Falcon 9 (all liquid). Each vehicle "
                               "uses its own default settings from the data file.")
        tip.setWordWrap(True)
        tip.setStyleSheet("color:#555;")
        lay.addWidget(tip)
        self.cmp_chart = CompareChart()
        lay.addWidget(self.cmp_chart, 1)
        return w

    def _fill_compare_combos(self) -> None:
        for c in (self.cmp_a, self.cmp_b):
            cur = c.currentData()
            c.blockSignals(True)
            c.clear()
            for k, v in self.db.vehicles.items():
                c.addItem(v.name, k)
            if cur:
                c.setCurrentIndex(max(0, c.findData(cur)))
            c.blockSignals(False)
        if self.cmp_a.currentData() is None or self.cmp_a.currentData() == self.cmp_b.currentData():
            self.cmp_a.setCurrentIndex(max(0, self.cmp_a.findData("LVM3")))
            self.cmp_b.setCurrentIndex(max(0, self.cmp_b.findData("F9_B5")))

    def _build_sources_tab(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        top = QtWidgets.QHBoxLayout()
        self.src_filter = QtWidgets.QLineEdit()
        self.src_filter.setPlaceholderText("Filter (e.g. LVM3, thrust, EST)...")
        self.src_only_est = QtWidgets.QCheckBox("Only estimated values")
        top.addWidget(self.src_filter, 1)
        top.addWidget(self.src_only_est)
        lay.addLayout(top)
        self.src_table = QtWidgets.QTableWidget(0, 4)
        self.src_table.setHorizontalHeaderLabels(["Parameter", "Value", "Source", "Estimated?"])
        self.src_table.verticalHeader().setVisible(False)
        self.src_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.src_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        self.src_table.horizontalHeader().setStretchLastSection(False)
        self.src_table.horizontalHeader().setSectionResizeMode(2, QtWidgets.QHeaderView.Stretch)
        lay.addWidget(self.src_table, 1)
        refs = "<br>".join(f"<b>{k}</b>: {v}" for k, v in self.db.references.items())
        lbl = QtWidgets.QLabel(f"<small>{refs}</small>")
        lbl.setWordWrap(True)
        sa = QtWidgets.QScrollArea()
        sa.setWidget(lbl)
        sa.setWidgetResizable(True)
        sa.setMaximumHeight(170)
        lay.addWidget(sa)
        self.src_filter.textChanged.connect(self._fill_sources)
        self.src_only_est.toggled.connect(self._fill_sources)
        self._fill_sources()
        return w

    def _fill_sources(self, *_):
        flt = self.src_filter.text().lower().strip()
        rows = [r for r in self.db.sources
                if (not flt or flt in f"{r.path} {r.source} {r.value}".lower())
                and (r.estimated or not self.src_only_est.isChecked())]
        t = self.src_table
        t.setRowCount(len(rows))
        amber = QtGui.QColor("#fff1cc")
        for i, r in enumerate(rows):
            val = r.value if not isinstance(r.value, list) else f"table ({len(r.value)} points)"
            items = [r.path, str(val), r.source, "estimated" if r.estimated else "published"]
            for c, txt in enumerate(items):
                it = QtWidgets.QTableWidgetItem(txt)
                if r.estimated:
                    it.setBackground(amber)
                t.setItem(i, c, it)

    # ------------------------------------------------------------------ #
    # Control logic
    # ------------------------------------------------------------------ #
    def current_spec(self) -> VehicleSpec:
        return self.db.vehicles[self.vehicle_combo.currentData()]

    def _vehicle_changed(self, *_):
        spec = self.current_spec()
        cfg = default_config(spec, self.db)
        self.mission_lbl.setText(f"{spec.mission}<br>{len(spec.stages)} stages"
                                 + (f" + {spec.boosters.count} boosters" if spec.boosters else ""))
        self.kick_t.setValue(cfg.pitch_kick_time_s)
        self.kick_a.setValue(cfg.pitch_kick_angle_deg)
        self.kick_d.setValue(cfg.kick_duration_s)
        self.coast.setValue(cfg.payload_coast_s)
        self.f_mode.setCurrentIndex(self.f_mode.findData(cfg.fairing_mode))
        self.f_alt.setValue(cfg.fairing_altitude_km)
        self.f_q.setValue(cfg.fairing_q_Pa)
        self.payload.setValue(spec.payload.mass / 1000)
        idx = self.site_combo.findData(spec.site)
        self.site_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self._site_changed()
        self._fmode_changed()

    def _site_changed(self, *_):
        k = self.site_combo.currentData()
        if k is not None:
            self.lat.setValue(float(self.db.sites[k]["latitude_deg"]))
        self.lat.setEnabled(k is None)

    def _fmode_changed(self, *_):
        alt = self.f_mode.currentData() == "altitude"
        self.f_alt.setEnabled(alt)
        self.f_q.setEnabled(not alt)

    def make_config(self) -> SimConfig:
        return SimConfig(
            pitch_kick_time_s=self.kick_t.value(), pitch_kick_angle_deg=self.kick_a.value(),
            kick_duration_s=self.kick_d.value(), earth_rotation=self.rot.isChecked(), latitude_deg=self.lat.value(),
            dt=float(self.dt.currentData()), fairing_mode=self.f_mode.currentData(),
            fairing_altitude_km=self.f_alt.value(), fairing_q_Pa=self.f_q.value(),
            payload_coast_s=self.coast.value(), altitude_hold=self.hold.isChecked())

    def run_simulation(self) -> None:
        spec = self.current_spec().copy()
        spec.payload.mass = self.payload.value() * 1000
        cfg = self.make_config()
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            t0 = time.perf_counter()
            res = run_vehicle(spec, self.db, cfg)
            dt = time.perf_counter() - t0
        except Exception as exc:
            QtWidgets.QApplication.restoreOverrideCursor()
            QtWidgets.QMessageBox.critical(self, "Simulation failed", f"{exc}\n\n{traceback.format_exc()}")
            return
        report = sanity_report(res)
        print("\n" + report + "\n", flush=True)
        self.res = res
        try:
            self.scene.load(res)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self.plots.set_result(res)
        self._fill_events(res)
        self.sanity_text.setPlainText(report)
        msg = f"{spec.name}: {len(res.t)} RK4 steps in {dt:.2f} s, {len(res.events)} events."
        if res.warnings:
            msg += "  WARNING: " + " ".join(res.warnings)
            QtWidgets.QMessageBox.warning(self, "Check the settings", "\n".join(res.warnings))
        self.status.showMessage(msg)
        self.playing = False
        self._set_play_icon()
        self.seek(0.0)

    def _fill_events(self, res: SimResult) -> None:
        rows = results_rows(res)
        self._ev_rows = rows
        t = self.ev_table
        t.setRowCount(len(rows))
        for i, r in enumerate(rows):
            vals = [f"{r['t']:.1f}", r["title"], f"{r['alt']:.1f}", f"{r['mass']:.1f}", f"{r['cg']:.2f}",
                    f"{r['cg_base']:.2f}", f"{r['jump']:+.2f}" if abs(r["jump"]) > 1e-3 else "",
                    f"{r['since_prev']:+.2f}", f"{r['since_liftoff']:+.2f}"]
            for c, v in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(v)
                if c != 1:
                    it.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
                if c == 1:
                    it.setForeground(QtGui.QColor(EVENT_COLORS.get(r["kind"], "#333")))
                    it.setToolTip(r["label"])
                if c == 6 and abs(r["jump"]) > 0.05:
                    f = it.font()
                    f.setBold(True)
                    it.setFont(f)
                t.setItem(i, c, it)

    def _show_event_label(self, row: int) -> None:
        if 0 <= row < len(getattr(self, "_ev_rows", [])):
            self.ev_label.setText(self._ev_rows[row]["label"])

    def _event_row_clicked(self, row: int, _col: int) -> None:
        self.seek(max(0.0, self._ev_rows[row]["t"] - 2.0))
        self.playing = True
        self._set_play_icon()

    def _custom(self) -> None:
        dlg = CustomBuilderDialog(self.db, self)
        if dlg.exec() != QtWidgets.QDialog.Accepted or dlg.spec is None:
            return
        self._custom_count += 1
        key = f"CUSTOM_{self._custom_count}"
        spec = dlg.spec
        spec.key = key
        self.db.vehicles[key] = spec
        self.vehicle_combo.addItem(f"Custom: {spec.name}", key)
        self.vehicle_combo.setCurrentIndex(self.vehicle_combo.count() - 1)
        self._fill_compare_combos()
        self.run_simulation()

    def _compare(self) -> None:
        keys = [self.cmp_a.currentData(), self.cmp_b.currentData()]
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            results = [run_vehicle(self.db.vehicles[k], self.db) for k in keys]
            self.cmp_chart.plot(results)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Comparison failed", str(exc))
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()

    # ------------------------------------------------------------------ #
    # Playback
    # ------------------------------------------------------------------ #
    def toggle_play(self) -> None:
        if self.res is None:
            return
        if not self.playing and self.t >= self.scene.t_max - 1e-6:
            self.t = 0.0
        self.playing = not self.playing
        self._last_tick = time.perf_counter()
        self._set_play_icon()

    def _set_play_icon(self) -> None:
        icon = QtWidgets.QStyle.SP_MediaPause if self.playing else QtWidgets.QStyle.SP_MediaPlay
        self.btn_play.setIcon(self.style().standardIcon(icon))

    def seek(self, t: float, from_slider: bool = False) -> None:
        if self.res is None:
            return
        self.t = max(0.0, min(t, self.scene.t_max))
        self._render_time(force_plot=True, from_slider=from_slider)

    def _jump_event(self, direction: int) -> None:
        if self.res is None:
            return
        times = sorted({round(e.t, 3) for e in self.res.events
                        if e.kind != "info" or e.key in ("max_q", "pitch_over")})
        lead = 2.0
        if direction > 0:
            nxt = [x for x in times if x - lead > self.t + 0.05]
            if nxt:
                self.seek(max(0.0, nxt[0] - lead))
        else:
            prv = [x for x in times if x - lead < self.t - 0.5]
            self.seek(max(0.0, prv[-1] - lead) if prv else 0.0)

    def _tick(self) -> None:
        now = time.perf_counter()
        dt = now - self._last_tick
        self._last_tick = now
        if not self.playing or self.res is None:
            return
        self.t += min(dt, 0.1) * float(self.speed.currentData())
        if self.t >= self.scene.t_max:
            self.t = self.scene.t_max
            self.playing = False
            self._set_play_icon()
        self._render_time()

    def _render_time(self, force_plot: bool = False, from_slider: bool = False) -> None:
        try:
            self.scene.update(self.t)
            self.view.render()
        except Exception:
            traceback.print_exc()
        if not from_slider:
            self.slider.blockSignals(True)
            self.slider.setValue(int(10000 * self.t / max(self.scene.t_max, 1e-9)))
            self.slider.blockSignals(False)
        self.time_lbl.setText(f"T+ {self.t:6.1f} / {self.res.duration:.0f} s")
        now = time.perf_counter()
        if force_plot or now - self._last_plot > 0.15:
            self._last_plot = now
            self.plots.set_time(min(self.t, self.res.duration))

    def _refresh_view(self) -> None:
        if self.res is not None:
            self.scene.update(self.t)
            self.view.render()

    def _camera(self, mode: str) -> None:
        self.scene.set_camera(mode)
        if mode == "free":
            self.status.showMessage("Free orbit: drag to rotate, scroll to zoom, shift-drag to pan.")
        else:
            self.status.clearMessage()
        self._refresh_view()

    def _quality_changed(self, *_):
        q = self.quality_combo.currentData()
        if q == self.quality:
            return
        self.quality = q
        old = self.view
        self.mid_lay.removeWidget(old)
        old.close()
        old.deleteLater()
        self._make_view()
        self.scene.set_xray(self.xray.isChecked())
        self.scene.show_tilt = self.tilt.isChecked()
        self.scene.show_ruler = self.ruler.isChecked()
        self.scene.show_plumes = self.plumes.isChecked()
        mode = next((m for m, b in self.cam_buttons.items() if b.isChecked()), "side")
        self.scene.camera_mode = "side" if mode == "free" else mode
        self.cam_buttons[self.scene.camera_mode].setChecked(True)
        if self.res is not None:
            self.scene.load(self.res)
            self.seek(self.t)

    # ------------------------------------------------------------------ #
    # Export
    # ------------------------------------------------------------------ #
    def _default_name(self, ext: str) -> str:
        key = self.res.model.spec.key.lower() if self.res else "rocket"
        return str(Path.home() / f"rocket_cg_{key}.{ext}")

    def _export_csv(self) -> None:
        if not self.res:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export CSV", self._default_name("csv"), "CSV (*.csv)")
        if path:
            export_csv(self.res, path)
            self.status.showMessage(f"Saved {path}")

    def _export_png(self) -> None:
        if not self.res:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save 3D view", self._default_name("png"), "PNG (*.png)")
        if path:
            self.view.screenshot(path)
            self.status.showMessage(f"Saved {path}")

    def _export_plots(self) -> None:
        if not self.res:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save plots", self._default_name("plots.png"),
                                                        "PNG (*.png)")
        if path:
            self.plots.fig.savefig(path, dpi=160)
            self.status.showMessage(f"Saved {path}")

    def _export_mp4(self) -> None:
        if not self.res:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save MP4 video", self._default_name("mp4"),
                                                        "MP4 video (*.mp4)")
        if not path:
            return
        speed = float(self.speed.currentData())
        self.playing = False
        self._set_play_icon()
        frames = int(self.scene.t_max / speed * 30) + 1
        prog = QtWidgets.QProgressDialog(f"Rendering {frames} frames at {speed:g}x...", "Cancel", 0, 1000, self)
        prog.setWindowModality(QtCore.Qt.WindowModal)
        prog.setMinimumDuration(0)

        def cb(frac: float) -> bool:
            prog.setValue(int(frac * 1000))
            QtWidgets.QApplication.processEvents()
            return not prog.wasCanceled()

        try:
            render_movie(self.scene, path, speed=speed, fps=30, progress=cb)
            self.status.showMessage(f"Saved {path}")
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Video export failed",
                                           f"{exc}\n\nIs imageio-ffmpeg installed? (pip install -r requirements.txt)")
        finally:
            prog.close()
            self.seek(self.t)

    def closeEvent(self, ev):  # noqa: N802 - Qt naming
        self.timer.stop()
        try:
            self.view.close()
        except Exception:
            pass
        super().closeEvent(ev)


