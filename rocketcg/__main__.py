"""Entry point:  python -m rocketcg  [--quality high|medium|basic] [--safe] [--vehicle LVM3] [--check]"""
from __future__ import annotations

import argparse
import os
import sys
import traceback

os.environ.setdefault("QT_API", "pyside6")


def _check(vehicle: str | None) -> int:
    """Run the simulations without a window and print the sanity checks."""
    from .data import load_database
    from .physics.setup import run_vehicle
    from .sanity import sanity_report

    db = load_database()
    keys = [vehicle] if vehicle else list(db.vehicles)
    ok = True
    for k in keys:
        res = run_vehicle(db.vehicles[k], db)
        print(sanity_report(res))
        print()
        ok &= res.status == "ok"
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rocketcg", description="Rocket centre-of-gravity ascent simulator")
    ap.add_argument("--quality", choices=["high", "medium", "basic"], default="high",
                    help="3D render quality (use 'basic' on old or integrated graphics)")
    ap.add_argument("--safe", action="store_true", help="same as --quality basic")
    ap.add_argument("--vehicle", default=None, help="vehicle key to open with (SLS_B1, LVM3, F9_B5, SATURN_V)")
    ap.add_argument("--check", action="store_true", help="run all vehicles without the GUI and print sanity checks")
    args = ap.parse_args(argv)

    if args.check:
        return _check(args.vehicle)

    from qtpy import QtWidgets

    from .data import load_database
    from .ui.main_window import MainWindow
    from .ui.theme import apply_light_theme

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    app.setApplicationName("Rocket CG Simulator")
    apply_light_theme(app)

    def excepthook(et, ev, tb):
        msg = "".join(traceback.format_exception(et, ev, tb))
        print(msg, file=sys.stderr)
        try:
            QtWidgets.QMessageBox.critical(None, "Unexpected error", msg[-3000:])
        except Exception:
            pass

    sys.excepthook = excepthook
    db = load_database()
    quality = "basic" if args.safe else args.quality
    win = MainWindow(db, quality=quality, start_vehicle=args.vehicle or "LVM3")
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
