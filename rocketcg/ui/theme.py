"""One fixed light theme, so the app looks the same on every laptop.

Without this, Windows/macOS dark mode leaks into some widgets but not others
(the plots are always white), which makes text unreadable in places.
"""
from __future__ import annotations

from qtpy import QtCore, QtGui, QtWidgets


def apply_light_theme(app: QtWidgets.QApplication) -> None:
    """Use Qt's Fusion style with a fixed light palette."""
    try:  # Qt >= 6.8: tell Qt to ignore the OS dark-mode setting
        app.styleHints().setColorScheme(QtCore.Qt.ColorScheme.Light)
    except Exception:
        pass
    app.setStyle("Fusion")
    pal = app.style().standardPalette()
    c = QtGui.QColor
    P = QtGui.QPalette
    for role, col in ((P.Window, "#f4f6f9"), (P.WindowText, "#1b2430"), (P.Base, "#ffffff"),
                      (P.AlternateBase, "#eef2f7"), (P.Text, "#1b2430"), (P.Button, "#e9edf2"),
                      (P.ButtonText, "#1b2430"), (P.ToolTipBase, "#fffbe6"), (P.ToolTipText, "#1b2430"),
                      (P.Highlight, "#1f6fd1"), (P.HighlightedText, "#ffffff"), (P.PlaceholderText, "#8a94a3")):
        pal.setColor(role, c(col))
    for role in (P.WindowText, P.Text, P.ButtonText):
        pal.setColor(P.Disabled, role, c("#9aa3ae"))
    app.setPalette(pal)
