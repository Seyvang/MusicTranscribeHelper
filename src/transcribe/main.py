"""Application entry point for SongTranscribe."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from transcribe.ui.main_window import MainWindow


def _ensure_std_streams() -> None:
    """Guard against sys.stdout/sys.stderr being None when launched via pythonw.exe."""
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """Launch the SongTranscribe Qt desktop application."""
    _ensure_std_streams()
    args = sys.argv if argv is None else argv
    app = QApplication(args)
    app.setApplicationName("SongTranscribe")

    window = MainWindow()
    window.show()

    if len(args) > 1:
        candidate = Path(args[1])
        if candidate.exists():
            window.open_file(candidate)

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
