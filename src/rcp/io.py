"""Log files, downloads in notebooks, data acquisition and run metadata."""

from __future__ import annotations

import logging
import os
import platform
import sys
from collections.abc import Iterable
from typing import TextIO

import numpy as np
import scipy

from rcp.data.bat import fetch_data

LOGGER = logging.getLogger(__name__)


class Tee:
    """Duplicate ``stdout`` into a log file."""

    def __init__(self, path: str) -> None:
        self.stream: TextIO = sys.stdout
        self.file: TextIO = open(path, "w")  # noqa: SIM115

    def write(self, text: str) -> int:
        self.stream.write(text)
        return self.file.write(text)

    def flush(self) -> None:
        self.stream.flush()
        self.file.flush()

    def progress(self, msg: str) -> None:
        """Print to the console only, keeping the log file free of progress lines."""
        self.stream.write(msg + "\n")
        self.stream.flush()

    def close(self) -> None:
        self.file.close()

    def __getattr__(self, name: str):
        return getattr(self.stream, name)


def download(paths: Iterable[str]) -> None:
    """Trigger browser downloads in Google Colab; do nothing elsewhere."""
    try:
        from google.colab import files
    except ImportError:
        return
    for p in paths:
        files.download(p)


def acquire_bat_recording(path: str = "bat_echo.mat") -> str:
    """Download the bat recording, falling back to an upload dialog in Colab."""
    try:
        return fetch_data(path=path)
    except Exception as exc:
        print(f"download failed ({exc}); upload the file instead")
        from google.colab import files

        uploaded = files.upload()
        return next(iter(uploaded))


def run_metadata() -> dict[str, object]:
    """Platform and library versions recorded next to every result file."""
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
    }


class _PrintHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        print(self.format(record))


def configure_logging() -> None:
    """Route library log messages through ``print`` so that :class:`Tee` captures them."""
    handler = _PrintHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    root = logging.getLogger("rcp")
    root.handlers[:] = [handler]
    root.setLevel(logging.INFO)
    root.propagate = False
