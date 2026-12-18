#!/usr/bin/env python3
"""Start the workbench with the project-local macOS runtime."""
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parent
PYTHON = ROOT / "runtime/python/bin/python3.12"
SOURCE = ROOT / "GeoVIRA_Web"

if __name__ == "__main__":
    if not PYTHON.is_file():
        raise SystemExit("GeoVIRA runtime unavailable. Keep the full project downloaded on this Mac.")
    if Path(sys.executable).resolve() != PYTHON.resolve() or not sys.flags.isolated:
        os.execv(PYTHON, [str(PYTHON), "-I", "-B", str(ROOT / "app.py"), *sys.argv[1:]])
    sys.path.insert(0, str(SOURCE))
    runpy.run_path(str(SOURCE / "app.py"), run_name="__main__")
