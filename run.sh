#!/bin/sh
# Launcher for the Crystal Image Viewer (Linux / macOS).
# Creates and reuses a virtual environment INSIDE this folder, so all
# libraries and dependencies are contained within crystal-viewer/.
cd "$(dirname "$0")"

VENV=".venv"
PY="$VENV/bin/python"

if [ ! -x "$PY" ]; then
    echo "[crystal-viewer] creating virtual environment in $VENV ..."
    command -v python3 >/dev/null 2>&1 || { echo "python3 not found"; exit 1; }
    python3 -m venv "$VENV" || { echo "venv creation failed (on Debian/Ubuntu: sudo apt install python3-venv python3-pip)"; exit 1; }
    "$PY" -m pip install --upgrade pip >/dev/null
    "$PY" -m pip install -r requirements.txt || { echo "dependency install failed (network needed on first run)"; exit 1; }
fi

if [ "$1" = "--selftest" ]; then
    shift
    exec "$PY" selftest.py "$@"
fi
if [ "$1" = "--info" ]; then
    shift
    exec "$PY" -m app --info "$@"
fi
if [ "$1" = "--demo" ]; then
    shift
    exec "$PY" -m app --demo "${1:-demo_data}"
fi

if ! "$PY" -c "import tkinter" >/dev/null 2>&1; then
    echo "ERROR: tkinter is missing."
    echo "On Debian/Ubuntu run:  sudo apt install python3-tk"
    echo "On Fedora/RHEL run:    sudo dnf install python3-tkinter"
    exit 1
fi
exec "$PY" -m app "$@"
