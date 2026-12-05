#!/bin/sh
# Run Python with the side-built module (scripts/build_py.sh): scripts/py.sh tests/anim_quality.py args...
cd "$(dirname "$0")/.."
PYTHONPATH="build/pymod;python" exec .venv/Scripts/python.exe -u "$@"
