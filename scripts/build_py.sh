#!/bin/sh
# Build the tailor_rs Python module into build/pymod (does not touch the .venv copy the running server has loaded).
# Use it with: PYTHONPATH="build/pymod;python" .venv/Scripts/python.exe ...
set -e
cd "$(dirname "$0")/.."
cargo build --release -p tailor-py --features extension-module 2>&1 | grep -E "^(error|warning: unused)|-->|Finished" | head -40
mkdir -p build/pymod/tailor_rs
cp target/release/tailor_rs.dll build/pymod/tailor_rs/tailor_rs.pyd
cp .venv/Lib/site-packages/tailor_rs/__init__.py build/pymod/tailor_rs/__init__.py
echo built build/pymod/tailor_rs
