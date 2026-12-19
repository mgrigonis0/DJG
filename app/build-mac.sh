#!/bin/bash
# Builds SHP-Harmo.app and the .dmg on this Mac (what the GitHub workflow does).
# Needs: Python 3.13, Node 22+, Rust. With Homebrew it installs the missing ones:
#   brew install python@3.13 node rustup && rustup-init -y
# Run from anywhere:  bash app/build-mac.sh      (first run ~15-20 min, later runs faster)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${DJG_PYTHON:-$(command -v python3.13 || command -v python3)}
command -v cargo >/dev/null || { [ -f "$HOME/.cargo/env" ] && . "$HOME/.cargo/env"; }
for tool in "$PY" node npm cargo; do command -v "$tool" >/dev/null || { echo "Missing: $tool (see the top of this script)"; exit 1; }; done
"$PY" -c 'import sys; assert sys.version_info[:2] >= (3, 12), sys.version' || { echo "Python 3.12 or newer is needed"; exit 1; }

echo "== Python environment (build/venv)"
[ -d build/venv ] || "$PY" -m venv build/venv
build/venv/bin/pip install -q --upgrade pip
build/venv/bin/pip install -q -r requirements.txt pyinstaller tinytag

echo "== Bundling the background process"
build/venv/bin/pyinstaller --noconfirm --log-level WARN --distpath app/backend/dist --workpath build/pyi app/backend/djg-backend.spec

echo "== Building the app"
cd app
npm ci --silent
npx tauri build --bundles app,dmg
echo
echo "Done:"
ls -1 src-tauri/target/release/bundle/dmg/*.dmg
open src-tauri/target/release/bundle/dmg/
