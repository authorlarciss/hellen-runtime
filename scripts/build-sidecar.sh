#!/usr/bin/env sh
# Собрать один бинарник sidecar для Electron/Tauri.
set -eu
cd "$(dirname "$0")/.."
rm -rf build dist
uv run --extra build pyinstaller \
    --noconfirm --clean --onefile \
    --name hellen-runtime \
    --paths . \
    --collect-all hellen_ui \
    --collect-submodules hellen_runtime \
    --collect-all hellen_harness \
    --collect-all hellen_agora \
    --hidden-import hellen_bridge.psi.bootstrap \
    --hidden-import hellen_harness.psi.bootstrap \
    --hidden-import hellen_agora.psi.bootstrap \
    scripts/entrypoint.py
printf 'built %s\n' "$PWD/dist/hellen-runtime"
