#!/usr/bin/env sh
# Собрать один бинарник sidecar для Electron/Tauri.
set -eu
cd "$(dirname "$0")/.."
rm -rf build dist
uv run --extra build pyinstaller \
    --noconfirm --clean --onefile \
    --name hellen-runtime \
    --paths . \
    --paths ../hellen-ui \
    --paths ../hellen-harness \
    --paths ../hellen-agora \
    --paths ../hellen-storage \
    --paths ../hellen-axis \
    --paths ../hellen-alphabet \
    --paths ../hellen-notes \
    --paths ../hellen-media \
    --collect-all hellen_ui \
    --collect-submodules hellen_runtime \
    --collect-all hellen_harness \
    --collect-all hellen_agora \
    --collect-all hellen_storage \
    --collect-all hellen_axis \
    --collect-all hellen_alphabet \
    --collect-all hellen_notes \
    --copy-metadata hellen-notes \
    --collect-all hellen_media \
    --copy-metadata hellen-media \
    --collect-all packaging \
    --hidden-import hellen_harness.psi.bootstrap \
    --hidden-import hellen_agora.psi.bootstrap \
    scripts/entrypoint.py
printf 'built %s\n' "$PWD/dist/hellen-runtime"
