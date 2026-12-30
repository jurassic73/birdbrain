#!/usr/bin/env bash
# Install SpeciesNet for the night names (birdbrain/night_names.py) in a folder of its own: Python packages and model
# files, about 2.5 GB. Run it on the machine that runs the watcher: scripts/get_speciesnet.sh [folder]
# Then set SPECIESNET_HOME to that folder in .env.
set -euo pipefail

DIR="${1:-/opt/birdbrain-speciesnet}"
VERSION="5.0.7"
[ -d "$DIR" ] || mkdir -p "$DIR" 2>/dev/null || { sudo mkdir -p "$DIR" && sudo chown "$(id -un):$(id -gn)" "$DIR"; }
cd "$DIR"
mkdir -p tmp cache
export TMPDIR="$DIR/tmp" PIP_CACHE_DIR="$DIR/tmp/pip" KAGGLEHUB_CACHE="$DIR/cache" MPLCONFIGDIR="$DIR/cache"  # /tmp may be memory
[ -x venv/bin/python ] || python3 -m venv venv
# The CPU build of torch first: the default one can bring gigabytes of graphics card libraries along.
nice -n 19 venv/bin/pip install --quiet torch torchvision --index-url https://download.pytorch.org/whl/cpu
nice -n 19 venv/bin/pip install --quiet "speciesnet==$VERSION"
echo "Fetching the model files..."
nice -n 19 venv/bin/python -I -c 'from speciesnet import DEFAULT_MODEL, SpeciesNet; SpeciesNet(DEFAULT_MODEL)'
rm -rf tmp
echo "Ready. Set SPECIESNET_HOME=$DIR in .env."
