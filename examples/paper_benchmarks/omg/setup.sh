#!/bin/sh
# Fetch the OpenModelica Microgrid Gym reference and create the two pinned environments.
set -e
cd "$(dirname "$0")"
REF=vendor/openmodelica-microgrid-gym
if [ ! -d "$REF" ]; then
  git clone https://github.com/upb-lea/openmodelica-microgrid-gym.git "$REF"
fi
git -C "$REF" checkout --quiet a81e522594c4048aa63ae0cfdc2ea4682ca98307
uv venv --allow-existing --python 3.8.20 .venv-omg
uv pip install --python .venv-omg/bin/python -r requirements-omg.txt
uv venv --allow-existing --python 3.13.2 .venv-regelum
uv pip install --python .venv-regelum/bin/python -r requirements-regelum.txt
