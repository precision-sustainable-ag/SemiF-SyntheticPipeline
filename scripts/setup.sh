#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

if ! command -v uv >/dev/null 2>&1; then
  printf 'uv is required. Install it from https://docs.astral.sh/uv/getting-started/installation/ and rerun this script.\n' >&2
  exit 1
fi

cd "$repo_root"
UV_PROJECT_ENVIRONMENT="$repo_root/.venv" uv sync --locked --python 3.12

"$repo_root/.venv/bin/python" - <<'PYTHON'
import albumentations
import cv2
import hydra
import matplotlib
import numpy
import pandas
import PIL
import pymongo
import reportlab
import seaborn
import streamlit
import yaml

import main
import src.scene_generation.engine
import scene_generator.streamlit_app
PYTHON

printf 'Setup complete. Run ./scene_generator/run.sh for the scene generator or ./.venv/bin/python main.py for the pipeline.\n'
