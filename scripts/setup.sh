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
PYTHON

if [[ -n "${SEMIF_SCENE_CONFIG:-}" || -f "$repo_root/scene_generator/config.yaml" ]]; then
  "$repo_root/.venv/bin/python" -c 'import src.scene_generation.engine; import scene_generator.streamlit_app'
fi

printf 'Setup complete. Copy scene_generator/config.example.yaml to scene_generator/config.yaml and set your data paths before running ./scene_generator/run.sh.\n'
printf 'Run ./.venv/bin/python main.py for the pipeline.\n'
