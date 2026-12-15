#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
port="${1:-8502}"

if [[ $# -gt 1 || ! "$port" =~ ^[0-9]+$ ]] || (( 10#$port < 1 || 10#$port > 65535 )); then
  printf 'Usage: %s [port 1-65535]\n' "$0" >&2
  exit 2
fi

if [[ -n "${SEMIF_SCENE_PYTHON:-}" ]]; then
  python_bin="$SEMIF_SCENE_PYTHON"
elif [[ -n "${VIRTUAL_ENV:-}" ]]; then
  python_bin="$VIRTUAL_ENV/bin/python"
elif [[ -x "$repo_root/.venv/bin/python" ]]; then
  python_bin="$repo_root/.venv/bin/python"
else
  python_bin=python3
fi

if ! "$python_bin" -c 'import streamlit' >/dev/null 2>&1; then
  printf 'Streamlit is unavailable in %s. Activate the app environment or set SEMIF_SCENE_PYTHON.\n' "$python_bin" >&2
  exit 1
fi

cd "$repo_root"
"$python_bin" - <<'PYTHON'
import sys
try:
    from src.scene_generation import config
except (OSError, ValueError) as exc:
    sys.exit(f"Scene generator configuration error: {exc}")
PYTHON
exec "$python_bin" -m streamlit run scene_generator/streamlit_app.py \
  --server.address 127.0.0.1 --server.port "$port"
