"""Load local scene generation inputs and class policy."""

import os
from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "scene_generator" / "config.yaml"


def _config_path() -> Path:
    selected = os.environ.get("SEMIF_SCENE_CONFIG")
    path = Path(selected).expanduser() if selected else DEFAULT_CONFIG
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path.resolve()


def _load() -> tuple[dict, Path]:
    path = _config_path()
    if not path.is_file():
        raise FileNotFoundError(
            f"Scene generator config not found: {path}. Copy "
            "scene_generator/config.example.yaml to scene_generator/config.yaml "
            "and set your data paths, or set SEMIF_SCENE_CONFIG."
        )
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Scene generator config must be a YAML mapping: {path}")
    return data, path


_CONFIG, CONFIG_PATH = _load()
_PATHS = _CONFIG.get("paths")
if not isinstance(_PATHS, dict):
    raise ValueError(f"Scene generator config needs a 'paths' mapping: {CONFIG_PATH}")


def _path(key: str, env_name: str) -> Path:
    value = os.environ.get(env_name) or _PATHS.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Set paths.{key} in {CONFIG_PATH} or {env_name}")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = CONFIG_PATH.parent / path
    return path.resolve()


def _string_set(key: str, default: list[str]) -> frozenset[str]:
    value = _CONFIG.get(key, default)
    if not isinstance(value, list) or any(not isinstance(item, str) or not item.strip() for item in value):
        raise ValueError(f"{key} must be a list of nonempty strings in {CONFIG_PATH}")
    return frozenset(item.strip().casefold() if key == "crop_names" else item.strip()
                     for item in value)


CUTOUT_DB = _path("cutout_db", "SEMIF_SCENE_CUTOUT_DB")
CUTOUT_ROOT = _path("cutout_root", "SEMIF_SCENE_CUTOUT_ROOT")
BACKGROUND_ROOT = _path("background_root", "SEMIF_SCENE_BACKGROUND_ROOT")
ADDITIONAL_BACKGROUND_SOURCE = _path("additional_background_source", "SEMIF_SCENE_ADDITIONAL_BACKGROUND_SOURCE")
ADDITIONAL_BACKGROUND_ROOT = BACKGROUND_ROOT / "additional"
OUTPUT_ROOT = _path("output_root", "SEMIF_SCENE_OUTPUT_ROOT")


def background_paths(root: Path = BACKGROUND_ROOT) -> tuple[Path, ...]:
    """Find selected PNGs and prepared additional JPEG backgrounds."""
    selected = (path for pattern in ("*", "batch_*/*")
                for path in root.glob(pattern)
                if path.is_file() and path.suffix.lower() == ".png")
    additional = (path for path in (root / "additional").glob("*.jpg") if path.is_file())
    return tuple(sorted(selected)) + tuple(sorted(additional))


BACKGROUNDS = tuple(path.name for path in background_paths())

# These IDs are part of the saved recipe and mask format.
CLASS_IDS = {"background": 0, "crop": 1, "weed": 2}
CROP_NAMES = _string_set("crop_names", ["soybean"])
EXCLUDED_CUTOUT_IDS = _string_set("excluded_cutout_ids", [])

AREA_BINS = (
    ("0-1", 0, 1), ("1-10", 1, 10), ("10-100", 10, 100),
    ("100-500", 100, 500), ("500-1000", 500, 1000),
    ("1000-5000", 1000, 5000), ("5000-10000", 5000, 10000),
    ("10000+", 10000, None),
)

DEFAULT_BACKGROUND_FOV_CM2 = _CONFIG.get("default_background_fov_cm2", 7500)
if (type(DEFAULT_BACKGROUND_FOV_CM2) not in (int, float)
        or DEFAULT_BACKGROUND_FOV_CM2 <= 0):
    raise ValueError(f"default_background_fov_cm2 must be a positive number in {CONFIG_PATH}")
