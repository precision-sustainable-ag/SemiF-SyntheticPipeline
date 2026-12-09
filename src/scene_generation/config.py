"""Scene generation inputs and class policy."""

import os
from pathlib import Path


def _path(name: str, default: str) -> Path:
    return Path(os.environ.get(name) or default).expanduser()


CUTOUT_DB = _path("SEMIF_SCENE_CUTOUT_DB", "/mnt/thunder_storage/dash_agir/semifield-database/AgIR_DB_v2_0_202609.db")
CUTOUT_ROOT = _path("SEMIF_SCENE_CUTOUT_ROOT", "/mnt/thunder_storage/dash_agir")
BACKGROUND_ROOT = _path("SEMIF_SCENE_BACKGROUND_ROOT", "/mnt/thunder_storage/ajajoo3/tmp/selected-backgrounds")
ADDITIONAL_BACKGROUND_SOURCE = _path("SEMIF_SCENE_ADDITIONAL_BACKGROUND_SOURCE", "/mnt/thunder_storage/dash_agir/backgrounds")
ADDITIONAL_BACKGROUND_ROOT = BACKGROUND_ROOT / "additional"
OUTPUT_ROOT = _path("SEMIF_SCENE_OUTPUT_ROOT", "/mnt/thunder_storage/ajajoo3/tmp/semif-scene-poc")


def background_paths(root: Path = BACKGROUND_ROOT) -> tuple[Path, ...]:
    """Find selected PNGs and prepared additional JPEG backgrounds."""
    selected = (path for pattern in ("*", "batch_*/*")
                for path in root.glob(pattern)
                if path.is_file() and path.suffix.lower() == ".png")
    additional = (path for path in (root / "additional").glob("*.jpg") if path.is_file())
    return tuple(sorted(selected)) + tuple(sorted(additional))


BACKGROUNDS = tuple(path.name for path in background_paths())

CLASS_IDS = {"background": 0, "crop": 1, "weed": 2}
CROP_NAMES = frozenset({"soybean"})
EXCLUDED_CUTOUT_IDS = frozenset({
    "NC_2023-07-11/NC_1689084039_1",
})

AREA_BINS = (
    ("0-1", 0, 1), ("1-10", 1, 10), ("10-100", 10, 100),
    ("100-500", 100, 500), ("500-1000", 500, 1000),
    ("1000-5000", 1000, 5000), ("5000-10000", 5000, 10000),
    ("10000+", 10000, None),
)
DEFAULT_BACKGROUND_FOV_CM2 = 7500
