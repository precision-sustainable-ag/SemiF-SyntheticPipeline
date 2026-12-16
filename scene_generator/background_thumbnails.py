"""Small, replaceable previews for the selected backgrounds."""

from __future__ import annotations

import base64
import os
import tempfile
from pathlib import Path

from PIL import Image, ImageOps

from src.scene_generation import config


THUMBNAIL_ROOT = config.BACKGROUND_ROOT / "thumbnails"
THUMBNAIL_SIZE = (240, 240)


def thumbnail_path(source: Path, root: Path = THUMBNAIL_ROOT) -> Path:
    return root / f"{source.name}.jpg"


def ensure_thumbnail(source: Path, root: Path = THUMBNAIL_ROOT) -> Path:
    """Create a thumbnail when absent or older than its source image."""
    source = Path(source)
    target = thumbnail_path(source, root)
    if target.is_file() and target.stat().st_mtime_ns >= source.stat().st_mtime_ns:
        return target
    root.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
        image.thumbnail(THUMBNAIL_SIZE, Image.Resampling.LANCZOS)
        with tempfile.NamedTemporaryFile(dir=root, prefix=".background-thumb-",
                                         suffix=".jpg", delete=False) as stream:
            temporary = Path(stream.name)
        try:
            image.save(temporary, format="JPEG", quality=82, optimize=True)
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
    return target


def thumbnail_data(catalog, ids: object, root: Path = THUMBNAIL_ROOT) -> dict:
    """Return one gallery page, restricted to known background IDs."""
    if (not isinstance(ids, list) or not 1 <= len(ids) <= 24
            or any(not isinstance(name, str) for name in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("Select 1 to 24 distinct backgrounds")
    items = []
    for name in ids:
        source = catalog.backgrounds.get(name)
        if source is None:
            raise ValueError(f"Unknown background: {name}")
        data = ensure_thumbnail(source, root).read_bytes()
        items.append({"id": name, "data_url": "data:image/jpeg;base64," +
                      base64.b64encode(data).decode("ascii")})
    return {"thumbnails": items}


def main() -> None:
    made = 0
    paths = config.background_paths()
    for source in paths:
        target = thumbnail_path(source)
        current = target.is_file() and target.stat().st_mtime_ns >= source.stat().st_mtime_ns
        ensure_thumbnail(source)
        made += not current
    print(f"Background thumbnails: {len(paths)} available, {made} created or refreshed in {THUMBNAIL_ROOT}")


if __name__ == "__main__":
    main()
