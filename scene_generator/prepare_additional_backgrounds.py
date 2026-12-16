"""Make square background copies while leaving the AgIR source images untouched."""

from __future__ import annotations

import os
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image, ImageOps

from src.scene_generation import config

SIZE = 2048
EXTENSIONS = {".jpg", ".jpeg", ".png"}


def prepare(source: Path, output_root: Path = config.ADDITIONAL_BACKGROUND_ROOT) -> Path:
    """Center-crop one source to 2048 square without resampling its pixels."""
    target = output_root / f"{source.stem}.jpg"
    if target.is_file() and target.stat().st_mtime_ns >= source.stat().st_mtime_ns:
        with Image.open(target) as existing:
            if existing.size == (SIZE, SIZE):
                return target
    with Image.open(source) as original:
        image = ImageOps.exif_transpose(original)
        width, height = image.size
        if width < SIZE or height < SIZE:
            raise ValueError(f"Cannot crop {source.name}: image is {width}x{height}")
        left = (width - SIZE) // 2
        top = (height - SIZE) // 2
        square = image.crop((left, top, left + SIZE, top + SIZE)).convert("RGB")
    output_root.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output_root, prefix=".additional-background-",
                                     suffix=".jpg", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        square.save(temporary, format="JPEG", quality=90)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def main() -> None:
    sources = sorted(path for path in config.ADDITIONAL_BACKGROUND_SOURCE.iterdir()
                     if path.is_file() and path.suffix.lower() in EXTENSIONS)
    names = [f"{path.stem}.jpg".casefold() for path in sources]
    if len(names) != len(set(names)):
        raise ValueError("Source backgrounds have duplicate stems")
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(prepare, source): source for source in sources}
        for done, future in enumerate(as_completed(futures), 1):
            future.result()
            if done % 50 == 0 or done == len(sources):
                print(f"Prepared {done}/{len(sources)} additional backgrounds", flush=True)


if __name__ == "__main__":
    main()
