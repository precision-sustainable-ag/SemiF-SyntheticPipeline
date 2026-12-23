"""Versioned, read-only Parquet catalog for cross-batch cutout selection."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import tempfile
import threading
from collections import Counter
from pathlib import Path

from . import config
from .catalog import Cutout, area_bin

CATALOG_ROOT = config.OUTPUT_ROOT / "catalog"
FIELDS = ("id", "batch", "source_image_id", "species", "label", "source_class_id",
          "validated", "area_cm2", "image_path", "mask_path", "metadata_path",
          "image_sha256", "mask_sha256", "metadata_sha256",
          "image_size", "image_mtime_ns", "mask_size", "mask_mtime_ns",
          "metadata_size", "metadata_mtime_ns")


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _asset_path(raw: str | None, root: Path) -> Path | None:
    if not raw:
        return None
    relative = Path(raw.lstrip("/"))
    if relative.parts[:1] != ("semifield-cutouts",) or ".." in relative.parts:
        return None
    return root / relative


def prepare_catalog(*, db_path: Path = config.CUTOUT_DB,
                    asset_root: Path = config.CUTOUT_ROOT,
                    output_root: Path = CATALOG_ROOT, full: bool = False) -> dict:
    """Publish an immutable catalog version after checking each source asset.

    This is intentionally an explicit, potentially long preparation operation.
    The source database and source assets are never written.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image
    from .engine import _masked_bounds

    output_root.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    rows: list[dict] = []
    old_rows: dict[str, dict] = {}
    if not full and (output_root / "current.json").is_file():
        pointer = json.loads((output_root / "current.json").read_text(encoding="utf-8"))
        prior = output_root / pointer["file"]
        if prior.is_file():
            old_rows = {row["id"]: row for row in pq.read_table(prior).to_pylist()}
    skipped: Counter = Counter()
    seen: set[str] = set()
    query = ("SELECT batch_id, image_id, cutout_id, category_common_name, category_class_id, "
             "cutout_path, cutout_mask_path, cutout_json_path FROM semif "
             "WHERE cutout_exists=1 AND extends_border=0 AND batch_id IS NOT NULL "
             "AND category_common_name IS NOT NULL AND trim(category_common_name) != ''")
    try:
        for source in connection.execute(query):
            try:
                batch, stem = source["batch_id"], source["cutout_id"]
                if not batch or not stem or not source["image_id"]:
                    raise ValueError("missing ID or source image")
                cutout_id = f"{batch}/{stem}"
                if cutout_id in seen or cutout_id in config.EXCLUDED_CUTOUT_IDS:
                    skipped["duplicate_or_excluded"] += 1
                    continue
                seen.add(cutout_id)
                name = source["category_common_name"].strip().casefold()
                class_id = int(source["category_class_id"])
                if not 1 <= class_id <= 255:
                    raise ValueError("invalid class")
                image = _asset_path(source["cutout_path"], asset_root)
                mask = _asset_path(source["cutout_mask_path"], asset_root)
                metadata = _asset_path(source["cutout_json_path"], asset_root)
                if any(path is None or not path.is_file() for path in (image, mask, metadata)):
                    raise ValueError("missing assets")
                signatures = {}
                for kind, path in (("image", image), ("mask", mask), ("metadata", metadata)):
                    stat = path.stat()
                    signatures[f"{kind}_size"] = stat.st_size
                    signatures[f"{kind}_mtime_ns"] = stat.st_mtime_ns
                relative = {"image_path": str(image.relative_to(asset_root)),
                            "mask_path": str(mask.relative_to(asset_root)),
                            "metadata_path": str(metadata.relative_to(asset_root))}
                old = old_rows.get(cutout_id)
                if (old is not None and old.get("species") == name
                        and old.get("source_class_id") == class_id
                        and old.get("source_image_id") == source["image_id"]
                        and all(old.get(key) == value for key, value in
                                {**signatures, **relative}.items())):
                    rows.append(old)
                    skipped["reused_unchanged"] += 1
                    continue
                data = json.loads(metadata.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("invalid metadata")
                props = data.get("cutout_props", {})
                area = props.get("bbox_area_cm2") if isinstance(props, dict) else None
                if (not isinstance(area, (int, float)) or isinstance(area, bool)
                        or not math.isfinite(area) or area_bin(float(area)) is None):
                    raise ValueError("invalid area")
                category = data.get("category", {})
                if not isinstance(category, dict):
                    raise ValueError("invalid category")
                if (str(category.get("common_name", "")).strip().casefold() != name
                        or int(category.get("class_id", -1)) != class_id):
                    raise ValueError("metadata mismatch")
                if props.get("extends_border") is not False:
                    raise ValueError("border or missing border flag")
                with Image.open(image) as source_image, Image.open(mask) as source_mask:
                    if source_image.size != source_mask.size:
                        raise ValueError("image and mask dimensions disagree")
                    if source_mask.getbbox() is None:
                        raise ValueError("empty mask")
                _masked_bounds(mask, class_id)
                hashes = {"image_sha256": _hash(image), "mask_sha256": _hash(mask),
                          "metadata_sha256": _hash(metadata)}
                for kind, path in (("image", image), ("mask", mask), ("metadata", metadata)):
                    stat = path.stat()
                    if (stat.st_size != signatures[f"{kind}_size"]
                            or stat.st_mtime_ns != signatures[f"{kind}_mtime_ns"]):
                        raise ValueError("source changed during preparation")
                rows.append({"id": cutout_id, "batch": batch,
                             "source_image_id": source["image_id"], "species": name,
                             "label": 1 if name in config.CROP_NAMES else 2,
                             "source_class_id": class_id, "validated": data.get("validated") is True,
                             "area_cm2": float(area), **relative, **signatures, **hashes})
            except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
                skipped["invalid_or_missing"] += 1
    finally:
        connection.close()
    if not rows:
        raise ValueError("No eligible cutouts found; previous catalog remains active")
    rows.sort(key=lambda item: item["id"])
    digest = hashlib.sha256()
    for row in rows:
        digest.update(json.dumps(row, sort_keys=True, separators=(",", ":")).encode())
        digest.update(b"\n")
    version = digest.hexdigest()
    target = output_root / f"catalog-{version}.parquet"
    if not target.exists():
        with tempfile.NamedTemporaryFile(dir=output_root, prefix=".catalog-", suffix=".parquet",
                                         delete=False) as stream:
            temporary = Path(stream.name)
        try:
            pq.write_table(pa.Table.from_pylist(rows), temporary, compression="zstd")
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
    pointer = {"schema_version": 1, "version": version, "file": target.name,
               "records": len(rows), "skipped": dict(skipped)}
    with tempfile.NamedTemporaryFile("w", dir=output_root, prefix=".current-",
                                     encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(pointer, stream, indent=2)
        stream.write("\n")
    try:
        os.replace(temporary, output_root / "current.json")
    finally:
        temporary.unlink(missing_ok=True)
    return pointer


class PreparedCatalog:
    """In-memory metadata view of one immutable catalog version."""

    def __init__(self, asset_root: Path = config.CUTOUT_ROOT,
                 output_root: Path = CATALOG_ROOT, version: str | None = None):
        import pyarrow.parquet as pq

        if version is None:
            pointer = json.loads((output_root / "current.json").read_text(encoding="utf-8"))
            if pointer.get("schema_version") != 1 or not isinstance(pointer.get("version"), str):
                raise ValueError("Unsupported prepared catalog")
            version = pointer["version"]
        if len(version) != 64 or any(char not in "0123456789abcdef" for char in version):
            raise ValueError("Invalid prepared catalog version")
        self.version = version
        self.asset_root = asset_root
        self.rows = pq.read_table(output_root / f"catalog-{self.version}.parquet").to_pylist()
        self.by_id = {row["id"]: row for row in self.rows}
        self._ordered = {
            "area_asc": sorted(self.rows, key=lambda row: (row["area_cm2"], row["id"])),
            "area_desc": sorted(self.rows, key=lambda row: (-row["area_cm2"], row["id"])),
            "species": sorted(self.rows, key=lambda row: (row["species"], row["area_cm2"], row["id"])),
        }
        self._pool_cache: dict[tuple, tuple[str, ...]] = {}
        self._lock = threading.RLock()

    def cutout(self, cutout_id: str) -> Cutout | None:
        row = self.by_id.get(cutout_id)
        if row is None:
            return None
        return Cutout(id=row["id"], batch=row["batch"], species=row["species"],
                      label=row["label"], image=self.asset_root / row["image_path"],
                      mask=self.asset_root / row["mask_path"],
                      source_class_id=row["source_class_id"], validated=row["validated"],
                      area_cm2=row["area_cm2"], metadata=self.asset_root / row["metadata_path"],
                      source_image_id=row["source_image_id"])

    def pool(self, rule: dict) -> tuple[str, ...]:
        selector = rule["selector"]
        key = (rule["class"], tuple(selector["species"]),
               tuple(selector["bbox_area_cm2"]), selector["validated_only"],
               rule.get("pinned_cutout_id"))
        with self._lock:
            if key not in self._pool_cache:
                low, high = selector["bbox_area_cm2"]
                species = set(selector["species"])
                pin = rule.get("pinned_cutout_id")
                self._pool_cache[key] = tuple(row["id"] for row in self.rows
                    if row["label"] == config.CLASS_IDS[rule["class"]]
                    and (not species or row["species"] in species)
                    and low <= row["area_cm2"] < high
                    and (not selector["validated_only"] or row["validated"])
                    and (pin is None or row["id"] == pin))
                if len(self._pool_cache) > 32:
                    self._pool_cache.pop(next(iter(self._pool_cache)))
            return self._pool_cache[key]

    def search(self, *, label: int | None = None, species: str = "",
               low: float = 0, high: float = 1e9, validated_only: bool = False,
               query: str = "", sort: str = "area_asc", page: int = 0,
               area_bins: frozenset[str] | None = None,
               page_size: int = 18) -> dict:
        if sort not in ("area_asc", "area_desc", "species") or not 0 <= page < 100000:
            raise ValueError("Invalid gallery sort or page")
        selected = []
        total = 0
        start = page * page_size
        for row in self._ordered[sort]:
            if ((label is None or row["label"] == label)
                    and (not species or row["species"] == species)
                    and low <= row["area_cm2"] < high
                    and (area_bins is None or area_bin(row["area_cm2"]) in area_bins)
                    and (not validated_only or row["validated"])
                    and (not query or query in row["species"] or query in row["id"].casefold())):
                if start <= total < start + page_size:
                    selected.append({key: row[key] for key in
                                     ("id", "batch", "species", "label", "area_cm2", "validated")})
                total += 1
        return {"cutouts": selected, "total": total, "page": page,
                "page_size": page_size, "catalog_version": self.version}

    def species(self, label: int | None = None) -> list[str]:
        return sorted({row["species"] for row in self.rows
                       if label is None or row["label"] == label})


def gallery_thumbnails(catalog, ids: object, output_root: Path = CATALOG_ROOT) -> dict:
    """Return small cached transparent thumbnails for one gallery page."""
    import base64
    import io
    from PIL import Image
    from .services import cutout_preview_png

    if (not isinstance(ids, list) or not 1 <= len(ids) <= 24
            or any(not isinstance(item, str) for item in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("Select 1 to 24 distinct cutouts")
    prepared = catalog.prepared
    if prepared is None:
        raise ValueError("Prepared catalog is unavailable")
    directory = output_root / "thumbnails" / prepared.version
    directory.mkdir(parents=True, exist_ok=True)
    result = []
    for cutout_id in ids:
        if cutout_id not in prepared.by_id:
            raise ValueError("Unknown gallery cutout")
        target = directory / (hashlib.sha256(cutout_id.encode()).hexdigest() + ".png")
        if not target.is_file():
            cutout = prepared.cutout(cutout_id)
            with Image.open(io.BytesIO(cutout_preview_png(cutout))) as source:
                source.thumbnail((160, 160), Image.Resampling.LANCZOS)
                with tempfile.NamedTemporaryFile(dir=directory, prefix=".thumb-",
                                                 suffix=".png", delete=False) as stream:
                    temporary = Path(stream.name)
                try:
                    source.save(temporary, format="PNG", optimize=True)
                    os.replace(temporary, target)
                finally:
                    temporary.unlink(missing_ok=True)
        result.append({"id": cutout_id, "data_url": "data:image/png;base64," +
                       base64.b64encode(target.read_bytes()).decode("ascii")})
    return {"thumbnails": result}


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Prepare the cross-batch cutout catalog")
    parser.add_argument("--output-root", type=Path, default=CATALOG_ROOT)
    parser.add_argument("--full", action="store_true",
                        help="Recheck and hash every source asset even if timestamps are unchanged")
    args = parser.parse_args()
    print(json.dumps(prepare_catalog(output_root=args.output_root, full=args.full), indent=2))


if __name__ == "__main__":
    main()
