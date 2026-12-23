"""Read the local cutout collection without changing source files."""

from __future__ import annotations

import json
import math
import sqlite3
import threading
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from . import config


def area_bin(area_cm2: float | None) -> str | None:
    if area_cm2 is None or not math.isfinite(area_cm2) or area_cm2 <= 0:
        return None
    for name, lower, upper in config.AREA_BINS:
        if lower <= area_cm2 and (upper is None or area_cm2 < upper):
            return name
    return None


@dataclass(frozen=True)
class Cutout:
    id: str
    batch: str
    species: str
    label: int
    image: Path
    mask: Path
    source_class_id: int
    validated: bool
    area_cm2: float | None
    metadata: Path | None = None
    source_image_id: str | None = None


class Catalog:
    """Database-backed catalog; batches are loaded on demand to limit startup I/O."""

    def __init__(self, cutout_root: Path | None = None,
                 background_root: Path = config.BACKGROUND_ROOT,
                 db_path: Path = config.CUTOUT_DB,
                 asset_root: Path = config.CUTOUT_ROOT):
        self.cutout_root = cutout_root
        self.db_path = db_path if cutout_root is None else None
        self.asset_root = asset_root
        self.background_root = background_root
        self.backgrounds: dict[str, Path] = {}
        for path in config.background_paths(background_root):
            if path.name in self.backgrounds:
                raise ValueError(f"Duplicate background filename: {path.name}")
            self.backgrounds[path.name] = path
        self.cutouts: dict[str, Cutout] = {}
        self.skipped = Counter()
        self._loaded_batches: set[str] = set()
        self._load_lock = threading.RLock()
        self._batches: dict[str, dict] = {}
        self.prepared = None
        self._prepared_versions = {}
        if self.db_path is not None:
            from .prepared_catalog import CATALOG_ROOT, PreparedCatalog
            if (CATALOG_ROOT / "current.json").is_file():
                self.prepared = PreparedCatalog(asset_root=self.asset_root)
                self._prepared_versions[self.prepared.version] = self.prepared
        if self.db_path is not None:
            self._read_batch_index()
        else:
            for batch in sorted(cutout_root.iterdir()) if cutout_root.is_dir() else []:
                if batch.is_dir():
                    for path in batch.glob("*.json"):
                        self._add_fixture(path, batch.name)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        connection.row_factory = sqlite3.Row
        return connection

    @staticmethod
    def _named_category_clause() -> str:
        return "category_common_name IS NOT NULL AND trim(category_common_name) != ''"

    @staticmethod
    def _empty_batch() -> dict:
        return {"crop": 0, "weed": 0, "validated_crop": None, "validated_weed": None,
                "area_bins": {name: {"crop": 0, "weed": 0, "validated_crop": 0, "validated_weed": 0}
                              for name, _, _ in config.AREA_BINS}}

    def _read_batch_index(self) -> None:
        query = ("SELECT batch_id, category_common_name, COUNT(*) AS n FROM semif "
                 "WHERE cutout_exists=1 AND extends_border=0 AND "
                 f"{self._named_category_clause()} GROUP BY batch_id, category_common_name")
        self._weed_species: set[str] = set()
        with self._connect() as connection:
            for row in connection.execute(query):
                if not row["batch_id"]:
                    continue
                batch = self._batches.setdefault(row["batch_id"], self._empty_batch())
                name = row["category_common_name"].strip().casefold()
                key = "crop" if name in config.CROP_NAMES else "weed"
                if key == "weed":
                    self._weed_species.add(name)
                batch[key] += row["n"]

    def _asset_path(self, raw: str | None) -> Path | None:
        if not isinstance(raw, str) or not raw:
            return None
        relative = Path(raw.lstrip("/"))
        if relative.parts[:1] != ("semifield-cutouts",) or ".." in relative.parts:
            return None
        return self.asset_root / relative

    def _load_batch(self, batch: str) -> None:
        if self.db_path is None or batch not in self._batches:
            return
        with self._load_lock:
            if batch in self._loaded_batches:
                return
            query = ("SELECT batch_id, image_id, cutout_id, category_common_name, category_class_id, "
                     "cutout_path, cutout_mask_path, cutout_json_path "
                     "FROM semif WHERE batch_id=? AND cutout_exists=1 AND extends_border=0 "
                     f"AND {self._named_category_clause()}")
            with self._connect() as connection:
                for row in connection.execute(query, (batch,)):
                    self._add_db_row(row)
            self._batches[batch] = self._summarize_cutouts(batch)
            self._loaded_batches.add(batch)

    def _add_db_row(self, row: sqlite3.Row) -> None:
        try:
            name = row["category_common_name"].strip().casefold()
            label = 1 if name in config.CROP_NAMES else 2
            class_id = int(row["category_class_id"])
            if not 1 <= class_id <= 255:
                raise ValueError("invalid source class ID")
            image = self._asset_path(row["cutout_path"])
            mask = self._asset_path(row["cutout_mask_path"])
            metadata = self._asset_path(row["cutout_json_path"])
            if image is None or mask is None or metadata is None or not image.is_file() or not mask.is_file():
                self.skipped["missing_pair"] += 1
                return
            data = json.loads(metadata.read_text(encoding="utf-8"))
            props = data.get("cutout_props")
            json_area = props.get("bbox_area_cm2") if isinstance(props, dict) else None
            area = (float(json_area) if isinstance(json_area, (float, int))
                    and not isinstance(json_area, bool) and math.isfinite(json_area)
                    and json_area > 0 else None)
            cutout_id = f'{row["batch_id"]}/{row["cutout_id"]}'
            if not row["cutout_id"] or cutout_id in self.cutouts:
                self.skipped["duplicate_or_missing_id"] += 1
                return
            self.cutouts[cutout_id] = Cutout(
                id=cutout_id, batch=row["batch_id"], species=name, label=label,
                image=image, mask=mask, source_class_id=class_id,
                validated=data.get("validated") is True, area_cm2=area,
                metadata=metadata, source_image_id=row["image_id"],
            )
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
            self.skipped["invalid_metadata"] += 1

    def _add_fixture(self, path: Path, batch: str) -> None:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("cutout_props", {}).get("extends_border") is not False:
                self.skipped["border_excluded"] += 1
                return
            name = str(data["category"]["common_name"]).strip().casefold()
            if name in config.CROP_NAMES:
                label = 1
            elif name:
                label = 2
            else:
                self.skipped["missing_category"] += 1
                return
            image = path.with_suffix(".png")
            mask = path.with_name(path.stem + "_mask.png")
            if not image.is_file() or not mask.is_file():
                self.skipped["missing_pair"] += 1
                return
            source_class_id = int(data["category"]["class_id"])
            if not 1 <= source_class_id <= 255:
                raise ValueError("invalid source class ID")
            area = data.get("cutout_props", {}).get("bbox_area_cm2")
            area = float(area) if isinstance(area, (float, int)) and not isinstance(area, bool) and math.isfinite(area) and area > 0 else None
            cutout_id = f"{batch}/{path.stem}"
            self.cutouts[cutout_id] = Cutout(
                id=cutout_id, batch=batch, species=name, label=label,
                image=image, mask=mask, source_class_id=source_class_id,
                validated=data.get("validated") is True, area_cm2=area,
                metadata=path, source_image_id=path.stem,
            )
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
            self.skipped["invalid_metadata"] += 1

    def prepared_for_version(self, version: str):
        if self.prepared is not None and self.prepared.version == version:
            return self.prepared
        if version not in self._prepared_versions:
            from .prepared_catalog import PreparedCatalog
            self._prepared_versions[version] = PreparedCatalog(
                asset_root=self.asset_root, version=version)
        return self._prepared_versions[version]

    def get_cutout(self, cutout_id: str | None) -> Cutout | None:
        if isinstance(cutout_id, str) and self.prepared is not None:
            prepared_cutout = self.prepared.cutout(cutout_id)
            if prepared_cutout is not None:
                return prepared_cutout
        if isinstance(cutout_id, str) and "/" in cutout_id:
            self._load_batch(cutout_id.split("/", 1)[0])
        with self._load_lock:
            return self.cutouts.get(cutout_id)

    def eligible(self, batch: str, include_unvalidated: bool = True) -> list[Cutout]:
        self._load_batch(batch)
        with self._load_lock:
            return [c for c in self.cutouts.values()
                    if c.batch == batch and c.id not in config.EXCLUDED_CUTOUT_IDS
                    and (include_unvalidated or c.validated)]

    def cutout_options(self, batch: str, include_unvalidated: bool = True) -> list[dict]:
        return [
            {"id": cutout.id, "species": cutout.species, "label": cutout.label,
             "area_cm2": cutout.area_cm2, "area_bin": area_bin(cutout.area_cm2),
             "validated": cutout.validated}
            for cutout in sorted(self.eligible(batch, include_unvalidated),
                                 key=lambda item: (item.species, item.area_cm2 or 0, item.id))
            if area_bin(cutout.area_cm2) is not None
        ]

    def _summarize_cutouts(self, batch: str) -> dict:
        row = self._empty_batch()
        row["validated_crop"] = row["validated_weed"] = 0
        for cutout in self.cutouts.values():
            if cutout.batch != batch:
                continue
            key = "crop" if cutout.label == 1 else "weed"
            row[key] += 1
            if cutout.validated:
                row[f"validated_{key}"] += 1
            bin_name = area_bin(cutout.area_cm2)
            if bin_name:
                row["area_bins"][bin_name][key] += 1
                if cutout.validated:
                    row["area_bins"][bin_name][f"validated_{key}"] += 1
        return row

    def summary(self) -> dict:
        with self._load_lock:
            batches = (self._batches.copy() if self.db_path is not None else
                       {batch: self._summarize_cutouts(batch)
                        for batch in {c.batch for c in self.cutouts.values()}})
        batches = {batch: counts for batch, counts in batches.items()
                   if counts["crop"] > 0}
        ordered = sorted(batches.items(), key=lambda item: item[0], reverse=True)
        batches = dict(sorted(ordered, key=lambda item: item[0].split("_", 1)[0]))
        return {
            "backgrounds": list(self.backgrounds),
            "background_items": [{"id": name, "batch": path.parent.name}
                                 for name, path in self.backgrounds.items()],
            "batches": batches,
            "skipped": dict(self.skipped),
            "class_ids": config.CLASS_IDS,
            "weed_species": (sorted(self._weed_species) if self.db_path is not None else
                             sorted({c.species for c in self.cutouts.values() if c.label == 2})),
            "area_bins": [name for name, _, _ in config.AREA_BINS],
            "default_background_fov_cm2": config.DEFAULT_BACKGROUND_FOV_CM2,
        }
