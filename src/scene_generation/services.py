"""Reusable recipe saving, preview snapshots, and cutout thumbnails."""

from __future__ import annotations

import io
import json
import os
import tempfile
import threading
from pathlib import Path

import numpy as np
from PIL import Image

from . import config
from .catalog import Catalog, area_bin
from .engine import _masked_bounds
from .recipe_contract import (build_catalog_snapshot, build_prepared_snapshot, resolve_recipe,
                              save_catalog_snapshot, validate_recipe)


def cutout_preview_png(cutout) -> bytes:
    """Transparent, mask-aligned plant preview with the compositor's padded bounds."""
    with Image.open(cutout.image) as source, Image.open(cutout.mask) as source_mask:
        if source.size != source_mask.size:
            raise ValueError("Cutout and mask dimensions disagree")
        bounds = _masked_bounds(cutout.mask, cutout.source_class_id)
        foreground = np.asarray(source_mask.crop(bounds)) == cutout.source_class_id
        pixels = np.asarray(source.crop(bounds).convert("RGBA")).copy()
        pixels[~foreground, :3] = 0
        pixels[:, :, 3] = foreground.astype(np.uint8) * 255
        preview = Image.fromarray(pixels)
        preview.thumbnail((768, 768), Image.Resampling.LANCZOS)
        stream = io.BytesIO()
        preview.save(stream, format="PNG")
    return stream.getvalue()



def save_reusable_recipe(recipe: dict, output_root: Path = config.OUTPUT_ROOT) -> Path:
    """Save one immutable revision, or return its existing identical file."""
    recipe = validate_recipe(recipe)
    target = (output_root / "recipes" / recipe["recipe_id"] /
              f'revision_{recipe["revision"]}.json')
    content = (json.dumps(recipe, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if target.read_bytes() != content:
            try:
                existing = validate_recipe(json.loads(target.read_text(encoding="utf-8")))
            except (ValueError, OSError, json.JSONDecodeError):
                existing = None
            if existing != recipe:
                raise ValueError("Recipe revision already exists with different content; increase revision")
        return target
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".recipe-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.link(temporary, target)
    except FileExistsError:
        if target.read_bytes() != content:
            raise ValueError("Recipe revision already exists with different content; increase revision")
    finally:
        temporary.unlink(missing_ok=True)
    return target


class RecipePreviewService:
    """Cache frozen snapshots per batch set for responsive rerolls."""

    def __init__(self, catalog: Catalog, output_root: Path = config.OUTPUT_ROOT):
        self.catalog = catalog
        self.output_root = output_root
        self._lock = threading.Lock()
        self._snapshots: dict[tuple[str, ...], dict] = {}

    def resolve(self, recipe: dict, seed: int, sample_index: int) -> dict:
        recipe = validate_recipe(recipe)
        if recipe["schema_version"] == 3:
            prepared = self.catalog.prepared
            if prepared is None:
                raise ValueError("Prepare the cutout catalog before previewing version 3 recipes")
            for rule in [*recipe["slots"], *recipe["zone_groups"]]:
                if (rule.get("count", [1, 1])[1] > 0 and not prepared.pool(rule)):
                    raise ValueError(f'No eligible cutouts for {rule["id"]}')
            snapshot = build_prepared_snapshot(self.catalog)
            save_catalog_snapshot(snapshot, self.output_root / "snapshots")
            return resolve_recipe(self.catalog, recipe, snapshot, seed, sample_index)
        batches = sorted({batch for rule in [*recipe["slots"], *recipe["zone_groups"]]
                          for batch in rule["selector"]["batches"]})
        if not batches:
            raise ValueError("Add a slot or zone group before rerolling")
        candidate_ids = set()
        for rule in [*recipe["slots"], *recipe["zone_groups"]]:
            if "count" in rule and rule["count"] == [0, 0]:
                continue
            selector = rule["selector"]
            for batch in selector["batches"]:
                for item in self.catalog.eligible(batch, not selector["validated_only"]):
                    if (item.label == config.CLASS_IDS[rule["class"]]
                            and area_bin(item.area_cm2) is not None
                            and (not selector["species"] or item.species in selector["species"])
                            and selector["bbox_area_cm2"][0] <= item.area_cm2 < selector["bbox_area_cm2"][1]
                            and ("pinned_cutout_id" not in rule or rule["pinned_cutout_id"] is None
                                 or item.id == rule["pinned_cutout_id"])):
                        candidate_ids.add(item.id)
        if not candidate_ids:
            raise ValueError("No eligible cutouts match the recipe rules")
        key = tuple(sorted(candidate_ids))
        with self._lock:
            if key not in self._snapshots:
                snapshot = build_catalog_snapshot(self.catalog, batches, candidate_ids)
                save_catalog_snapshot(snapshot, self.output_root / "snapshots")
                self._snapshots[key] = snapshot
            snapshot = self._snapshots[key]
        return resolve_recipe(self.catalog, recipe, snapshot, seed, sample_index)


