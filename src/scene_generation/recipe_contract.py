"""Reusable recipe v2, frozen cutout pools, and exact resolved scenes.

This module is backend-only. Existing version-1 scene JSON keeps its meaning.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
from collections import Counter
import tempfile
import re
from pathlib import Path

import albumentations as A
import numpy as np
from PIL import Image

from . import config
from .catalog import Catalog, Cutout, area_bin
from .engine import (_candidate_size, _compositor_settings, _edge_feather_px,
                     _exposure_gain, _masked_bounds, _overlap_fraction,
                     _visible_box, _zone_image, _sample_color_augmentation)


def _canonical(value: dict) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _digest(value: dict) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fields(value: object, required: set[str], optional: set[str], name: str) -> dict:
    if not isinstance(value, dict) or required - value.keys() or value.keys() - required - optional:
        raise ValueError(f"Invalid {name} fields")
    return value


def _number(value: object, low: float, high: float, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"Invalid {name}; expected {low} to {high}")
    return float(value)


def _pair(value: object, low: float, high: float, name: str) -> list[float]:
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"Invalid {name}")
    return [_number(item, low, high, name) for item in value]


def _rotation(value: object) -> dict:
    value = _fields(value, {"center", "jitter"}, set(), "rotation_degrees")
    center = value["center"]
    if type(center) is not int or not 0 <= center <= 359:
        raise ValueError("rotation_degrees.center must be an integer from 0 to 359")
    jitter = value["jitter"]
    if type(jitter) is not int or not 0 <= jitter <= 180:
        raise ValueError("rotation_degrees.jitter must be an integer from 0 to 180")
    return {"center": center, "jitter": jitter}


def _selector(value: object, schema_version: int) -> dict:
    value = _fields(value, {"batches"} if schema_version == 2 else set(),
                    {"species", "bbox_area_cm2", "validated_only"}, "selector")
    batches = value.get("batches")
    if schema_version == 2 and (not isinstance(batches, list) or not batches or len(batches) > 100 or any(
        not isinstance(item, str) or not item or len(item) > 100 for item in batches
    ) or len(set(batches)) != len(batches)):
        raise ValueError("selector.batches must contain distinct batch IDs")
    species = value.get("species", [])
    if not isinstance(species, list) or len(species) > 100 or any(
        not isinstance(item, str) or not item.strip() for item in species
    ):
        raise ValueError("Invalid selector.species")
    area = value.get("bbox_area_cm2", [0, 1e9])
    area = _pair(area, 0, 1e9, "selector.bbox_area_cm2")
    if area[0] >= area[1]:
        raise ValueError("selector.bbox_area_cm2 must have increasing bounds")
    validated = value.get("validated_only", True)
    if type(validated) is not bool:
        raise ValueError("selector.validated_only must be boolean")
    result = {"species": sorted(set(item.strip().casefold() for item in species)),
              "bbox_area_cm2": area, "validated_only": validated}
    if schema_version == 2:
        result["batches"] = batches
    return result


def validate_recipe(recipe: object) -> dict:
    """Return a normalized, strictly checked recipe; never resolve selections here."""
    recipe = _fields(recipe, {"kind", "schema_version", "recipe_id", "revision", "background",
                              "class_map", "compositor_profile", "slots", "zone_groups"},
                     {"shadow_direction_degrees", "max_cutout_uses_per_image"}, "recipe")
    if recipe["kind"] != "recipe" or type(recipe["schema_version"]) is not int or recipe["schema_version"] not in (2, 3):
        raise ValueError("Expected recipe schema version 2 or 3")
    schema_version = recipe["schema_version"]
    if not isinstance(recipe["recipe_id"], str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", recipe["recipe_id"]):
        raise ValueError("Invalid recipe_id")
    if type(recipe["revision"]) is not int or recipe["revision"] < 1:
        raise ValueError("revision must be a positive integer")
    background = _fields(recipe["background"], {"id", "footprint_cm2"}, set(), "background")
    if not isinstance(background["id"], str) or not background["id"]:
        raise ValueError("Invalid background.id")
    footprint = _number(background["footprint_cm2"], 1, 1e9, "background.footprint_cm2")
    if recipe["class_map"] != config.CLASS_IDS:
        raise ValueError("Unsupported class_map")
    if recipe["compositor_profile"] not in ("soil_match_v2", "soil_match_v3"):
        raise ValueError("Unsupported compositor_profile")
    direction = recipe.get("shadow_direction_degrees", 135)
    if type(direction) is not int or not 0 <= direction <= 359:
        raise ValueError("shadow_direction_degrees must be 0 to 359")
    reuse_limit = recipe.get("max_cutout_uses_per_image", 80)
    if type(reuse_limit) is not int or not 1 <= reuse_limit <= 80:
        raise ValueError("max_cutout_uses_per_image must be an integer from 1 to 80")
    slots, groups = recipe["slots"], recipe["zone_groups"]
    if not isinstance(slots, list) or not isinstance(groups, list) or len(slots) + len(groups) > 80:
        raise ValueError("Invalid slots or zone_groups")
    result = {"kind": "recipe", "schema_version": schema_version, "recipe_id": recipe["recipe_id"],
              "revision": recipe["revision"], "background": {"id": background["id"],
              "footprint_cm2": footprint}, "class_map": dict(config.CLASS_IDS),
              "compositor_profile": recipe["compositor_profile"], "shadow_direction_degrees": direction,
              "max_cutout_uses_per_image": reuse_limit, "slots": [], "zone_groups": []}
    ids = set()
    for slot in slots:
        slot = _fields(slot, {"id", "class", "anchor_xy", "selector"},
                       {"position_jitter_xy", "rotation_degrees", "scale_multiplier",
                        "pinned_cutout_id", "max_bbox_overlap", "flip_horizontal"}, "slot")
        common = _item_common(slot, ids, schema_version)
        anchor = _pair(slot["anchor_xy"], 0, 1, "anchor_xy")
        jitter = _pair(slot.get("position_jitter_xy", [0, 0]), 0, 1, "position_jitter_xy")
        pin = slot.get("pinned_cutout_id")
        if pin is not None and (not isinstance(pin, str) or not pin):
            raise ValueError("Invalid pinned_cutout_id")
        flip = slot.get("flip_horizontal", False)
        if type(flip) is not bool:
            raise ValueError("flip_horizontal must be boolean")
        result["slots"].append({**common, "anchor_xy": anchor, "position_jitter_xy": jitter,
                                "pinned_cutout_id": pin, "flip_horizontal": flip})
    for group in groups:
        group = _fields(group, {"id", "class", "count", "selector"},
                        {"region", "rotation_degrees", "scale_multiplier", "max_bbox_overlap"},
                        "zone_group")
        common = _item_common(group, ids, schema_version)
        count = group["count"]
        if not isinstance(count, list) or len(count) != 2 or any(
            type(n) is not int or not 0 <= n <= 80 for n in count
        ) or count[0] > count[1]:
            raise ValueError("Invalid zone_group.count")
        region = group.get("region")
        if region is not None:
            _zone_image(region, (512, 512))
        result["zone_groups"].append({**common, "count": count, "region": region})
    if len(result["slots"]) + sum(group["count"][1] for group in result["zone_groups"]) > 80:
        raise ValueError("Recipe could exceed the 80-plant scene limit")
    return result


def _item_common(item: dict, ids: set[str], schema_version: int) -> dict:
    item_id = item["id"]
    if not isinstance(item_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", item_id) or item_id in ids:
        raise ValueError("Placement rule IDs must be unique and nonempty")
    ids.add(item_id)
    if item["class"] not in ("crop", "weed"):
        raise ValueError("Rule class must be crop or weed")
    scale = _pair(item.get("scale_multiplier", [1, 1]), 0.1, 5, "scale_multiplier")
    if scale[0] > scale[1]:
        raise ValueError("scale_multiplier bounds must increase")
    overlap = _number(item.get("max_bbox_overlap", 0.25), 0, 1, "max_bbox_overlap")
    return {"id": item_id, "class": item["class"], "selector": _selector(item["selector"], schema_version),
            "rotation_degrees": _rotation(item.get("rotation_degrees", {"center": 0, "jitter": 0})),
            "scale_multiplier": scale, "max_bbox_overlap": overlap}


def build_catalog_snapshot(catalog: Catalog, batches: list[str],
                           cutout_ids: set[str] | None = None) -> dict:
    """Freeze eligible metadata and content hashes once, before resolving samples."""
    if not isinstance(batches, list) or not batches or len(batches) > 100 or any(
        not isinstance(batch, str) or not batch for batch in batches
    ) or len(set(batches)) != len(batches):
        raise ValueError("Provide distinct catalog batch IDs")
    records = {}
    for batch in sorted(batches):
        for cutout in sorted(catalog.eligible(batch), key=lambda item: item.id):
            if (cutout_ids is not None and cutout.id not in cutout_ids) or area_bin(cutout.area_cm2) is None or cutout.metadata is None:
                continue
            try:
                metadata = json.loads(cutout.metadata.read_text(encoding="utf-8"))
                category = metadata.get("category", {})
                if (category.get("common_name", "").strip().casefold() != cutout.species
                        or int(category.get("class_id", -1)) != cutout.source_class_id
                        or metadata.get("cutout_props", {}).get("extends_border") is not False
                        or (metadata.get("validated") is True) != cutout.validated):
                    continue
                with Image.open(cutout.image) as image, Image.open(cutout.mask) as mask:
                    if image.size != mask.size:
                        continue
                _masked_bounds(cutout.mask, cutout.source_class_id)
                records[cutout.id] = {
                    "batch": cutout.batch, "source_image_id": cutout.source_image_id,
                    "species": cutout.species, "label": cutout.label,
                    "source_class_id": cutout.source_class_id, "validated": cutout.validated,
                    "area_cm2": cutout.area_cm2, "image_sha256": _file_hash(cutout.image),
                    "mask_sha256": _file_hash(cutout.mask),
                    "metadata_sha256": _file_hash(cutout.metadata),
                }
            except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
                continue
    if not records:
        raise ValueError("Catalog snapshot contains no valid cutouts")
    snapshot = {"kind": "cutout_catalog_snapshot", "schema_version": 1,
                "batches": sorted(batches), "records": records}
    snapshot["snapshot_id"] = _digest(snapshot)
    return snapshot



def build_prepared_snapshot(catalog: Catalog, allowed_ids: set[str] | None = None) -> dict:
    """Freeze a prepared catalog version and optional split-specific pool."""
    prepared = getattr(catalog, "prepared", None)
    if prepared is None:
        raise ValueError("Prepare the cutout catalog before using version 3 recipes")
    if allowed_ids is not None and not allowed_ids <= prepared.by_id.keys():
        raise ValueError("Snapshot contains cutouts outside the prepared catalog")
    snapshot = {"kind": "cutout_catalog_snapshot", "schema_version": 2,
                "catalog_version": prepared.version,
                "allowed_ids": None if allowed_ids is None else sorted(allowed_ids)}
    snapshot["snapshot_id"] = _digest(snapshot)
    return snapshot


def snapshot_pool(catalog: Catalog, snapshot: dict, rule: dict) -> list[str]:
    """Find the frozen eligible IDs for one rule."""
    if snapshot["schema_version"] == 1:
        return _pool(snapshot, rule)
    prepared = catalog.prepared_for_version(snapshot["catalog_version"])
    pool = prepared.pool(rule)
    allowed = snapshot["allowed_ids"]
    if allowed is None:
        return pool
    allowed_set = set(allowed)
    return tuple(cutout_id for cutout_id in pool if cutout_id in allowed_set)


def snapshot_record(catalog: Catalog, snapshot: dict, cutout_id: str) -> dict:
    if snapshot["schema_version"] == 1:
        return snapshot["records"][cutout_id]
    row = catalog.prepared_for_version(snapshot["catalog_version"]).by_id[cutout_id]
    return {"batch": row["batch"], "source_image_id": row["source_image_id"],
            "species": row["species"], "label": row["label"],
            "source_class_id": row["source_class_id"], "validated": row["validated"],
            "area_cm2": row["area_cm2"],
            "image_path": row["image_path"], "mask_path": row["mask_path"],
            "metadata_path": row["metadata_path"],
            "image_sha256": row["image_sha256"], "mask_sha256": row["mask_sha256"],
            "metadata_sha256": row["metadata_sha256"]}


def save_catalog_snapshot(snapshot: dict, directory: Path) -> Path:
    """Persist a content-addressed snapshot for later resolution runs."""
    snapshot = _check_snapshot(snapshot)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f'{snapshot["snapshot_id"]}.json'
    serialized = (json.dumps(snapshot, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    if target.exists():
        if load_catalog_snapshot(target) != snapshot:
            raise ValueError("Existing catalog snapshot file has different contents")
        return target
    with tempfile.NamedTemporaryFile(dir=directory, prefix=".snapshot-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(serialized)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def load_catalog_snapshot(path: Path) -> dict:
    """Load a saved snapshot and check its content identity."""
    return _check_snapshot(json.loads(Path(path).read_text(encoding="utf-8")))


def _pool(snapshot: dict, rule: dict) -> list[str]:
    selector = rule["selector"]
    label = config.CLASS_IDS[rule["class"]]
    return sorted(cutout_id for cutout_id, record in snapshot["records"].items()
                  if record["label"] == label
                  and ("batches" not in selector or record["batch"] in selector["batches"])
                  and (not selector["species"] or record["species"] in selector["species"])
                  and selector["bbox_area_cm2"][0] <= record["area_cm2"] < selector["bbox_area_cm2"][1]
                  and (not selector["validated_only"] or record["validated"]))


def _check_snapshot(snapshot: object) -> dict:
    if not isinstance(snapshot, dict):
        raise ValueError("Invalid catalog snapshot")
    if snapshot.get("schema_version") == 1:
        snapshot = _fields(snapshot, {"kind", "schema_version", "batches", "records", "snapshot_id"},
                           set(), "catalog snapshot")
    else:
        snapshot = _fields(snapshot, {"kind", "schema_version", "catalog_version", "allowed_ids", "snapshot_id"},
                           set(), "catalog snapshot")
    if snapshot["kind"] != "cutout_catalog_snapshot" or type(snapshot["schema_version"]) is not int:
        raise ValueError("Invalid catalog snapshot")
    if snapshot["schema_version"] == 1:
        if not isinstance(snapshot.get("records"), dict):
            raise ValueError("Invalid catalog snapshot records")
    elif snapshot["schema_version"] == 2:
        if (not isinstance(snapshot.get("catalog_version"), str)
                or (snapshot.get("allowed_ids") is not None and
                    (not isinstance(snapshot["allowed_ids"], list)
                     or any(not isinstance(item, str) for item in snapshot["allowed_ids"])
                     or snapshot["allowed_ids"] != sorted(set(snapshot["allowed_ids"]))))):
            raise ValueError("Invalid prepared catalog snapshot")
    else:
        raise ValueError("Unsupported catalog snapshot version")
    if (not isinstance(snapshot.get("snapshot_id"), str)
            or snapshot["snapshot_id"] != _digest({key: value for key, value in snapshot.items()
                                                   if key != "snapshot_id"})):
        raise ValueError("Invalid catalog snapshot or content hash")
    return snapshot


def resolve_recipe(catalog: Catalog, recipe: dict, snapshot: dict, seed: int,
                   sample_index: int = 0) -> dict:
    """Resolve all randomness into an exact, replayable scene."""
    recipe = validate_recipe(recipe)
    snapshot = _check_snapshot(snapshot)
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("seed must be a 64-bit unsigned integer")
    if type(sample_index) is not int or not 0 <= sample_index < 2**64:
        raise ValueError("sample_index must be a 64-bit unsigned integer")
    background_id = recipe["background"]["id"]
    if background_id not in catalog.backgrounds:
        raise ValueError("Recipe background is unavailable")
    with Image.open(catalog.backgrounds[background_id]) as source:
        background = source.convert("RGB")
    if background.width > 10000 or background.height > 10000:
        raise ValueError("Background is too large for this trial")
    recipe_hash = _digest(recipe)
    sample_seed = int.from_bytes(hashlib.sha256(
        f'{recipe_hash}:{snapshot["snapshot_id"]}:{seed}:{sample_index}'.encode()).digest()[:8], "big")
    rng = random.Random(sample_seed)
    placements, boxes, use_counts = [], [], Counter()
    width, height = background.size
    for kind, rule in [("slot", item) for item in recipe["slots"]] + [
        ("zone_group", item) for item in recipe["zone_groups"]]:
        count = 1 if kind == "slot" else rng.randint(*rule["count"])
        if not count:
            continue
        pool = snapshot_pool(catalog, snapshot, rule)
        if not pool:
            raise ValueError(f'No eligible cutouts for {rule["id"]}')
        if kind == "slot" and rule["pinned_cutout_id"] is not None:
            pin = rule["pinned_cutout_id"]
            if pin not in pool:
                raise ValueError(f'Pinned cutout is not eligible for {rule["id"]}')
            pool = [pin]
        if kind == "zone_group":
            region = rule["region"]
            if region is None:
                centers = None
            else:
                alpha = _zone_image(region, (width, height))[:, :, 3] > 127
                centers = np.flatnonzero(alpha)
                if count and not len(centers):
                    raise ValueError(f'No painted centers for {rule["id"]}')
        for ordinal in range(count):
            placed = False
            for _ in range(100):
                if recipe["schema_version"] == 3 and len(pool) > 256:
                    # Most large pools have unused cutouts. Rejection sampling avoids
                    # rebuilding a list of every ID for each placement.
                    cutout_id = None
                    for _sample in range(64):
                        candidate = pool[rng.randrange(len(pool))]
                        if use_counts[candidate] == 0:
                            cutout_id = candidate
                            break
                    if cutout_id is None:
                        choices = [item for item in pool if use_counts[item] < recipe["max_cutout_uses_per_image"]]
                        if not choices:
                            raise ValueError(f'Cutout reuse limit reached for {rule["id"]}; increase max uses per image or widen its selector')
                        fewest_uses = min(use_counts[item] for item in choices)
                        cutout_id = rng.choice([item for item in choices if use_counts[item] == fewest_uses])
                else:
                    choices = [item for item in pool if use_counts[item] < recipe["max_cutout_uses_per_image"]]
                    if not choices:
                        raise ValueError(f'Cutout reuse limit reached for {rule["id"]}; increase max uses per image or widen its selector')
                    fewest_uses = min(use_counts[item] for item in choices)
                    cutout_id = rng.choice([item for item in choices if use_counts[item] == fewest_uses])
                record = snapshot_record(catalog, snapshot, cutout_id)
                cutout = (catalog.prepared_for_version(snapshot["catalog_version"]).cutout(cutout_id)
                          if snapshot["schema_version"] == 2 else catalog.get_cutout(cutout_id))
                if cutout is None or cutout.label != record["label"] or cutout.area_cm2 != record["area_cm2"]:
                    raise ValueError(f'Catalog changed since snapshot: {cutout_id}')
                rotation = rule["rotation_degrees"]
                degrees = (rotation["center"] + rng.randint(-rotation["jitter"], rotation["jitter"])) % 360
                scale = rng.uniform(*rule["scale_multiplier"])
                cw, ch = _candidate_size(cutout, width * height,
                                         recipe["background"]["footprint_cm2"], degrees)
                cw, ch = max(1, round(cw * scale)), max(1, round(ch * scale))
                if cw > 100000 or ch > 100000:
                    continue
                if kind == "slot":
                    cx = round((rule["anchor_xy"][0] + rng.uniform(-rule["position_jitter_xy"][0],
                              rule["position_jitter_xy"][0])) * width)
                    cy = round((rule["anchor_xy"][1] + rng.uniform(-rule["position_jitter_xy"][1],
                              rule["position_jitter_xy"][1])) * height)
                    cx, cy = max(0, min(width, cx)), max(0, min(height, cy))
                elif centers is None:
                    cx, cy = rng.randrange(width), rng.randrange(height)
                else:
                    index = int(centers[rng.randrange(len(centers))])
                    cy, cx = divmod(index, width)
                x, y = cx - cw // 2, cy - ch // 2
                box = (x, y, cw, ch)
                visible = _visible_box(box, width, height)
                if not visible[2] or not visible[3] or any(
                    _overlap_fraction(visible, old) > rule["max_bbox_overlap"] for old in boxes
                ):
                    continue
                gain = _exposure_gain(cutout, background, box, recipe["compositor_profile"])
                augmentation_seed = int.from_bytes(hashlib.sha256(
                    f'{sample_seed}:{len(placements)}:{cutout_id}:color_v1'.encode()
                ).digest()[:4], "big")
                color_replay = _sample_color_augmentation(augmentation_seed)
                placements.append({"rule_id": rule["id"], "rule_kind": kind,
                                   "ordinal": ordinal, "cutout_id": cutout_id,
                                   "source": record, "label": record["label"],
                                   "x": x, "y": y, "width": cw, "height": ch,
                                   "rotation_degrees": degrees,
                                   "flip_horizontal": rule["flip_horizontal"] if kind == "slot" else bool(rng.getrandbits(1)),
                                   "exposure_gain": gain,
                                   "color_augmentation_seed": augmentation_seed,
                                   "color_augmentation_replay": color_replay,
                                   "albumentations_version": A.__version__,
                                   "edge_feather_px": _edge_feather_px(cw, ch),
                                   "compositor": _compositor_settings(cutout, background, box,
                                                                        recipe["shadow_direction_degrees"],
                                                                        recipe["compositor_profile"])})
                boxes.append(visible)
                use_counts[cutout_id] += 1
                placed = True
                break
            if not placed:
                raise ValueError(f'Could not place {rule["id"]} member {ordinal + 1} within 100 attempts')
    return {"kind": "resolved_scene", "schema_version": 1,
            "recipe_id": recipe["recipe_id"], "recipe_revision": recipe["revision"],
            "recipe_sha256": recipe_hash, "catalog_snapshot_id": snapshot["snapshot_id"],
            "seed": seed, "sample_index": sample_index, "sample_seed": sample_seed,
            "background": background_id,
            "background_sha256": _file_hash(catalog.backgrounds[background_id]),
            "class_ids": dict(config.CLASS_IDS), "compositor_profile": recipe["compositor_profile"],
            **({"catalog_version": snapshot["catalog_version"]} if snapshot["schema_version"] == 2 else {}),
            "placements": placements}


def verify_resolved_scene(catalog: Catalog, scene: object) -> dict:
    scene = _fields(scene, {"kind", "schema_version", "recipe_id", "recipe_revision",
                            "recipe_sha256", "catalog_snapshot_id", "seed", "sample_index",
                            "sample_seed", "background", "background_sha256", "class_ids",
                            "compositor_profile", "placements"}, {"catalog_version"}, "resolved scene")
    if (scene["kind"] != "resolved_scene" or type(scene["schema_version"]) is not int
            or scene["schema_version"] != 1 or scene["class_ids"] != config.CLASS_IDS
            or scene["compositor_profile"] not in ("soil_match_v2", "soil_match_v3")
            or not isinstance(scene["placements"], list) or len(scene["placements"]) > 80):
        raise ValueError("Unsupported resolved scene")
    path = catalog.backgrounds.get(scene["background"])
    if path is None or _file_hash(path) != scene["background_sha256"]:
        raise ValueError("Resolved scene background changed or is unavailable")
    for placement in scene["placements"]:
        if not isinstance(placement, dict):
            raise ValueError("Invalid resolved scene placement")
        compositor = placement.get("compositor")
        if (scene["compositor_profile"] == "soil_match_v3"
                and (not isinstance(compositor, dict)
                     or compositor.get("profile") != "soil_match_v3")):
            raise ValueError("Resolved scene compositor profile disagrees with placement")
        cutout = (catalog.prepared_for_version(scene["catalog_version"]).cutout(placement.get("cutout_id"))
                  if scene.get("catalog_version") else catalog.get_cutout(placement.get("cutout_id")))
        source = placement.get("source")
        if cutout is None or not isinstance(source, dict) or cutout.metadata is None:
            raise ValueError("Resolved scene cutout is unavailable")
        if (cutout.label != placement.get("label") or source.get("label") != cutout.label
                or source.get("area_cm2") != cutout.area_cm2
                or _file_hash(cutout.image) != source.get("image_sha256")
                or _file_hash(cutout.mask) != source.get("mask_sha256")
                or _file_hash(cutout.metadata) != source.get("metadata_sha256")):
            raise ValueError(f'Resolved scene cutout changed: {cutout.id}')
    return scene
