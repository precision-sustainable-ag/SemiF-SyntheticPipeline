"""Plan and render deterministic crop/weed scenes from local artifacts."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import random
import shutil
import tempfile
from functools import lru_cache
from pathlib import Path

import albumentations as A
import numpy as np
from PIL import Image, ImageFilter, ImageOps

from . import config
from .catalog import Catalog, Cutout, area_bin

RESAMPLE = Image.Resampling if hasattr(Image, "Resampling") else Image
ZONE_SIZE = (512, 512)


def _int_setting(settings: dict, name: str, low: int, high: int) -> int:
    value = settings.get(name)
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer from {low} to {high}")
    return value


def _zone_image(data_url: str | None, size: tuple[int, int]) -> np.ndarray:
    if not data_url:
        return np.zeros((size[1], size[0], 4), dtype=np.uint8)
    if not isinstance(data_url, str) or not data_url.startswith("data:image/png;base64,") or len(data_url) > 3_000_000:
        raise ValueError("Invalid painted zone image")
    try:
        raw = base64.b64decode(data_url.partition(",")[2], validate=True)
        with Image.open(io.BytesIO(raw)) as image:
            if image.size != ZONE_SIZE:
                raise ValueError("Painted zones must use the 512 x 512 editor canvas")
            return np.asarray(image.convert("RGBA").resize(size, RESAMPLE.NEAREST))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot decode painted zones: {exc}") from exc


def _allowed_centers(zones: np.ndarray, label: int) -> np.ndarray | None:
    opaque = zones[:, :, 3] > 127
    rgb = zones[:, :, :3]
    excluded = opaque & (rgb[:, :, 2] > 180) & (rgb[:, :, 0] < 100)
    if label == 1:
        painted = opaque & (rgb[:, :, 0] > 180) & (rgb[:, :, 1] < 100)
    else:
        painted = opaque & (rgb[:, :, 0] > 180) & (rgb[:, :, 1] > 180)
    allowed = painted if painted.any() else ~excluded
    coords = np.argwhere(allowed & ~excluded)
    return coords if len(coords) else None


@lru_cache(maxsize=512)
def _masked_bounds(mask_path: Path, source_class_id: int) -> tuple[int, int, int, int]:
    with Image.open(mask_path) as source:
        mask = np.asarray(source)
    if mask.ndim != 2 or not np.all((mask == 0) | (mask == source_class_id)):
        raise ValueError(f"Invalid source class mask: {mask_path}")
    ys, xs = np.nonzero(mask == source_class_id)
    if not len(xs):
        raise ValueError(f"Empty source class mask: {mask_path}")
    left, upper = max(0, int(xs.min()) - 2), max(0, int(ys.min()) - 2)
    right, lower = min(mask.shape[1], int(xs.max()) + 3), min(mask.shape[0], int(ys.max()) + 3)
    return left, upper, right, lower


@lru_cache(maxsize=512)
def _rotated_size(width: int, height: int, degrees: int) -> tuple[int, int]:
    if degrees % 180 == 0:
        return width, height
    if degrees % 90 == 0:
        return height, width
    return Image.new("1", (width, height)).rotate(degrees, expand=True).size


def _candidate_size(cutout: Cutout, background_pixels: int, background_fov_cm2: float,
                    rotation_degrees: int) -> tuple[int, int]:
    left, upper, right, lower = _masked_bounds(cutout.mask, cutout.source_class_id)
    width, height = right - left, lower - upper
    target_bbox_pixels = cutout.area_cm2 * background_pixels / background_fov_cm2
    scale = math.sqrt(target_bbox_pixels / (width * height))
    rotated_width, rotated_height = _rotated_size(width, height, rotation_degrees)
    return max(1, round(rotated_width * scale)), max(1, round(rotated_height * scale))


def _sample_fill_augmentation(seed: int) -> dict:
    """Sample the original pipeline's three cutout transforms for exact replay."""
    transform = A.ReplayCompose([
        A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5), A.RandomRotate90(p=1),
    ])
    transform.set_random_seed(seed)
    for index, child in enumerate(transform.transforms):
        child.set_random_seed((seed + index * 0x9E3779B9) % (2**32))
    marker = np.zeros((2, 3, 3), dtype=np.uint8)
    replay = transform(image=marker, mask=marker[:, :, 0])["replay"]
    return json.loads(json.dumps(replay))


def _sample_color_augmentation(seed: int) -> dict:
    """Freeze a restrained, per-placement Albumentations color replay."""
    transform = A.ReplayCompose([
        A.RandomBrightnessContrast(brightness_limit=0.08, contrast_limit=0.08, p=1),
        A.HueSaturationValue(hue_shift_limit=4, sat_shift_limit=8,
                             val_shift_limit=6, p=0.5),
    ])
    transform.set_random_seed(seed)
    marker = np.zeros((2, 3, 3), dtype=np.uint8)
    return json.loads(json.dumps(transform(image=marker)["replay"]))


def _valid_flip_replay(item: dict) -> bool:
    params = item.get("params")
    if not item["applied"]:
        return params is None
    return isinstance(params, dict) and params.get("shape") in ([2, 3, 3], (2, 3, 3))


def _validated_fill_replay(value: object) -> dict | None:
    if value is None:
        return None
    if not isinstance(value, dict) or value.get("__class_fullname__") != "ReplayCompose":
        raise ValueError("Invalid Albumentations replay")
    transforms = value.get("transforms")
    names = ("HorizontalFlip", "VerticalFlip", "RandomRotate90")
    if (not isinstance(transforms, list) or len(transforms) != 3
            or [item.get("__class_fullname__") if isinstance(item, dict) else None
                for item in transforms] != list(names)
            or any(type(item.get("applied")) is not bool for item in transforms)
            or any(not _valid_flip_replay(item) for item in transforms[:2])
            or transforms[2].get("applied") is not True
            or not isinstance(transforms[2].get("params"), dict)
            or type(transforms[2]["params"].get("factor")) is not int
            or transforms[2]["params"]["factor"] not in range(4)
            or transforms[2]["params"].get("shape") not in ([2, 3, 3], (2, 3, 3))
            or value.get("bbox_params") is not None
            or value.get("keypoint_params") is not None
            or value.get("additional_targets") != {}):
        raise ValueError("Invalid Albumentations replay")
    return value


def _overlap_fraction(box: tuple[int, int, int, int], other: tuple[int, int, int, int]) -> float:
    x1, y1, w1, h1 = box
    x2, y2, w2, h2 = other
    overlap = max(0, min(x1 + w1, x2 + w2) - max(x1, x2)) * max(0, min(y1 + h1, y2 + h2) - max(y1, y2))
    return overlap / max(1, w1 * h1)


def _visible_box(box: tuple[int, int, int, int], width: int, height: int) -> tuple[int, int, int, int]:
    """Use only the on-image footprint for overlap checks; retain full recipe geometry."""
    x, y, box_width, box_height = box
    left, top = max(0, x), max(0, y)
    right, bottom = min(width, x + box_width), min(height, y + box_height)
    return left, top, max(0, right - left), max(0, bottom - top)


def plan_scene(catalog: Catalog, settings: dict) -> dict:
    if not isinstance(settings, dict):
        raise ValueError("Settings must be an object")
    background_id = settings.get("background")
    if background_id not in catalog.backgrounds:
        raise ValueError("Select one of the configured backgrounds")
    batch = settings.get("batch")
    if not isinstance(batch, str) or batch not in catalog.summary()["batches"]:
        raise ValueError("Select a cutout batch")
    include_unvalidated = settings.get("include_unvalidated", True)
    if type(include_unvalidated) is not bool:
        raise ValueError("include_unvalidated must be true or false")
    crop_count = _int_setting(settings, "crop_count", 0, 40)
    weed_count = _int_setting(settings, "weed_count", 0, 40)
    selected_bins = settings.get("area_bins")
    valid_bins = {name for name, _, _ in config.AREA_BINS}
    if not isinstance(selected_bins, list) or not selected_bins or any(type(name) is not str or name not in valid_bins for name in selected_bins):
        raise ValueError("Select one or more valid bbox area bins")
    selected_bins = list(dict.fromkeys(selected_bins))
    background_fov_cm2 = settings.get("background_fov_cm2")
    if isinstance(background_fov_cm2, bool) or not isinstance(background_fov_cm2, (int, float)) or not math.isfinite(background_fov_cm2) or not 1 <= background_fov_cm2 <= 1e9:
        raise ValueError("background_fov_cm2 must be between 1 and 1,000,000,000")
    seed = _int_setting(settings, "seed", 0, 2**32 - 1)
    shadow_direction = _shadow_direction(settings)
    max_overlap = settings.get("max_overlap", 0.25)
    if isinstance(max_overlap, bool) or not isinstance(max_overlap, (int, float)) or not math.isfinite(max_overlap) or not 0 <= max_overlap <= 1:
        raise ValueError("max_overlap must be between 0 and 1")
    existing = settings.get("recipe")
    prior_placements = []
    generation_round = 0
    generation_history = []
    if existing is not None:
        if (not isinstance(existing, dict) or existing.get("version") != 1
                or existing.get("class_ids") != config.CLASS_IDS
                or existing.get("background") != background_id
                or existing.get("background_fov_cm2") != background_fov_cm2
                or not isinstance(existing.get("placements"), list)):
            raise ValueError("Existing recipe does not match the selected scene or background footprint")
        prior_placements = existing["placements"]
        if len(prior_placements) > 80 or any(
            not isinstance(item, dict)
            or any(type(item.get(key)) is not int for key in ("x", "y", "width", "height"))
            or item["width"] <= 0 or item["height"] <= 0
            for item in prior_placements
        ):
            raise ValueError("Existing recipe has invalid placements")
        generation_history = existing.get("generation_history", [])
        if not isinstance(generation_history, list) or len(generation_history) > 1000:
            raise ValueError("Existing recipe has invalid generation history")
        generation_round = existing.get("generation_round", len(generation_history))
        if type(generation_round) is not int or not 0 <= generation_round <= 1000:
            raise ValueError("Existing recipe has invalid generation round")
    if len(prior_placements) + crop_count + weed_count > 80:
        raise ValueError("Requested fill would exceed the scene limit of 80 cutouts")
    eligible = catalog.eligible(batch, include_unvalidated)
    crop_pool = [item for item in eligible if item.label == 1 and area_bin(item.area_cm2) in selected_bins]
    weed_pool = [item for item in eligible if item.label == 2 and area_bin(item.area_cm2) in selected_bins]
    if crop_count and not crop_pool:
        raise ValueError("Selected batch and area bins have no eligible crop cutouts")
    if weed_count and not weed_pool:
        raise ValueError("Selected batch and area bins have no eligible weed cutouts")
    with Image.open(catalog.backgrounds[background_id]) as source:
        background = source.convert("RGB")
    width, height = background.size
    if width > 10000 or height > 10000:
        raise ValueError("Background is too large for this local trial")
    zone_data = settings.get("zones")
    zones = _zone_image(zone_data, (width, height))
    effective_seed = (seed + generation_round * 0x9E3779B9) % (2**32)
    rng = random.Random(effective_seed)
    placements = list(prior_placements)
    boxes = [_visible_box((item["x"], item["y"], item["width"], item["height"]),
                          width, height) for item in prior_placements]
    warnings = []
    invalid_cutouts = set()
    for label, count, pool in ((1, crop_count, crop_pool), (2, weed_count, weed_pool)):
        centers = _allowed_centers(zones, label)
        if count and centers is None:
            warnings.append(f"No allowed centers for class {label}")
            continue
        for _ in range(count):
            placed = False
            for _attempt in range(100):
                if not pool:
                    break
                cutout = rng.choice(pool)
                replay = _sample_fill_augmentation(rng.randrange(2**32))
                quarter_turns = replay["transforms"][2]["params"]["factor"]
                try:
                    cw, ch = _candidate_size(cutout, width * height, background_fov_cm2,
                                             90 * quarter_turns)
                except (OSError, ValueError):
                    invalid_cutouts.add(cutout.id)
                    pool.remove(cutout)
                    continue
                if cw > 100000 or ch > 100000:
                    continue
                cy, cx = centers[rng.randrange(len(centers))]
                x = int(cx) - cw // 2
                y = int(cy) - ch // 2
                box = (x, y, cw, ch)
                visible_box = _visible_box(box, width, height)
                if visible_box[2] == 0 or visible_box[3] == 0:
                    continue
                if any(_overlap_fraction(visible_box, old) > max_overlap for old in boxes):
                    continue
                try:
                    gain = _exposure_gain(cutout, background, box)
                except (OSError, ValueError):
                    invalid_cutouts.add(cutout.id)
                    pool.remove(cutout)
                    continue
                placements.append({
                    "cutout_id": cutout.id, "label": label, "x": x, "y": y,
                    "width": cw, "height": ch, "quarter_turns": quarter_turns,
                    "flip_horizontal": replay["transforms"][0]["applied"],
                    "flip_vertical": replay["transforms"][1]["applied"],
                    "albumentations_replay": replay,
                    "albumentations_version": A.__version__,
                    "exposure_gain": gain,
                    "edge_feather_px": _edge_feather_px(cw, ch),
                    "compositor": _compositor_settings(cutout, background, box, shadow_direction),
                })
                boxes.append(visible_box)
                placed = True
                break
            if not placed:
                warnings.append(f"Could not place all class {label} cutouts under the current area/footprint/zone/overlap limits or because source masks are unusable")
    if invalid_cutouts:
        noun = "cutout" if len(invalid_cutouts) == 1 else "cutouts"
        warnings.append(f"Skipped {len(invalid_cutouts)} {noun} with unusable source images or masks")
    round_record = {
        "round": generation_round, "seed": seed, "effective_seed": effective_seed,
        "batch": batch, "requested": {"crop": crop_count, "weed": weed_count},
        "added": len(placements) - len(prior_placements),
        "area_bins": selected_bins, "max_overlap": max_overlap,
        "zones_sha256": hashlib.sha256((zone_data or "").encode("utf-8")).hexdigest(),
    }
    return {
        **(existing or {}),
        "version": 1, "background": background_id, "batch": batch,
        "seed": seed, "class_ids": config.CLASS_IDS,
        "area_bins": list(dict.fromkeys([*(existing or {}).get("area_bins", []), *selected_bins])),
        "background_fov_cm2": background_fov_cm2,
        "zones": zone_data, "placements": placements,
        "requested": {"crop": sum(item["label"] == 1 for item in placements),
                      "weed": sum(item["label"] == 2 for item in placements)},
        "generation_round": generation_round + 1,
        "generation_history": [*generation_history, round_record],
        "warnings": list(dict.fromkeys(warnings)),
    }


@lru_cache(maxsize=256)
def _source_soil_luma(image_path: Path, mask_path: Path, source_class_id: int) -> float | None:
    """Sample opaque soil around the source plant, with bounded image memory."""
    with Image.open(image_path) as image, Image.open(mask_path) as mask_image:
        if image.size != mask_image.size:
            raise ValueError(f"Cutout and mask dimensions disagree for {image_path}")
        left, top, right, bottom = _masked_bounds(mask_path, source_class_id)
        margin = max(10, round(max(right - left, bottom - top) * 0.25))
        bounds = (max(0, left - margin), max(0, top - margin),
                  min(image.width, right + margin), min(image.height, bottom + margin))
        image_sample = image.convert("RGBA").crop(bounds)
        mask_sample = mask_image.crop(bounds)
        image_sample.thumbnail((512, 512), RESAMPLE.BILINEAR)
        mask_sample = mask_sample.resize(image_sample.size, RESAMPLE.NEAREST)
        pixels = np.asarray(image_sample)
        source_soil = (np.asarray(mask_sample) == 0) & (pixels[:, :, 3] > 127)
    if source_soil.sum() < 32:
        return None
    return float(np.median(pixels[source_soil, :3] @ np.array([0.2126, 0.7152, 0.0722])))


def _exposure_gain(cutout: Cutout, background: Image.Image,
                   box: tuple[int, int, int, int], profile: str = "soil_match_v2") -> float:
    """Estimate a restrained exposure change from source soil and nearby target soil."""
    source_luma = _source_soil_luma(cutout.image, cutout.mask, cutout.source_class_id)
    if source_luma is None or source_luma < 10:
        return 1.0
    x, y, width, height = box
    margin = max(8, min(96, round(max(width, height) * 0.25)))
    left, top = max(0, x - margin), max(0, y - margin)
    right, bottom = min(background.width, x + width + margin), min(background.height, y + height + margin)
    nearby = np.asarray(background.crop((left, top, right, bottom)).convert("RGB"))
    soil_ring = np.ones(nearby.shape[:2], dtype=bool)
    visible_left, visible_top = max(left, x), max(top, y)
    visible_right, visible_bottom = min(right, x + width), min(bottom, y + height)
    soil_ring[visible_top - top:visible_bottom - top,
              visible_left - left:visible_right - left] = False
    if soil_ring.sum() < 32:
        return 1.0
    target_luma = np.median(nearby[soil_ring] @ np.array([0.2126, 0.7152, 0.0722]))
    ratio = float(target_luma / source_luma)
    if profile == "soil_match_v3":
        return round(max(0.72, min(1.35, ratio ** 0.8)), 4)
    return round(1.0 + 0.6 * (min(1.25, max(0.75, ratio)) - 1.0), 4)


@lru_cache(maxsize=256)
def _source_soil_rgb(image_path: Path, mask_path: Path, source_class_id: int) -> tuple[float, float, float] | None:
    """Median source soil color around the cutout, ignoring transparent pixels."""
    with Image.open(image_path) as image, Image.open(mask_path) as mask_image:
        if image.size != mask_image.size:
            raise ValueError(f"Cutout and mask dimensions disagree for {image_path}")
        left, top, right, bottom = _masked_bounds(mask_path, source_class_id)
        margin = max(10, round(max(right - left, bottom - top) * 0.25))
        bounds = (max(0, left - margin), max(0, top - margin),
                  min(image.width, right + margin), min(image.height, bottom + margin))
        sample = image.convert("RGBA").crop(bounds)
        mask = mask_image.crop(bounds)
        sample.thumbnail((512, 512), RESAMPLE.BILINEAR)
        mask = mask.resize(sample.size, RESAMPLE.NEAREST)
        pixels = np.asarray(sample)
        soil = (np.asarray(mask) == 0) & (pixels[:, :, 3] > 127)
    if soil.sum() < 32:
        return None
    return tuple(float(x) for x in np.median(pixels[soil, :3], axis=0))


def _target_soil_rgb(background: Image.Image, box: tuple[int, int, int, int]) -> tuple[float, float, float] | None:
    """Median color in a bounded ring around the target placement."""
    x, y, width, height = box
    margin = max(8, min(96, round(max(width, height) * 0.25)))
    left, top = max(0, x - margin), max(0, y - margin)
    right, bottom = min(background.width, x + width + margin), min(background.height, y + height + margin)
    if right <= left or bottom <= top:
        return None
    nearby = np.asarray(background.crop((left, top, right, bottom)).convert("RGB"))
    soil_ring = np.ones(nearby.shape[:2], dtype=bool)
    visible_left, visible_top = max(left, x), max(top, y)
    visible_right, visible_bottom = min(right, x + width), min(bottom, y + height)
    soil_ring[visible_top - top:visible_bottom - top,
              visible_left - left:visible_right - left] = False
    if soil_ring.sum() < 32:
        return None
    return tuple(float(x) for x in np.median(nearby[soil_ring], axis=0))


def _temperature_gains(cutout: Cutout, background: Image.Image,
                       box: tuple[int, int, int, int]) -> list[float]:
    """A restrained warm/cool shift; never transfer soil color onto foliage."""
    source = _source_soil_rgb(cutout.image, cutout.mask, cutout.source_class_id)
    target = _target_soil_rgb(background, box)
    if source is None or target is None:
        return [1.0, 1.0, 1.0]
    source_warmth = math.log((source[0] + 8) / (source[2] + 8))
    target_warmth = math.log((target[0] + 8) / (target[2] + 8))
    shift = 0.15 * max(-0.5, min(0.5, target_warmth - source_warmth))
    return [round(math.exp(shift), 4), 1.0, round(math.exp(-shift), 4)]


def _detail_ratio(image: Image.Image, valid: np.ndarray) -> float | None:
    """Fraction of local contrast carried by fine detail in valid pixels."""
    if min(image.size) < 16 or valid.shape != (image.height, image.width) or valid.sum() < 128:
        return None
    gray_image = image.convert("L")
    gray = np.asarray(gray_image, dtype=np.float32)
    fine = np.asarray(gray_image.filter(ImageFilter.GaussianBlur(0.75)), dtype=np.float32)
    broad = np.asarray(gray_image.filter(ImageFilter.GaussianBlur(2.0)), dtype=np.float32)
    broad_power = float(np.mean((gray[valid] - broad[valid]) ** 2))
    if broad_power < 4.0:
        return None
    fine_power = float(np.mean((gray[valid] - fine[valid]) ** 2))
    return math.sqrt(fine_power / broad_power)


def _clarity_blur_px(cutout: Cutout, background: Image.Image,
                     box: tuple[int, int, int, int]) -> float:
    """Choose restrained extra blur after measuring source and target at placement scale."""
    x, y, width, height = box
    if min(width, height) < 16:
        return 0.4
    scale = min(1.0, 384 / max(width, height))
    sample_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    with Image.open(cutout.image) as source, Image.open(cutout.mask) as mask:
        bounds = _masked_bounds(cutout.mask, cutout.source_class_id)
        sample = source.crop(bounds).convert("RGB").resize(sample_size, RESAMPLE.BILINEAR)
        plant_pixels = (np.asarray(mask.crop(bounds)) == cutout.source_class_id).astype(np.uint8) * 255
        plant = Image.fromarray(plant_pixels).resize(sample_size, RESAMPLE.NEAREST)
        interior = np.asarray(plant.filter(ImageFilter.MinFilter(5))) > 0
    source_detail = _detail_ratio(sample, interior)
    margin = max(16, min(128, round(max(width, height) * 0.3)))
    left, top = max(0, x - margin), max(0, y - margin)
    right, bottom = min(background.width, x + width + margin), min(background.height, y + height + margin)
    if right <= left or bottom <= top:
        return 0.75
    target = background.crop((left, top, right, bottom)).convert("RGB")
    ring = Image.new("L", target.size, 255)
    ring.paste(0, (max(left, x) - left, max(top, y) - top,
                   min(right, x + width) - left, min(bottom, y + height) - top))
    target_size = (max(1, round(target.width * scale)), max(1, round(target.height * scale)))
    target = target.resize(target_size, RESAMPLE.BILINEAR)
    valid = np.asarray(ring.resize(target_size, RESAMPLE.NEAREST)) > 0
    target_detail = _detail_ratio(target, valid)
    if source_detail is None or target_detail is None:
        return 0.75
    if source_detail <= target_detail:
        return 0.35
    candidates = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0)
    chosen = min(candidates, key=lambda radius: abs(
        (_detail_ratio(sample.filter(ImageFilter.GaussianBlur(radius)), interior)
         or source_detail) - target_detail))
    return round(max(0.35, min(2.5, chosen / scale)), 2)


def _blur_premultiplied(rgba: Image.Image, radius: float) -> Image.Image:
    """Blur plant color and coverage together without creating dark edge halos."""
    pixels = np.asarray(rgba, dtype=np.float32) / 255.0
    alpha = pixels[:, :, 3]
    premultiplied = pixels[:, :, :3] * alpha[:, :, None]
    channels = []
    for index in range(3):
        plane = Image.fromarray(np.uint8(np.clip(premultiplied[:, :, index] * 255, 0, 255)))
        channels.append(np.asarray(plane.filter(ImageFilter.GaussianBlur(radius)), dtype=np.float32) / 255)
    alpha_image = Image.fromarray(np.uint8(np.clip(alpha * 255, 0, 255)))
    blurred_alpha = np.asarray(alpha_image.filter(ImageFilter.GaussianBlur(radius)), dtype=np.float32) / 255
    output = np.zeros_like(pixels)
    output[:, :, 3] = blurred_alpha
    for index, channel in enumerate(channels):
        output[:, :, index] = np.divide(channel, blurred_alpha,
                                        out=np.zeros_like(channel), where=blurred_alpha > 1 / 255)
    return Image.fromarray(np.uint8(np.clip(output * 255, 0, 255)))


def _shadow_direction(settings: dict) -> int:
    angle = settings.get("shadow_direction_degrees", 135)
    if type(angle) is not int or not 0 <= angle <= 359:
        raise ValueError("Shadow direction must be an integer from 0 to 359 degrees")
    return angle


def _edge_feather_px(width: int, height: int) -> float:
    return round(max(0.45, min(1.2, min(width, height) * 0.015)), 2)


def _compositor_settings(cutout: Cutout, background: Image.Image,
                         box: tuple[int, int, int, int], direction: int,
                         profile: str = "soil_match_v2") -> dict:
    """Freeze scene matching and physically scaled shadow settings in a placement."""
    shortest = min(box[2], box[3])
    cast_length = max(1.0, min(14.0, shortest * 0.07))
    angle = math.radians(direction)
    settings = {
        "profile": profile,
        "color_gains_rgb": _temperature_gains(cutout, background, box),
        "edge_erosion_strength": round(max(0.06, min(0.28, shortest * 0.004)), 4),
        "contact_shadow": {
            "opacity": 0.14, "blur_px": round(max(0.8, min(4.0, shortest * 0.025)), 2),
            "offset_xy": [0, 1 if shortest >= 16 else 0],
        },
        "cast_shadow": {
            "opacity": 0.12, "blur_px": round(max(1.0, min(7.0, shortest * 0.04)), 2),
            "offset_xy": [round(math.cos(angle) * cast_length),
                          round(math.sin(angle) * cast_length)],
            "direction_degrees": direction,
        },
    }
    if profile == "soil_match_v3":
        settings["clarity_blur_px"] = _clarity_blur_px(cutout, background, box)
    return settings


def _validate_compositor(value: object) -> dict | None:
    if value is None:
        return None
    if not isinstance(value, dict) or value.get("profile") not in ("soil_match_v2", "soil_match_v3"):
        raise ValueError("Unsupported compositor profile")
    if value["profile"] == "soil_match_v3":
        blur = value.get("clarity_blur_px")
        if type(blur) not in (int, float) or not math.isfinite(blur) or not 0 <= blur <= 2.5:
            raise ValueError("Invalid compositor clarity blur")
    gains = value.get("color_gains_rgb")
    strength = value.get("edge_erosion_strength")
    if (not isinstance(gains, list) or len(gains) != 3
            or any(type(g) not in (int, float) or not math.isfinite(g) or not 0.8 <= g <= 1.2 for g in gains)
            or type(strength) not in (int, float) or not math.isfinite(strength)
            or not 0 <= strength <= 0.5):
        raise ValueError("Invalid compositor color or edge setting")
    for name in ("contact_shadow", "cast_shadow"):
        shadow = value.get(name)
        if not isinstance(shadow, dict):
            raise ValueError("Invalid shadow settings")
        opacity, blur, offset = shadow.get("opacity"), shadow.get("blur_px"), shadow.get("offset_xy")
        if (type(opacity) not in (int, float) or not math.isfinite(opacity) or not 0 <= opacity <= 0.35
                or type(blur) not in (int, float) or not math.isfinite(blur) or not 0 <= blur <= 20
                or not isinstance(offset, list) or len(offset) != 2
                or any(type(v) is not int or not -50 <= v <= 50 for v in offset)):
            raise ValueError("Invalid shadow settings")
    return value


def _multiply_shadow(output: Image.Image, mask: Image.Image, bounds: tuple[int, int, int, int],
                     shadow: dict) -> None:
    """Darken the original texture through a blurred, translated plant silhouette."""
    left, top, right, bottom = bounds
    dx, dy = shadow["offset_xy"]
    blur = shadow["blur_px"]
    pad = math.ceil(blur * 3)
    roi = (max(0, left + min(0, dx) - pad),
           max(0, top + min(0, dy) - pad),
           min(output.width, right + max(0, dx) + pad),
           min(output.height, bottom + max(0, dy) + pad))
    if roi[2] <= roi[0] or roi[3] <= roi[1]:
        return
    layer = Image.new("L", (roi[2] - roi[0], roi[3] - roi[1]))
    layer.paste(mask, (left + dx - roi[0], top + dy - roi[1]))
    if blur:
        layer = layer.filter(ImageFilter.GaussianBlur(radius=blur))
    alpha = np.asarray(layer, dtype=np.float32)[:, :, None] / 255 * shadow["opacity"]
    region = np.asarray(output.crop(roi), dtype=np.float32)
    output.paste(Image.fromarray(np.clip(region * (1 - alpha), 0, 255).astype(np.uint8)), roi)


def stamp_scene(catalog: Catalog, settings: dict) -> dict:
    """Add one selected cutout at a clicked, normalized background position."""
    if not isinstance(settings, dict):
        raise ValueError("Stamp settings must be an object")
    background_id = settings.get("background")
    if background_id not in catalog.backgrounds:
        raise ValueError("Select one of the configured backgrounds")
    batch = settings.get("batch")
    if not isinstance(batch, str) or batch not in catalog.summary()["batches"]:
        raise ValueError("Select a cutout batch")
    include_unvalidated = settings.get("include_unvalidated", True)
    if type(include_unvalidated) is not bool:
        raise ValueError("include_unvalidated must be true or false")
    cutout = catalog.get_cutout(settings.get("cutout_id"))
    if cutout is None or cutout.batch != batch or (not include_unvalidated and not cutout.validated) or area_bin(cutout.area_cm2) is None:
        raise ValueError("Selected cutout is unavailable in this batch")
    background_fov_cm2 = settings.get("background_fov_cm2")
    if isinstance(background_fov_cm2, bool) or not isinstance(background_fov_cm2, (int, float)) or not math.isfinite(background_fov_cm2) or not 1 <= background_fov_cm2 <= 1e9:
        raise ValueError("background_fov_cm2 must be between 1 and 1,000,000,000")
    center_x, center_y = settings.get("center_x"), settings.get("center_y")
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1 for value in (center_x, center_y)):
        raise ValueError("Click coordinates must be normalized from 0 to 1")
    degrees = settings.get("rotation_degrees", 0)
    flip = settings.get("flip_horizontal", False)
    shadow_direction = _shadow_direction(settings)
    if type(degrees) is not int or not 0 <= degrees <= 359 or type(flip) is not bool:
        raise ValueError("Invalid stamp rotation or flip")
    recipe = settings.get("recipe")
    if recipe is None:
        recipe = {"version": 1, "background": background_id, "batch": batch,
                  "seed": 0, "class_ids": config.CLASS_IDS,
                  "area_bins": [], "background_fov_cm2": background_fov_cm2,
                  "zones": None, "placements": [], "requested": {"crop": 0, "weed": 0},
                  "warnings": []}
    elif (not isinstance(recipe, dict) or recipe.get("version") != 1
          or recipe.get("class_ids") != config.CLASS_IDS
          or recipe.get("background") != background_id
          or (recipe.get("background_fov_cm2") is not None
              and recipe["background_fov_cm2"] != background_fov_cm2)
          or not isinstance(recipe.get("placements"), list)):
        raise ValueError("Existing recipe does not match the selected scene or background footprint")
    if len(recipe["placements"]) >= 80:
        raise ValueError("The scene already has 80 cutouts")
    with Image.open(catalog.backgrounds[background_id]) as source:
        background = source.convert("RGB")
    if background.width > 10000 or background.height > 10000:
        raise ValueError("Background is too large for this local trial")
    width, height = _candidate_size(cutout, background.width * background.height,
                                    background_fov_cm2, degrees)
    x = round(center_x * background.width) - width // 2
    y = round(center_y * background.height) - height // 2
    gain = _exposure_gain(cutout, background, (x, y, width, height))
    placement = {"cutout_id": cutout.id, "label": cutout.label, "x": x, "y": y,
                 "width": width, "height": height, "rotation_degrees": degrees,
                 "flip_horizontal": flip, "exposure_gain": gain,
                 "edge_feather_px": _edge_feather_px(width, height),
                 "compositor": _compositor_settings(cutout, background,
                                                     (x, y, width, height), shadow_direction)}
    updated = {**recipe, "batch": batch,
               "placements": [*recipe["placements"], placement],
               "background_fov_cm2": background_fov_cm2}
    updated["area_bins"] = list(dict.fromkeys([*recipe.get("area_bins", []), area_bin(cutout.area_cm2)]))
    updated["requested"] = {"crop": sum(p["label"] == 1 for p in updated["placements"]),
                            "weed": sum(p["label"] == 2 for p in updated["placements"])}
    return updated


def render_scene(catalog: Catalog, recipe: dict) -> tuple[Image.Image, Image.Image, Image.Image, Image.Image, dict]:
    if isinstance(recipe, dict) and recipe.get("kind") == "resolved_scene":
        from .recipe_contract import verify_resolved_scene
        verify_resolved_scene(catalog, recipe)
        recipe = {"version": 1, "background": recipe["background"],
                  "class_ids": recipe["class_ids"], "placements": recipe["placements"],
                  "catalog_version": recipe.get("catalog_version"), "warnings": []}
    if not isinstance(recipe, dict) or recipe.get("version") != 1 or recipe.get("class_ids") != config.CLASS_IDS:
        raise ValueError("Unsupported recipe version or class mapping")
    background_id = recipe.get("background")
    if background_id not in catalog.backgrounds:
        raise ValueError("Unknown background")
    with Image.open(catalog.backgrounds[background_id]) as source:
        output = source.convert("RGB")
    width, height = output.size
    semantic = np.zeros((height, width), dtype=np.uint8)
    instances = np.zeros((height, width), dtype=np.uint16)
    placements = recipe.get("placements")
    if not isinstance(placements, list) or len(placements) > 80:
        raise ValueError("Invalid placement list")
    for index, placement in enumerate(placements, 1):
        if not isinstance(placement, dict):
            raise ValueError("Invalid placement")
        cutout = (catalog.prepared_for_version(recipe["catalog_version"]).cutout(
            placement.get("cutout_id")) if recipe.get("catalog_version")
            else catalog.get_cutout(placement.get("cutout_id")))
        if cutout is None or cutout.label != placement.get("label"):
            raise ValueError("Unknown cutout or class mismatch")
        x, y, cw, ch = (placement.get(key) for key in ("x", "y", "width", "height"))
        if "rotation_degrees" in placement:
            degrees = placement["rotation_degrees"]
            valid_rotation = type(degrees) is int and 0 <= degrees <= 359
        else:
            turns = placement.get("quarter_turns")
            valid_rotation = type(turns) is int and turns in range(4)
            degrees = 90 * turns if valid_rotation else None
        flip = placement.get("flip_horizontal")
        replay = _validated_fill_replay(placement.get("albumentations_replay"))
        if replay is not None and placement.get("albumentations_version") != A.__version__:
            raise ValueError("Albumentations version differs from the saved recipe")
        gain = placement.get("exposure_gain", 1.0)
        feather = placement.get("edge_feather_px", 0.0)
        compositor = _validate_compositor(placement.get("compositor"))
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) for value in (gain, feather)) or not 0.5 <= gain <= 1.5 or not 0 <= feather <= 3:
            raise ValueError("Invalid exposure or edge feather setting")
        if any(type(v) is not int for v in (x, y, cw, ch)) or type(flip) is not bool:
            raise ValueError("Placement coordinates and transforms must be explicit")
        if cw <= 0 or ch <= 0 or cw > 100000 or ch > 100000 or not valid_rotation:
            raise ValueError("Invalid placement size or rotation")
        visible_left, visible_top = max(0, x), max(0, y)
        visible_right, visible_bottom = min(width, x + cw), min(height, y + ch)
        if visible_right <= visible_left or visible_bottom <= visible_top:
            raise ValueError("Placement has no visible pixels on the background")
        with Image.open(cutout.image) as image, Image.open(cutout.mask) as source_mask:
            if source_mask.size != image.size:
                raise ValueError(f"Cutout and mask dimensions disagree for {cutout.id}")
            bounds = _masked_bounds(cutout.mask, cutout.source_class_id)
            plant = np.asarray(source_mask.crop(bounds)) == cutout.source_class_id
            pixels = np.asarray(image.crop(bounds).convert("RGBA")).copy()
            pixels[~plant, :3] = 0
            pixels[:, :, 3] = plant.astype(np.uint8) * 255
            color_seed = placement.get("color_augmentation_seed")
            if color_seed is not None:
                if type(color_seed) is not int or not 0 <= color_seed < 2**32:
                    raise ValueError("Invalid color augmentation seed")
                if placement.get("albumentations_version") != A.__version__:
                    raise ValueError("Albumentations version differs from the resolved scene")
                color_replay = placement.get("color_augmentation_replay")
                if color_replay != _sample_color_augmentation(color_seed):
                    raise ValueError("Invalid color augmentation replay")
                pixels[:, :, :3] = A.ReplayCompose.replay(
                    color_replay, image=pixels[:, :, :3])["image"]
                pixels[~plant, :3] = 0
            if gain != 1.0 or compositor is not None:
                channel_gains = (compositor["color_gains_rgb"] if compositor else [1, 1, 1])
                pixels[:, :, :3] = np.clip(pixels[:, :, :3].astype(np.float32)
                                            * gain * np.asarray(channel_gains), 0, 255).astype(np.uint8)
            if replay is not None:
                if (flip != replay["transforms"][0]["applied"]
                        or placement.get("flip_vertical") != replay["transforms"][1]["applied"]
                        or degrees != 90 * replay["transforms"][2]["params"]["factor"]):
                    raise ValueError("Placement transforms disagree with Albumentations replay")
                transformed = A.ReplayCompose.replay(replay, image=pixels,
                                                     mask=plant.astype(np.uint8))
                rgba = Image.fromarray(transformed["image"])
                hard_mask = Image.fromarray(transformed["mask"] * 255)
            else:
                rgba = Image.fromarray(pixels)
                hard_mask = Image.fromarray(plant.astype(np.uint8) * 255)
                if flip:
                    rgba = ImageOps.mirror(rgba)
                    hard_mask = ImageOps.mirror(hard_mask)
                if degrees:
                    rgba = rgba.rotate(degrees, resample=RESAMPLE.BICUBIC, expand=True)
                    hard_mask = hard_mask.rotate(degrees, resample=RESAMPLE.NEAREST, expand=True)
            source_box = (
                (visible_left - x) * rgba.width / cw,
                (visible_top - y) * rgba.height / ch,
                (visible_right - x) * rgba.width / cw,
                (visible_bottom - y) * rgba.height / ch,
            )
            visible_size = (visible_right - visible_left, visible_bottom - visible_top)
            rgba = rgba.resize(visible_size, RESAMPLE.BILINEAR, box=source_box)
            hard_mask = hard_mask.resize(visible_size, RESAMPLE.NEAREST, box=source_box)
            resized_alpha = np.asarray(rgba.getchannel("A")).copy()
            visible = np.asarray(hard_mask) > 0
            if feather:
                softened = np.asarray(Image.fromarray(visible.astype(np.uint8) * 255).filter(
                    ImageFilter.GaussianBlur(radius=feather)))
                resized_alpha = np.minimum(resized_alpha, softened)
            if compositor is not None and min(visible_size) >= 3:
                eroded = np.asarray(hard_mask.filter(ImageFilter.MinFilter(3)),
                                    dtype=np.float32)
                strength = compositor["edge_erosion_strength"]
                resized_alpha = np.clip(resized_alpha * (1 - strength) +
                                        np.minimum(resized_alpha, eroded) * strength,
                                        0, 255).astype(np.uint8)
            resized_alpha[~visible] = 0
            rgba.putalpha(Image.fromarray(resized_alpha))
            if compositor is not None and compositor["profile"] == "soil_match_v3":
                rgba = _blur_premultiplied(rgba, compositor["clarity_blur_px"])
        if compositor is not None:
            shadow_bounds = (visible_left, visible_top, visible_right, visible_bottom)
            for shadow_name in ("cast_shadow", "contact_shadow"):
                _multiply_shadow(output, hard_mask, shadow_bounds, compositor[shadow_name])
        output.paste(rgba, (visible_left, visible_top), rgba)
        region = semantic[visible_top:visible_bottom, visible_left:visible_right]
        region[visible] = cutout.label
        instance_region = instances[visible_top:visible_bottom, visible_left:visible_right]
        instance_region[visible] = index
    overlay = np.asarray(output).copy()
    for label, color in ((1, (0, 220, 70)), (2, (255, 60, 40))):
        selected = semantic == label
        overlay[selected] = (0.55 * overlay[selected] + 0.45 * np.array(color)).astype(np.uint8)
    stats = {"crop_pixels": int((semantic == 1).sum()), "weed_pixels": int((semantic == 2).sum()),
             "crop_instances": sum(p["label"] == 1 for p in placements),
             "weed_instances": sum(p["label"] == 2 for p in placements),
             "warnings": recipe.get("warnings", [])}
    return output, Image.fromarray(semantic), Image.fromarray(instances), Image.fromarray(overlay), stats


def preview_data(image: Image.Image, max_side: int = 1024) -> str:
    small = image.copy()
    small.thumbnail((max_side, max_side), RESAMPLE.BILINEAR)
    stream = io.BytesIO()
    small.convert("RGB").save(stream, format="JPEG", quality=86)
    return "data:image/jpeg;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def save_scene(catalog: Catalog, recipe: dict, output_root: Path = config.OUTPUT_ROOT) -> tuple[Path, dict]:
    image, mask, instances, overlay, stats = render_scene(catalog, recipe)
    serialized = json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode("utf-8")
    scene_id = hashlib.sha256(serialized).hexdigest()[:20]
    output_root.mkdir(parents=True, exist_ok=True)
    target = output_root / scene_id
    if target.is_dir():
        return target, stats
    temporary = Path(tempfile.mkdtemp(prefix=".scene-", dir=output_root))
    try:
        image.save(temporary / "image.png")
        mask.save(temporary / "semantic_mask.png")
        instances.save(temporary / "instance_mask.png")
        overlay.save(temporary / "overlay.png")
        record_name = "resolved_scene.json" if recipe.get("kind") == "resolved_scene" else "recipe.json"
        (temporary / record_name).write_text(json.dumps(recipe, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        manifest = {
            "scene_id": scene_id, "image": "image.png", "semantic_mask": "semantic_mask.png",
            "instance_mask": "instance_mask.png", "overlay": "overlay.png",
            "class_ids": config.CLASS_IDS, "stats": stats,
        }
        manifest["resolved_scene" if record_name == "resolved_scene.json" else "recipe"] = record_name
        (temporary / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return target, stats
