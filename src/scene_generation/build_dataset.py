"""Build source-disjoint soybean scene datasets from saved v2 recipes.

Run ``python -m src.scene_generation.build_dataset --plan dataset_plan.yaml``.
The source database and recipe files are read-only; all derived state is saved
under the plan's output directory.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from . import config
from .catalog import Catalog, Cutout, area_bin
from .engine import save_scene
from .recipe_contract import (build_catalog_snapshot, build_prepared_snapshot, resolve_recipe,
                              save_catalog_snapshot, snapshot_pool, validate_recipe)


SPLITS = ("train", "val", "test")
SOURCE_FIELDS = ("batch_id", "source_image_id", "cutout_id", "species", "label", "validated", "split")
BACKGROUND_FIELDS = ("background_id", "path", "sha256", "split")
SCENE_FIELDS = ("split", "scene_id", "image", "mask", "recipe_id", "recipe_revision",
                "effective_recipe",
                "recipe_sha256", "catalog_snapshot_id", "background_id", "background_sha256",
                "seed", "sample_index", "placement_fallback", "crop_instances", "weed_instances", "crop_pixels",
                "weed_pixels", "source_groups")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_csv(path: Path, fields: tuple[str, ...], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _check_saved_csv(path: Path, fields: tuple[str, ...], rows: list[dict]) -> None:
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != fields or list(reader) != [
            {key: str(row[key]) for key in fields} for row in rows
        ]:
            raise ValueError(f"Cannot resume: saved assignments differ from current inputs: {path}")


def _existing_scene(output_root: Path, resolved: dict) -> tuple[Path, dict] | None:
    serialized = json.dumps(resolved, sort_keys=True, separators=(",", ":")).encode("utf-8")
    scene_id = hashlib.sha256(serialized).hexdigest()[:20]
    target = output_root / scene_id
    if not target.exists():
        return None
    required = ("image.png", "semantic_mask.png", "instance_mask.png", "overlay.png",
                "resolved_scene.json", "manifest.json")
    if not target.is_dir() or any(not (target / name).is_file() for name in required):
        raise ValueError(f"Cannot resume: incomplete existing scene: {target}")
    if json.loads((target / "resolved_scene.json").read_text(encoding="utf-8")) != resolved:
        raise ValueError(f"Cannot resume: existing scene differs: {target}")
    manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("scene_id") != scene_id or not isinstance(manifest.get("stats"), dict):
        raise ValueError(f"Cannot resume: invalid scene manifest: {target}")
    return target, manifest["stats"]


def _resolve_with_retries(catalog: Catalog, effective: dict, snapshot: dict,
                          seed: int, sample_index: int) -> tuple[dict, int, str]:
    """Keep the original recipe when possible; record any overlap fallback."""
    failure = None
    adjustments: dict[str, float] = {}
    for limit in (None, 0.75, 0.9, 1.0):
        if limit is not None:
            match = re.fullmatch(r"Could not place ([A-Za-z0-9_-]+) member [0-9]+ within 100 attempts", str(failure))
            if match is None:
                raise failure
            rule_id = match.group(1)
            rule = next((item for item in [*effective["slots"], *effective["zone_groups"]]
                         if item["id"] == rule_id), None)
            if rule is None:
                raise failure
            if rule["max_bbox_overlap"] < limit:
                rule["max_bbox_overlap"] = limit
                adjustments[rule_id] = limit
        for attempt in range(32 if limit is None else 8):
            attempt_seed = (seed + attempt) % (2**64)
            try:
                resolved = resolve_recipe(catalog, effective, snapshot, attempt_seed, sample_index)
                fallback = ",".join(f"{key}:{value:g}" for key, value in sorted(adjustments.items()))
                return resolved, attempt_seed, fallback
            except ValueError as exc:
                if not re.fullmatch(r"Could not place [A-Za-z0-9_-]+ member [0-9]+ within 100 attempts", str(exc)):
                    raise
                failure = exc
    raise ValueError(f"Placement failed after seed and overlap retries: {failure}") from failure


def _load_plan(path: Path) -> dict:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or set(raw) - {"dataset_id", "output_dir", "seed", "split_fractions",
                                             "weed_species", "recipes", "reuse_splits_from",
                                             "min_source_groups_per_rule", "background_ids"}:
        raise ValueError("Invalid dataset plan fields")
    dataset_id = raw.get("dataset_id")
    if not isinstance(dataset_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", dataset_id):
        raise ValueError("dataset_id must contain only letters, digits, hyphens, or underscores")
    if not isinstance(raw.get("output_dir"), str) or not raw["output_dir"]:
        raise ValueError("output_dir must be a path")
    seed = raw.get("seed")
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("seed must be a 64-bit unsigned integer")
    entries = raw.get("recipes")
    if not isinstance(entries, list) or not entries:
        raise ValueError("recipes must be a nonempty list")
    recipes = []
    paths = set()
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) - {"path", *SPLITS} or not isinstance(entry.get("path"), str):
            raise ValueError("Each recipe needs a path and optional train/val/test counts")
        recipe_path = Path(entry["path"]).expanduser()
        if not recipe_path.is_absolute():
            recipe_path = path.parent / recipe_path
        recipe_path = recipe_path.resolve()
        if recipe_path in paths:
            raise ValueError(f"Recipe appears twice: {recipe_path}")
        paths.add(recipe_path)
        recipe = validate_recipe(json.loads(recipe_path.read_text(encoding="utf-8")))
        counts = {split: entry.get(split, 0) for split in SPLITS}
        if any(type(count) is not int or count < 0 for count in counts.values()) or not any(counts.values()):
            raise ValueError(f"Invalid scene counts for {recipe_path}")
        recipes.append({"path": recipe_path, "recipe": recipe, "counts": counts})
    ids = [entry["recipe"]["recipe_id"] for entry in recipes]
    if len(ids) != len(set(ids)):
        raise ValueError("recipe_id values must be unique within a dataset")
    active = tuple(split for split in SPLITS if any(entry["counts"][split] for entry in recipes))
    fractions = raw.get("split_fractions", {"train": 0.7, "val": 0.15, "test": 0.15})
    if not isinstance(fractions, dict) or set(fractions) != set(SPLITS) or any(
        type(fractions[s]) not in (int, float) or not math.isfinite(fractions[s]) or fractions[s] < 0
        for s in SPLITS
    ) or any(fractions[s] <= 0 for s in active):
        raise ValueError("split_fractions must give every active split a positive finite weight")
    minimum_sources = raw.get("min_source_groups_per_rule", 2)
    if type(minimum_sources) is not int or minimum_sources < 1:
        raise ValueError("min_source_groups_per_rule must be a positive integer")
    background_ids = raw.get("background_ids")
    if background_ids is not None and (not isinstance(background_ids, list) or not background_ids
            or any(not isinstance(name, str) or not name for name in background_ids)
            or len(set(background_ids)) != len(background_ids)):
        raise ValueError("background_ids must contain distinct, nonempty background IDs")
    species = raw.get("weed_species")
    if species is not None and (not isinstance(species, list) or not species or any(
        not isinstance(item, str) or not item.strip() for item in species
    )):
        raise ValueError("weed_species must be a nonempty list of names when set")
    output = Path(raw["output_dir"]).expanduser()
    if not output.is_absolute():
        output = path.parent / output
    reuse = raw.get("reuse_splits_from")
    if reuse is not None and (not isinstance(reuse, str) or not reuse):
        raise ValueError("reuse_splits_from must be a directory path")
    reuse_path = None if reuse is None else Path(reuse).expanduser()
    if reuse_path is not None and not reuse_path.is_absolute():
        reuse_path = path.parent / reuse_path
    return {"dataset_id": dataset_id, "output": output.resolve(), "seed": seed,
            "reuse_splits_from": None if reuse_path is None else reuse_path.resolve(),
            "fractions": {s: float(fractions[s]) for s in active}, "active": active,
            "weed_species": None if species is None else {name.strip().casefold() for name in species},
            "background_ids": None if background_ids is None else tuple(background_ids),
            "minimum_sources": minimum_sources,
            "recipes": recipes, "plan_path": path.resolve()}


def _matches(cutout: Cutout, rule: dict, weed_species: set[str] | None) -> bool:
    selector = rule["selector"]
    return (cutout.label == config.CLASS_IDS[rule["class"]]
            and ("batches" not in selector or cutout.batch in selector["batches"])
            and cutout.source_image_id is not None
            and area_bin(cutout.area_cm2) is not None
            and (cutout.label != 2 or weed_species is None or cutout.species in weed_species)
            and (not selector["species"] or cutout.species in selector["species"])
            and selector["bbox_area_cm2"][0] <= cutout.area_cm2 < selector["bbox_area_cm2"][1]
            and (not selector["validated_only"] or cutout.validated)
            and (rule.get("pinned_cutout_id") is None or cutout.id == rule["pinned_cutout_id"]))


def _eligible_pools(catalog: Catalog, plan: dict) -> tuple[dict, dict[str, Cutout]]:
    batches = sorted({batch for entry in plan["recipes"] for rule in
                      [*entry["recipe"]["slots"], *entry["recipe"]["zone_groups"]]
                      for batch in rule["selector"].get("batches", [])})
    legacy_cutouts = {item.id: item for batch in batches for item in catalog.eligible(batch)}
    prepared_cutouts = {}
    if any(entry["recipe"]["schema_version"] == 3 for entry in plan["recipes"]):
        if catalog.prepared is None:
            raise ValueError("Prepare the cutout catalog before building version 3 recipes")
        prepared_cutouts = {row["id"]: catalog.prepared.cutout(row["id"])
                            for row in catalog.prepared.rows}
    cutouts = {**legacy_cutouts, **prepared_cutouts}
    pools = {}
    for entry in plan["recipes"]:
        recipe = entry["recipe"]
        for rule in [*recipe["slots"], *recipe["zone_groups"]]:
            if "count" in rule and rule["count"][1] == 0:
                continue
            key = (recipe["recipe_id"], rule["id"])
            candidates = (prepared_cutouts if recipe["schema_version"] == 3
                          else legacy_cutouts)
            pools[key] = {item.id for item in candidates.values()
                          if _matches(item, rule, plan["weed_species"])}
            if not pools[key]:
                raise ValueError(f"No eligible DB cutouts for {key}; check its selector and weed_species")
    used = {id: cutouts[id] for pool in pools.values() for id in pool}
    if not used:
        raise ValueError("No eligible cutouts; recipes with no placements are not supported by this wrapper")
    return pools, used


def _group_assignments(groups: dict[str, list[str]], fractions: dict[str, float], seed: int) -> dict[str, str]:
    """Randomize whole source groups, giving each split coverage within large batches."""
    active = tuple(fractions)
    rng = random.Random(seed)
    assignment = {}
    weight_sum = sum(fractions.values())
    for batch, source_ids in sorted(groups.items()):
        shuffled = sorted(source_ids)
        rng.shuffle(shuffled)
        n = len(shuffled)
        base = {split: int(n >= len(active)) for split in active}
        remaining = n - sum(base.values())
        raw = {split: remaining * fractions[split] / weight_sum for split in active}
        counts = {split: base[split] + math.floor(raw[split]) for split in active}
        extra = n - sum(counts.values())
        for split in sorted(active, key=lambda s: (-(raw[s] - math.floor(raw[s])), active.index(s)))[:extra]:
            counts[split] += 1
        cursor = 0
        for split in active:
            for source_id in shuffled[cursor:cursor + counts[split]]:
                assignment[f"{batch}/{source_id}"] = split
            cursor += counts[split]
    return assignment


def _pool_issues(plan: dict, pools: dict, used: dict[str, Cutout], assignments: dict[str, str]) -> list[str]:
    issues = []
    for entry in plan["recipes"]:
        recipe = entry["recipe"]
        for split, scene_count in entry["counts"].items():
            if not scene_count:
                continue
            for rule in [*recipe["slots"], *recipe["zone_groups"]]:
                maximum = 1 if "anchor_xy" in rule else rule["count"][1]
                if maximum == 0:
                    continue
                key = (recipe["recipe_id"], rule["id"])
                selected = [used[id] for id in pools[key] if
                            assignments[f"{used[id].batch}/{used[id].source_image_id}"] == split]
                minimum_cutouts = math.ceil(maximum / recipe["max_cutout_uses_per_image"])
                source_count = len({(item.batch, item.source_image_id) for item in selected})
                if len(selected) < minimum_cutouts or source_count < plan["minimum_sources"]:
                    issues.append(f"{recipe['recipe_id']}/{split}/{rule['id']}: "
                                  f"{len(selected)} cutouts (need {minimum_cutouts}), "
                                  f"{source_count} source images (need {plan['minimum_sources']})")
    return issues


def _assign_sources(plan: dict, pools: dict, used: dict[str, Cutout]) -> dict[str, str]:
    groups = defaultdict(set)
    for item in used.values():
        groups[item.batch].add(item.source_image_id)
    best = []
    for attempt in range(512):
        assignments = _group_assignments(groups, plan["fractions"], plan["seed"] + attempt)
        issues = _pool_issues(plan, pools, used, assignments)
        if not issues:
            return assignments
        if not best or len(issues) < len(best):
            best = issues
    raise ValueError("Cannot create source-disjoint pools for every recipe/split. "
                     "Reduce requested splits, widen recipe selectors, or add source images. "
                     "Examples: " + "; ".join(best[:8]))


def _assign_backgrounds(catalog: Catalog, plan: dict) -> tuple[dict[str, str], dict[str, str]]:
    selected = plan["background_ids"]
    if selected is None:
        selected = tuple(catalog.backgrounds)
    missing = sorted(set(selected) - catalog.backgrounds.keys())
    if missing:
        raise ValueError(f"Selected backgrounds are unavailable: {missing[:5]}")
    if not selected:
        raise ValueError("No available backgrounds")
    hashes = {name: _sha256(catalog.backgrounds[name]) for name in sorted(selected)}
    groups = defaultdict(list)
    for name, digest in hashes.items():
        groups[digest].append(name)
    if len(groups) < len(plan["active"]):
        raise ValueError("Too few distinct backgrounds for the requested splits")
    rng = random.Random(plan["seed"] ^ 0xBACC600D)
    shuffled = sorted(groups)
    rng.shuffle(shuffled)
    assignments = {}
    for index, digest in enumerate(shuffled):
        if index < len(plan["active"]):
            split = plan["active"][index]
        else:
            split = rng.choices(list(plan["fractions"]), weights=list(plan["fractions"].values()))[0]
        for name in groups[digest]:
            assignments[name] = split
    return assignments, hashes


def _reuse_assignments(plan: dict, catalog: Catalog, used: dict[str, Cutout]) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """Reuse a prior dataset's frozen group splits without accepting new assets silently."""
    previous = plan["reuse_splits_from"]
    source_path = previous / "cutout_assignments.csv"
    background_path = previous / "background_assignments.csv"
    source_groups = {}
    with source_path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = f"{row['batch_id']}/{row['source_image_id']}"
            split = row["split"]
            if split not in SPLITS or (key in source_groups and source_groups[key] != split):
                raise ValueError(f"Invalid reused source assignment: {key}")
            source_groups[key] = split
    needed = {f"{item.batch}/{item.source_image_id}" for item in used.values()}
    missing = sorted(needed - source_groups.keys())
    if missing:
        raise ValueError(f"New source groups are absent from reused assignments: {missing[:5]}")
    sources = {key: source_groups[key] for key in needed}
    backgrounds, hashes = {}, {}
    selected = None if plan["background_ids"] is None else set(plan["background_ids"])
    previous_names = set()
    with background_path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            name, split, digest = row["background_id"], row["split"], row["sha256"]
            if name in previous_names or split not in SPLITS:
                raise ValueError(f"Invalid reused background assignment: {name}")
            previous_names.add(name)
            if selected is not None and name not in selected:
                continue
            if name not in catalog.backgrounds:
                raise ValueError(f"Reused background is unavailable: {name}")
            if _sha256(catalog.backgrounds[name]) != digest:
                raise ValueError(f"Reused background changed: {name}")
            backgrounds[name], hashes[name] = split, digest
    if selected is not None and selected - backgrounds.keys():
        raise ValueError(f"Selected backgrounds are absent from reused assignments: {sorted(selected - backgrounds.keys())[:5]}")
    if any(split not in backgrounds.values() for split in plan["active"]):
        raise ValueError("Reused background assignments omit an active split")
    return sources, backgrounds, hashes


def _preflight(plan: dict, catalog: Catalog, pools: dict, used: dict[str, Cutout],
               sources: dict[str, str], backgrounds: dict[str, str]) -> list[dict]:
    prepared = []
    for entry in plan["recipes"]:
        recipe = entry["recipe"]
        batches = sorted({batch for rule in [*recipe["slots"], *recipe["zone_groups"]]
                          for batch in rule["selector"].get("batches", [])})
        for split, count in entry["counts"].items():
            if not count:
                continue
            ids = {id for rule in [*recipe["slots"], *recipe["zone_groups"]]
                   for id in pools.get((recipe["recipe_id"], rule["id"]), set())
                   if sources[f"{used[id].batch}/{used[id].source_image_id}"] == split}
            if not ids:
                raise ValueError(f"No cutouts for {recipe['recipe_id']}/{split}")
            if not any(value == split for value in backgrounds.values()):
                raise ValueError(f"No backgrounds for {split}")
            snapshot = (build_prepared_snapshot(catalog, ids) if recipe["schema_version"] == 3
                        else build_catalog_snapshot(catalog, batches, ids))
            for rule in [*recipe["slots"], *recipe["zone_groups"]]:
                maximum = 1 if "anchor_xy" in rule else rule["count"][1]
                if maximum and not snapshot_pool(catalog, snapshot, rule):
                    raise ValueError(f"No valid snapshotted cutouts for {recipe['recipe_id']}/{split}/{rule['id']}")
            prepared.append({**entry, "split": split, "count": count, "snapshot": snapshot})
    return prepared


def build_dataset(plan_path: Path, *, check_only: bool = False, resume: bool = False,
                  catalog: Catalog | None = None) -> dict:
    plan = _load_plan(plan_path)
    output = plan["output"]
    if resume and check_only:
        raise ValueError("--resume cannot be combined with --check")
    if not check_only:
        if resume:
            if not output.is_dir() or (output / "COMPLETE").exists():
                raise ValueError(f"Cannot resume: output is absent or complete: {output}")
            if (output / "plan.yaml").read_bytes() != plan["plan_path"].read_bytes():
                raise ValueError("Cannot resume: saved plan differs from current plan")
        elif output.exists():
            raise FileExistsError(f"Refusing to overwrite dataset directory: {output}")
    catalog = catalog or Catalog()
    pools, used = _eligible_pools(catalog, plan)
    if plan["reuse_splits_from"] is None:
        sources = _assign_sources(plan, pools, used)
        backgrounds, hashes = _assign_backgrounds(catalog, plan)
    else:
        sources, backgrounds, hashes = _reuse_assignments(plan, catalog, used)
        issues = _pool_issues(plan, pools, used, sources)
        if issues:
            raise ValueError("Reused source splits cannot fill recipe rules: " + "; ".join(issues[:8]))
    prepared = _preflight(plan, catalog, pools, used, sources, backgrounds)
    recipe_pools = []
    for task in prepared:
        recipe, split, snapshot = task["recipe"], task["split"], task["snapshot"]
        rule_counts = {}
        for rule in [*recipe["slots"], *recipe["zone_groups"]]:
            ids = pools.get((recipe["recipe_id"], rule["id"]), set()) & set(
                snapshot["records"] if snapshot["schema_version"] == 1 else snapshot["allowed_ids"])
            rule_counts[rule["id"]] = {
                "cutouts": len(ids),
                "source_images": len({(used[id].batch, used[id].source_image_id) for id in ids}),
            }
        recipe_pools.append({"recipe_id": recipe["recipe_id"], "split": split,
                             "scenes": task["count"], "rules": rule_counts})
    summary = {"dataset_id": plan["dataset_id"],
               "planned_scenes": {split: sum(entry["counts"][split] for entry in plan["recipes"])
                                  for split in SPLITS},
               "source_groups": dict(Counter(sources.values())),
               "backgrounds": dict(Counter(backgrounds.values())),
               "eligible_cutouts": dict(Counter(sources[f"{item.batch}/{item.source_image_id}"]
                                                for item in used.values())),
               "recipe_pools": recipe_pools,
               "min_source_groups_per_rule": plan["minimum_sources"]}
    if check_only:
        return summary
    if not resume:
        output.mkdir(parents=True)
        (output / "plan.yaml").write_bytes(plan["plan_path"].read_bytes())
    summary["plan_sha256"] = _sha256(plan["plan_path"])
    summary["cutout_database"] = str(catalog.db_path) if catalog.db_path is not None else None
    source_rows = [
        {"batch_id": item.batch, "source_image_id": item.source_image_id,
         "cutout_id": item.id, "species": item.species, "label": item.label,
         "validated": item.validated,
         "split": sources[f"{item.batch}/{item.source_image_id}"]}
        for item in sorted(used.values(), key=lambda x: x.id)
    ]
    background_rows = [
        {"background_id": name, "path": str(catalog.backgrounds[name]),
         "sha256": hashes[name], "split": backgrounds[name]}
        for name in sorted(backgrounds)
    ]
    if resume:
        _check_saved_csv(output / "cutout_assignments.csv", SOURCE_FIELDS, source_rows)
        _check_saved_csv(output / "background_assignments.csv", BACKGROUND_FIELDS, background_rows)
    else:
        _write_csv(output / "cutout_assignments.csv", SOURCE_FIELDS, source_rows)
        _write_csv(output / "background_assignments.csv", BACKGROUND_FIELDS, background_rows)
    rows = []
    for task in prepared:
        recipe, split, snapshot = task["recipe"], task["split"], task["snapshot"]
        save_catalog_snapshot(snapshot, output / "snapshots")
        options = sorted(name for name, assigned in backgrounds.items() if assigned == split)
        rng = random.Random(int.from_bytes(hashlib.sha256(
            f"{plan['seed']}:{recipe['recipe_id']}:{split}:backgrounds".encode()).digest()[:8], "big"))
        for sample_index in range(task["count"]):
            effective = copy.deepcopy(recipe)
            effective["background"]["id"] = rng.choice(options)
            resolved, scene_seed, fallback = _resolve_with_retries(
                catalog, effective, snapshot, plan["seed"], sample_index)
            effective_path = output / "effective_recipes" / f"{resolved['recipe_sha256']}.json"
            if not effective_path.exists():
                effective_path.parent.mkdir(exist_ok=True)
                effective_path.write_text(json.dumps(effective, sort_keys=True, indent=2) + "\n",
                                          encoding="utf-8")
            for placement in resolved["placements"]:
                source = placement["source"]
                group = f"{source['batch']}/{source['source_image_id']}"
                if sources[group] != split:
                    raise AssertionError(f"Cross-split cutout in resolved scene: {group}")
            if backgrounds[resolved["background"]] != split:
                raise AssertionError("Cross-split background in resolved scene")
            scene_root = output / "scenes" / split
            existing = _existing_scene(scene_root, resolved) if resume else None
            scene_dir, stats = existing if existing is not None else save_scene(
                catalog, resolved, output_root=scene_root)
            groups = sorted({f"{p['source']['batch']}/{p['source']['source_image_id']}"
                             for p in resolved["placements"]})
            rows.append({"split": split, "scene_id": scene_dir.name,
                         "image": str(scene_dir / "image.png"), "mask": str(scene_dir / "semantic_mask.png"),
                         "recipe_id": recipe["recipe_id"], "recipe_revision": recipe["revision"],
                         "effective_recipe": str(effective_path),
                         "recipe_sha256": resolved["recipe_sha256"],
                         "catalog_snapshot_id": resolved["catalog_snapshot_id"],
                         "background_id": resolved["background"],
                         "background_sha256": resolved["background_sha256"],
                         "seed": scene_seed, "sample_index": sample_index,
                         "placement_fallback": fallback,
                         "crop_instances": stats["crop_instances"], "weed_instances": stats["weed_instances"],
                         "crop_pixels": stats["crop_pixels"], "weed_pixels": stats["weed_pixels"],
                         "source_groups": json.dumps(groups)})
            action = "reused" if existing is not None else "rendered"
            print(f"{split} {recipe['recipe_id']} {sample_index + 1}/{task['count']} {scene_dir.name} {action}", flush=True)
    _write_csv(output / "scenes.csv", SCENE_FIELDS, rows)
    for split in SPLITS:
        _write_csv(output / f"{split}.csv", SCENE_FIELDS, [row for row in rows if row["split"] == split])
    summary["rendered_scenes"] = dict(Counter(row["split"] for row in rows))
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (output / "COMPLETE").write_text("Dataset generation completed.\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--check", action="store_true", help="Validate pools and counts without writing a dataset")
    parser.add_argument("--resume", action="store_true", help="Continue an incomplete dataset after verifying saved inputs")
    args = parser.parse_args()
    print(json.dumps(build_dataset(args.plan, check_only=args.check, resume=args.resume), indent=2))


if __name__ == "__main__":
    main()
