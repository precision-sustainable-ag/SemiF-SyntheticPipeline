"""Build Dataset page hosted in a persistent Streamlit component."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import re
import subprocess
import sys
from collections import deque
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
import yaml

from scene_generator.background_thumbnails import ensure_thumbnail
from src.scene_generation import config
from src.scene_generation.build_dataset import build_dataset
from src.scene_generation.catalog import Catalog
from src.scene_generation.recipe_contract import validate_recipe

LOG = logging.getLogger(__name__)
HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
PLAN_ROOT = config.OUTPUT_ROOT / "dataset_plans"
PAGE_SIZE = 18
DATASET = components.declare_component("scene_build_dataset", path=HERE / "dataset_component")


def dataset_html() -> str:
    return (HERE / "build_dataset.html").read_text(encoding="utf-8")


def _recipe_files() -> dict[str, list[Path]]:
    found: dict[str, list[Path]] = {}
    for path in sorted((config.OUTPUT_ROOT / "recipes").glob("*/revision_*.json")):
        found.setdefault(path.parent.name, []).append(path)
    return found


def _recipe_options() -> dict[str, list[str]]:
    return {name: [str(path) for path in paths] for name, paths in _recipe_files().items()}


def _recipe_details(selected_path: object) -> dict:
    if not isinstance(selected_path, str) or selected_path not in {
        str(path) for paths in _recipe_files().values() for path in paths
    }:
        raise ValueError("A selected recipe revision is unavailable.")
    path = Path(selected_path)
    recipe = validate_recipe(json.loads(path.read_text(encoding="utf-8")))
    if recipe["recipe_id"] != path.parent.name:
        raise ValueError(f"Recipe ID inside {path.name} differs from its folder name.")
    def rule_details(rule: dict) -> dict:
        return {"id": rule["id"], "class": rule["class"],
                "species": rule["selector"]["species"],
                "bbox_area_cm2": rule["selector"]["bbox_area_cm2"]}

    return {
        "slots": [rule_details(rule) for rule in recipe["slots"]],
        "zones": [{**rule_details(rule), "count": rule["count"],
                   "painted": rule["region"] is not None}
                  for rule in recipe["zone_groups"]],
    }


def _save_plan(path: Path, data: bytes, output: Path) -> None:
    if output.exists():
        frozen = output / "plan.yaml"
        if not frozen.is_file() or frozen.read_bytes() != data:
            raise ValueError("This output directory already exists with a different plan. Choose a new dataset ID or restore its saved plan.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _validated_plan(raw: object, catalog: Catalog) -> tuple[dict, Path, Path, bytes, str]:
    if not isinstance(raw, dict):
        raise ValueError("Dataset settings are missing.")
    dataset_id = raw.get("dataset_id")
    if not isinstance(dataset_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", dataset_id):
        raise ValueError("Dataset ID must start with a letter or number and use only letters, numbers, underscores, or hyphens.")
    output_dir = raw.get("output_dir")
    if not isinstance(output_dir, str) or not output_dir.strip():
        raise ValueError("Choose an output directory.")
    seed = raw.get("seed")
    if type(seed) is not int or not 0 <= seed <= 2**53 - 1:
        raise ValueError("Seed must be a nonnegative whole number.")
    fractions = raw.get("split_fractions")
    if not isinstance(fractions, dict) or any(
        type(fractions.get(split)) not in (int, float) or fractions[split] < 0
        for split in ("train", "val", "test")
    ):
        raise ValueError("Split weights must be nonnegative numbers.")
    minimum = raw.get("min_source_groups_per_rule")
    if type(minimum) is not int or minimum < 1:
        raise ValueError("Minimum source images must be at least 1.")
    backgrounds = raw.get("background_ids")
    if not isinstance(backgrounds, list) or not backgrounds or any(
        not isinstance(name, str) or name not in catalog.backgrounds for name in backgrounds
    ):
        raise ValueError("Choose at least one available background.")
    allowed = _recipe_options()
    entries = raw.get("recipes")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Choose at least one recipe.")
    clean_entries = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Invalid recipe selection.")
        selected_path = entry.get("path")
        if not isinstance(selected_path, str) or not any(selected_path in paths for paths in allowed.values()):
            raise ValueError("A selected recipe revision is unavailable.")
        path = Path(selected_path)
        recipe = validate_recipe(json.loads(path.read_text(encoding="utf-8")))
        if recipe["recipe_id"] != path.parent.name:
            raise ValueError(f"Recipe ID inside {path.name} differs from its folder name.")
        counts = {}
        for split in ("train", "val", "test"):
            count = entry.get(split)
            if type(count) is not int or count < 0:
                raise ValueError("Image counts must be nonnegative whole numbers.")
            counts[split] = count
        clean_entries.append({"path": selected_path, **counts})
    if not any(sum(entry[split] for entry in clean_entries) for split in ("train", "val", "test")):
        raise ValueError("Set a positive image count for at least one recipe and split.")
    species = raw.get("weed_species", [])
    available_species = set(catalog.summary()["weed_species"])
    if not isinstance(species, list) or any(not isinstance(item, str) or item not in available_species for item in species):
        raise ValueError("A selected weed species is unavailable.")
    reuse = raw.get("reuse_splits_from", "")
    if not isinstance(reuse, str):
        raise ValueError("Reuse splits path must be text.")
    plan = {
        "dataset_id": dataset_id,
        "output_dir": output_dir,
        "seed": seed,
        "split_fractions": {split: fractions[split] for split in ("train", "val", "test")},
        "min_source_groups_per_rule": minimum,
        "background_ids": sorted(set(backgrounds)),
        "recipes": clean_entries,
    }
    if species:
        plan["weed_species"] = species
    if reuse.strip():
        plan["reuse_splits_from"] = reuse.strip()
    data = yaml.safe_dump(plan, sort_keys=False).encode("utf-8")
    path = PLAN_ROOT / f"{dataset_id}.yaml"
    output = Path(output_dir).expanduser()
    if not output.is_absolute():
        output = path.parent / output
    output = output.resolve()
    return plan, path, output, data, hashlib.sha256(data).hexdigest()


def _job_status() -> dict | None:
    job = st.session_state.get("dataset_job")
    if not job:
        return None
    process = job["process"]
    code = process.poll()
    log_path = Path(job["log"])
    log = ""
    if log_path.is_file():
        with log_path.open(encoding="utf-8", errors="replace") as stream:
            log = "".join(deque(stream, maxlen=35))
    return {"state": "running" if code is None else "finished" if code == 0 else "failed",
            "pid": process.pid, "code": code, "log": log}


def _thumbnails(catalog: Catalog, names: object) -> dict:
    if not isinstance(names, list) or len(names) > PAGE_SIZE * 2:
        raise ValueError("Invalid thumbnail page.")
    thumbnails = {}
    unavailable = 0
    for name in names:
        if not isinstance(name, str) or name not in catalog.backgrounds:
            continue
        try:
            path = ensure_thumbnail(catalog.backgrounds[name])
            thumbnails[name] = "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode("ascii")
        except OSError:
            unavailable += 1
    return {"thumbnails": thumbnails, "unavailable": unavailable}


def _dispatch(catalog: Catalog, request: dict) -> dict:
    action = request.get("action")
    if action == "thumbnails":
        return _thumbnails(catalog, request.get("names"))
    if action == "recipe_details":
        return _recipe_details(request.get("path"))
    if action == "status":
        result = {"job": _job_status()}
        try:
            _plan, path, output, _data, signature = _validated_plan(request.get("plan"), catalog)
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            return result
        result["checked"] = st.session_state.get("dataset_checked") == (str(path), signature)
        result["complete"] = (output / "COMPLETE").exists()
        result["resume"] = output.exists() and not result["complete"]
        if result["checked"]:
            result["summary"] = st.session_state.get("dataset_summary")
        return result
    if action not in ("save", "check", "build"):
        raise ValueError("Unsupported dataset action.")
    plan, path, output, data, signature = _validated_plan(request.get("plan"), catalog)
    result = {"plan_path": str(path), "output": str(output), "signature": signature}
    if action == "save":
        _save_plan(path, data, output)
        result["message"] = f"Saved {path}"
    elif action == "check":
        st.session_state.pop("dataset_checked", None)
        st.session_state.pop("dataset_summary", None)
        _save_plan(path, data, output)
        summary = build_dataset(path, check_only=True, catalog=catalog)
        st.session_state.dataset_checked = (str(path), signature)
        st.session_state.dataset_summary = summary
        result["message"] = "Plan passed preflight. No dataset images were built."
        result["summary"] = summary
    else:
        if st.session_state.get("dataset_checked") != (str(path), signature):
            raise ValueError("Check the current plan before building.")
        if not path.is_file() or path.read_bytes() != data:
            raise ValueError("Saved plan differs from the checked settings. Check the plan again.")
        if (output / "COMPLETE").exists():
            raise ValueError("Dataset is already complete.")
        if st.session_state.get("dataset_job") and st.session_state.dataset_job["process"].poll() is None:
            raise ValueError("A dataset build is already running.")
        resume = output.exists()
        log_path = PLAN_ROOT / f"{plan['dataset_id']}.log"
        command = [sys.executable, "-m", "src.scene_generation.build_dataset", "--plan", str(path)]
        if resume:
            command.append("--resume")
        with log_path.open("a", encoding="utf-8") as log:
            process = subprocess.Popen(command, cwd=REPO_ROOT, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        st.session_state.dataset_job = {"process": process, "log": str(log_path)}
        result["message"] = f"Dataset build started (PID {process.pid})."
    result["checked"] = st.session_state.get("dataset_checked") == (str(path), signature)
    result["complete"] = (output / "COMPLETE").exists()
    result["resume"] = output.exists() and not result["complete"]
    result["job"] = _job_status()
    return result


def dataset_page(catalog: Catalog) -> None:
    st.markdown("""<style>
        [data-testid="stAppViewContainer"], [data-testid="stMain"],
        [data-testid="stHeader"] {background: #171717 !important; color: #ddd;}
        .block-container, [data-testid="stMainBlockContainer"] {
            padding: 4rem 0 0 !important; max-width: none !important;
        }
        iframe[title*="scene_build_dataset"] {
            display: block; border: 0; width: 100% !important;
            height: calc(100dvh - 4rem) !important;
        }
    </style>""", unsafe_allow_html=True)
    request = DATASET(html=dataset_html(), backgrounds=sorted(catalog.backgrounds),
                      recipes=_recipe_options(), weed_species=catalog.summary()["weed_species"],
                      output_root=str(config.OUTPUT_ROOT), reply=st.session_state.get("dataset_reply"),
                      height=1, key="scene_build_dataset")
    if not isinstance(request, dict) or request.get("id") == st.session_state.get("dataset_request_id"):
        return
    request_id = request.get("id")
    if not isinstance(request_id, str) or len(request_id) > 80:
        return
    st.session_state.dataset_request_id = request_id
    try:
        response = {"id": request_id, "ok": True, "body": _dispatch(catalog, request)}
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError, yaml.YAMLError) as exc:
        response = {"id": request_id, "ok": False, "error": str(exc)}
    except Exception:
        LOG.exception("Streamlit dataset request failed")
        response = {"id": request_id, "ok": False,
                    "error": "Unexpected dataset error; see Streamlit log"}
    st.session_state.dataset_reply = response
    st.rerun()
