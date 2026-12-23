"""Streamlit host for the recipe editor and dataset builder.

Run from the repository root: streamlit run scene_generator/streamlit_app.py
"""

from __future__ import annotations

import base64
import json
import logging
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import streamlit as st
import streamlit.components.v1 as components

from src.scene_generation import config
from scene_generator.background_thumbnails import thumbnail_data
from src.scene_generation.catalog import Catalog
from src.scene_generation.prepared_catalog import gallery_thumbnails
from src.scene_generation.engine import preview_data, render_scene, save_scene
from src.scene_generation.recipe_contract import validate_recipe
from src.scene_generation.services import (RecipePreviewService, cutout_preview_png,
                                       save_reusable_recipe)


LOG = logging.getLogger(__name__)
HERE = Path(__file__).resolve().parent
EDITOR = components.declare_component("scene_recipe_editor", path=HERE / "recipe_editor")


@st.cache_resource
def services() -> tuple[Catalog, RecipePreviewService]:
    catalog = Catalog()
    return catalog, RecipePreviewService(catalog)


@st.cache_data
def editor_html() -> str:
    """Use the original editor, replacing only its two direct image URL loads."""
    html = (HERE / "recipe_editor" / "editor.html").read_text(encoding="utf-8")
    replacements = {
        "image.src='/api/background?id='+encodeURIComponent(id);":
            "sceneImage('/api/background?id='+encodeURIComponent(id))"
            ".then(url=>{if(serial===imageSerial)image.src=url;})"
            ".catch(error=>status(error.message));",
        "$('thumbnail').src='/api/cutout_thumbnail?id='+encodeURIComponent(item.id);":
            "sceneImage('/api/cutout_thumbnail?id='+encodeURIComponent(item.id))"
            ".then(url=>{if($('cutout').value===item.id)$('thumbnail').src=url;})"
            ".catch(error=>status(error.message));",
    }
    for old, new in replacements.items():
        if html.count(old) != 1:
            raise RuntimeError(f"Editor image hook changed: {old}")
        html = html.replace(old, new)
    return html


def _image_data(data: bytes, content_type: str = "image/png") -> dict:
    return {"data_url": f"data:{content_type};base64," + base64.b64encode(data).decode("ascii")}


def dispatch(catalog: Catalog, previews: RecipePreviewService, request: dict) -> dict:
    """Map the editor's existing API contract to unchanged backend functions."""
    method = request.get("method")
    parsed = urlparse(request.get("path", ""))
    path = parsed.path
    query = parse_qs(parsed.query)
    if method == "GET":
        if path == "/api/assets":
            return catalog.summary()
        if path == "/api/cutout_facets":
            if catalog.prepared is None:
                raise ValueError("Prepare the cutout catalog before opening the gallery")
            return {"species": catalog.prepared.species(),
                    "area_bins": [{"name": name, "min": low, "max": high}
                                  for name, low, high in config.AREA_BINS],
                    "catalog_version": catalog.prepared.version}
        if path == "/api/cutout_gallery":
            if catalog.prepared is None:
                raise ValueError("Prepare the cutout catalog before opening the gallery")
            label_text = query.get("class", ["all"])[0]
            if label_text not in ("all", "crop", "weed"):
                raise ValueError("Invalid cutout class")
            label = {"all": None, "crop": 1, "weed": 2}[label_text]
            low = float(query.get("min_area_cm2", ["0"])[0])
            high = float(query.get("max_area_cm2", ["1000000000"])[0])
            if not 0 <= low < high <= 1e9:
                raise ValueError("Invalid size range")
            requested_bins = query.get("area_bins", [None])[0]
            area_bins = None
            if requested_bins is not None:
                names = {name for name, _, _ in config.AREA_BINS}
                area_bins = (frozenset() if requested_bins == "none"
                             else frozenset(requested_bins.split(",")))
                if not area_bins <= names or "" in area_bins:
                    raise ValueError("Invalid area bins")
            page = int(query.get("page", ["0"])[0])
            return catalog.prepared.search(
                label=label, species=query.get("species", [""])[0].strip().casefold(),
                low=low, high=high, area_bins=area_bins,
                validated_only=query.get("validated_only", ["false"])[0] == "true",
                query=query.get("q", [""])[0].strip().casefold(),
                sort=query.get("sort", ["area_asc"])[0], page=page)
        if path == "/api/cutouts":
            batch = query.get("batch", [""])[0]
            include_unvalidated = query.get("include_unvalidated", ["true"])[0] == "true"
            return {"cutouts": catalog.cutout_options(batch, include_unvalidated),
                    "batch_counts": catalog.summary()["batches"].get(batch)}
        if path == "/api/cutout_thumbnail":
            cutout = catalog.get_cutout(query.get("id", [None])[0])
            if cutout is None:
                raise ValueError("Unknown cutout")
            return _image_data(cutout_preview_png(cutout))
        if path == "/api/background":
            background = catalog.backgrounds.get(query.get("id", [None])[0])
            if background is None:
                raise ValueError("Unknown background")
            content_type = "image/jpeg" if background.suffix.lower() in (".jpg", ".jpeg") else "image/png"
            return _image_data(background.read_bytes(), content_type)
    elif method == "POST":
        payload = request.get("body")
        if not isinstance(payload, dict):
            raise ValueError("Request must be an object")
        if path == "/api/cutout_gallery_thumbnails":
            return gallery_thumbnails(catalog, payload.get("ids"))
        if path == "/api/eligible_count":
            if catalog.prepared is None:
                raise ValueError("Prepared catalog is unavailable")
            rule = payload.get("rule")
            if not isinstance(rule, dict):
                raise ValueError("Invalid rule")
            return {"count": len(catalog.prepared.pool(rule))}
        if path == "/api/background_thumbnails":
            return thumbnail_data(catalog, payload.get("ids"))
        if path == "/api/validate_recipe":
            recipe = validate_recipe(payload.get("recipe"))
            if recipe["background"]["id"] not in catalog.backgrounds:
                raise ValueError("Recipe background is unavailable")
            return {"recipe": recipe}
        if path == "/api/save_recipe":
            recipe = validate_recipe(payload.get("recipe"))
            if recipe["background"]["id"] not in catalog.backgrounds:
                raise ValueError("Recipe background is unavailable")
            return {"path": str(save_reusable_recipe(recipe))}
        if path == "/api/resolve":
            resolved = previews.resolve(payload.get("recipe"), payload.get("seed"),
                                        payload.get("sample_index"))
            image, _mask, _instances, overlay, stats = render_scene(catalog, resolved)
            return {"image": preview_data(image), "overlay": preview_data(overlay),
                    "recipe": resolved, "resolved_scene": resolved, "stats": stats}
        if path == "/api/save":
            directory, stats = save_scene(catalog, payload.get("recipe"), config.OUTPUT_ROOT)
            return {"directory": str(directory), "stats": stats}
    raise ValueError("Unsupported editor request")


def editor_page() -> None:
    st.markdown("""<style>
        .block-container, [data-testid="stMainBlockContainer"] {
            padding: 4rem 0 0 !important; max-width: none !important;
        }
        [data-testid="stVerticalBlock"] {gap: 0 !important;}
        iframe[title*="scene_recipe_editor"] {
            display: block; border: 0; width: 100% !important;
            height: calc(100dvh - 4rem) !important;
        }
    </style>""", unsafe_allow_html=True)
    try:
        catalog, previews = services()
        if not catalog.backgrounds or not catalog.summary()["batches"]:
            st.error("No eligible backgrounds or cutout records are accessible.")
            return
        request = EDITOR(html=editor_html(), reply=st.session_state.get("editor_reply"),
                         height=1, key="scene_recipe_editor")
        if isinstance(request, dict) and request.get("id") != st.session_state.get("editor_request_id"):
            request_id = request.get("id")
            if not isinstance(request_id, str) or len(request_id) > 80:
                return
            st.session_state.editor_request_id = request_id
            try:
                response = {"id": request_id, "ok": True,
                            "body": dispatch(catalog, previews, request)}
            except (ValueError, KeyError, TypeError, OSError, json.JSONDecodeError) as exc:
                response = {"id": request_id, "ok": False, "error": str(exc)}
            except Exception:
                LOG.exception("Streamlit scene request failed")
                response = {"id": request_id, "ok": False,
                            "error": "Unexpected rendering error; see Streamlit log"}
            st.session_state.editor_reply = response
            st.rerun()
    except (OSError, ValueError) as exc:
        st.error(str(exc))


def dataset_page_entry() -> None:
    from scene_generator.dataset_page import dataset_page

    dataset_page(services()[0])


def main() -> None:
    st.set_page_config(page_title="Synthetic Scene Generator", layout="wide",
                       initial_sidebar_state="collapsed")
    pages = [st.Page(editor_page, title="Recipe Editor", default=True)]
    if ((HERE / "dataset_page.py").is_file()
            and (HERE / "dataset_component" / "index.html").is_file()
            and (HERE / "build_dataset.html").is_file()
            and (HERE.parent / "src" / "scene_generation" / "build_dataset.py").is_file()):
        pages.append(st.Page(dataset_page_entry, title="Build Dataset",
                             url_path="build-dataset"))
    st.navigation(pages, position="top").run()


if __name__ == "__main__":
    main()
