# Scene Generator

Create reusable crop and weed recipes, preview scenes, and build image datasets from AgIR cutouts. Run all commands from the repository root.

## Install and launch

From the repository root, install the pipeline and Streamlit dependencies with [uv](https://docs.astral.sh/uv/getting-started/installation/), then start the app:

```bash
./scripts/setup.sh
./scene_generator/run.sh
```

The script starts Streamlit on `127.0.0.1:8502`. Open `http://127.0.0.1:8502/`, or forward the port from your local machine if the app runs on a remote server:

```bash
ssh -N -L 8502:127.0.0.1:8502 <user>@<server>
```

If port 8502 is busy, pass another port, such as `./scene_generator/run.sh 8503`, and use that port in the browser and SSH command. With no virtual environment active, the launch script uses the repo’s `.venv` automatically. To use a different environment, set `SEMIF_SCENE_PYTHON` to its Python executable.

The AgIR database and source cutout files are read only. The app saves recipes, previews, dataset plans, and datasets under its output directory.

## Configure data paths

Copy the example config and set its five paths before starting the app:

```bash
cp scene_generator/config.example.yaml scene_generator/config.yaml
```

`scene_generator/config.yaml` is ignored by Git. Relative paths in it are resolved from the config file's directory. Restart the app after changing it. To use a config elsewhere, set `SEMIF_SCENE_CONFIG` to its path; a relative `SEMIF_SCENE_CONFIG` path is resolved from the repository root.

The existing environment variables can override individual paths in the YAML file:

| Variable | Location |
| --- | --- |
| `SEMIF_SCENE_CUTOUT_DB` | AgIR SQLite database |
| `SEMIF_SCENE_CUTOUT_ROOT` | Mounted cutout assets |
| `SEMIF_SCENE_BACKGROUND_ROOT` | Selected backgrounds and prepared additional backgrounds |
| `SEMIF_SCENE_ADDITIONAL_BACKGROUND_SOURCE` | Source images for optional background preparation |
| `SEMIF_SCENE_OUTPUT_ROOT` | Saved recipes, snapshots, and scenes |

Set `crop_names`, `excluded_cutout_ids`, and `default_background_fov_cm2` in the YAML file. To exclude a cutout from future recipes and dataset builds, add its `batch_id/cutout_id` under `excluded_cutout_ids` and restart the app. Existing scene records can still resolve their original cutout.

## Create a recipe

1. Choose a background and a cutout batch.
2. Click the canvas to add a crop or weed slot. Select a slot to edit its batches, species, size, rotation, scale, or overlap. Pin a cutout only when that exact cutout is required.
3. Paint crop or weed zones to place multiple plants. Blue paint excludes placement centers. Set a count range and add or update the zone rule.
4. Click **Reroll preview** to inspect another sample. The first preview can take longer while cutout files are checked and hashed.
5. Click **Save recipe** to save a revision. **Save current preview and masks** saves the rendered image, masks, and scene record separately.

Use **Download recipe JSON** and **Open recipe JSON** to move a recipe through your browser.

## Prepare backgrounds

The app reads PNGs from the selected background directory and JPEGs from its `additional/` subdirectory. To create 2048 × 2048 center cropped copies of images in `SEMIF_SCENE_ADDITIONAL_BACKGROUND_SOURCE`, run:

```bash
./.venv/bin/python -m scene_generator.prepare_additional_backgrounds
```

This command leaves the source images untouched. To generate or refresh gallery thumbnails, run:

```bash
./.venv/bin/python -m scene_generator.background_thumbnails
```

Restart the app to refresh its background list.

## Build a dataset

Open **Build Dataset** in the app. Select a background pool from the thumbnail gallery, choose saved recipe revisions, and enter image counts. Click **Check plan** to validate the cutout and background pools without rendering images. Click **Build dataset** to start rendering; the page shows the build log. Use **Resume build** if an incomplete dataset has the same saved plan. Each selected background stays within one split.

The page saves plans in the output directory under `dataset_plans/`. To use the command line instead, copy `scene_generator/dataset_plan.example.yaml` and set its recipe paths, output directory, and train, validation, and test image counts. Use a new output directory for each dataset. Check the plan before rendering. An optional `background_ids` list limits the pool to those background filenames; omit it to use all available backgrounds:

```bash
./.venv/bin/python -m src.scene_generation.build_dataset \
  --plan /path/to/dataset_plan.yaml --check
./.venv/bin/python -m src.scene_generation.build_dataset \
  --plan /path/to/dataset_plan.yaml
```

The builder selects a seeded background for each image, keeps source images and exact background files within one split, and writes images, masks, CSV manifests, and `summary.json` under the plan's output directory. An interrupted build can continue with the same plan:

```bash
./.venv/bin/python -m src.scene_generation.build_dataset \
  --plan /path/to/dataset_plan.yaml --resume
```
