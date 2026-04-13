# StreamASIC 4DGS

StreamASIC 4DGS is a lightweight research simulator and evaluation harness for
streamable 4D Gaussian Splatting accelerator studies. It packages the
event-driven STRIDE-like model, trace extraction path, dataset preparation
helpers, and H100 runtime bootstrap files without bundling datasets, checkpoints,
private paths, or run caches.

## What Is Included

- `streamasic_model.py`: event-driven accelerator model for update, state, and rendering stages.
- `workload_trace.py`: manifest-driven trace extractor for 3DGStream-compatible scenes.
- `evaluate.py`: variant evaluator for baseline, ablations, and full StreamASIC configuration.
- `prepare_canonical_scene.py`: adapter from Neural 3D Video / LLFF-style raw scenes into the expected trace layout.
- `build_llff_camera_metadata.py`: helper for building COLMAP-style metadata from `cam*.mp4` plus `poses_bounds.npy`.
- `config.yaml`: default hardware and simulation parameters used by the evaluator.
- `canonical_surface_manifest.sample.json`: small manifest template for smoke tests.
- `evaluation_target_matrix.json`: machine-readable target matrix for scene coverage and quality gates.
- `h100_runtime_env.yml`, `h100_condarc.tuna.yml`, `setup_h100_runtime.sh`: H100-oriented runtime bootstrap assets.

## What Is Not Included

This repository intentionally does not include raw datasets, prepared scenes,
model checkpoints, generated traces, paper builds, private machine paths, or
large intermediate caches. Download datasets from their upstream providers and
keep them under a local `data/` or `tmp/` directory ignored by Git.

## Quick Start

Create the Python environment:

```bash
conda env create -f h100_runtime_env.yml
conda activate ds-streamasic-h100
```

On an H100 server where Conda may not already exist, the bootstrap script can
install Miniconda and create or update the environment:

```bash
bash setup_h100_runtime.sh
```

Run a trace and evaluation against a prepared scene manifest:

```bash
mkdir -p outputs/traces

python workload_trace.py \
  --baseline-root /path/to/3DGStream \
  --manifest canonical_surface_manifest.sample.json \
  --output-dir outputs/traces \
  --output outputs/canonical_surface_batch.json

python evaluate.py \
  --trace-glob 'outputs/traces/*.json' \
  --config config.yaml \
  --output outputs/canonical_surface_eval.json
```

## Preparing Canonical Scenes

The canonical scene preparation helpers expect the public Neural 3D Video /
LLFF-style raw layout:

- `cam*.mp4`
- `poses_bounds.npy`

Example:

```bash
python prepare_canonical_scene.py \
  --input /path/to/flame_steak.zip \
  --template-scene-root /path/to/3DGStream/test/flame_steak_suite \
  --manifest-output canonical_surface_manifest.flame_steak.json
```

`--template-scene-root` should point at an existing prepared 3DGStream-compatible
scene that supplies `cfg_args.json`, camera metadata, and a matching init model.
The generated manifest points the trace extractor at the prepared scene. Keep
downloaded archives and prepared scenes outside Git, for example under `data/raw/`
and `data/prepared/`.

## Reproducibility Notes

The simulator is intended for architecture-level comparison and ablation, not
for redistributing third-party datasets. To reproduce paper-style experiments,
pair this repository with a separately obtained 3DGStream-compatible baseline
and public datasets, then run `workload_trace.py -> evaluate.py` with the same
`config.yaml` and manifest contract.

## License

Released under the MIT License. See `LICENSE` for details.
