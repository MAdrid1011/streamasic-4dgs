# Canonical Surface Acquisition

This note records the public dataset source pattern used by the StreamASIC 4DGS
trace path. Keep raw archives and prepared scenes outside Git.

## Public Source

The archived `facebookresearch/Neural_3D_Video` release page provides public
scene archives for examples such as:

- `coffee_martini`
- `cook_spinach`
- `cut_roasted_beef`
- `flame_salmon_1`
- `flame_steak`
- `sear_steak`

Representative direct URL shape:

```bash
wget https://github.com/facebookresearch/Neural_3D_Video/releases/download/v1.0/flame_steak.zip
```

## Suggested Local Layout

Use a local data root that is ignored by Git:

- raw downloads: `data/raw/`
- extracted or adapted scenes: `data/prepared/`
- generated traces and summaries: `outputs/`

## Preparation Flow

1. Download one public scene archive into `data/raw/`.
2. Run `prepare_canonical_scene.py` to adapt it into the trace layout.
3. Use the emitted manifest with `workload_trace.py`.
4. Evaluate with `evaluate.py` and `config.yaml`.

Example:

```bash
python prepare_canonical_scene.py \
  --input data/raw/flame_steak.zip \
  --manifest-output canonical_surface_manifest.flame_steak.json
```
