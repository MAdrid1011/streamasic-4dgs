# Data Preparation Guide

The trace extractor expects a manifest whose entries point to prepared
3DGStream-compatible scenes. This repository provides helpers for turning a
public Neural 3D Video / LLFF-style scene into that shape.

## Expected Raw Inputs

Each raw scene should contain:

- `cam*.mp4`
- `poses_bounds.npy`

## Recommended Path

1. Place raw scene archives under `data/raw/`.
2. Convert one scene with `prepare_canonical_scene.py`.
3. Review the generated manifest path before launching evaluation.
4. Run `workload_trace.py` followed by `evaluate.py`.

Example:

```bash
python prepare_canonical_scene.py \
  --input data/raw/flame_steak.zip \
  --manifest-output canonical_surface_manifest.flame_steak.json

mkdir -p outputs/traces

python workload_trace.py \
  --baseline-root /path/to/3DGStream \
  --manifest canonical_surface_manifest.flame_steak.json \
  --output-dir outputs/traces \
  --output outputs/canonical_surface_batch.json

python evaluate.py \
  --trace-glob 'outputs/traces/*.json' \
  --config config.yaml \
  --output outputs/canonical_surface_eval.json
```

Generated scenes, traces, metrics, and logs should remain outside Git.
