# H100 Dataset Runbook

Use this runbook when running the StreamASIC 4DGS simulator on an H100 server.

## Setup

```bash
bash setup_h100_runtime.sh
conda activate ds-streamasic-h100
```

If the server requires network authentication for package downloads, set
`NETWORK_AUTH_COMMAND` before running the setup script.

## Data

Keep third-party datasets outside Git. A typical layout is:

```text
data/
  raw/
  prepared/
outputs/
  traces/
```

Download public scene archives from the upstream dataset provider, then run:

```bash
python prepare_canonical_scene.py \
  --input data/raw/flame_steak.zip \
  --manifest-output canonical_surface_manifest.flame_steak.json
```

## Trace And Evaluate

```bash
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

Keep `outputs/`, prepared scenes, and generated logs out of the GitHub repo.
