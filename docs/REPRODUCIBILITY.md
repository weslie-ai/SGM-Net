# Reproducibility

This note records the expected workflow for reproducing SGM-Net validation and
reporting tables.

## Environment

Install dependencies in a fresh Python environment:

```bash
pip install -r requirements.txt
pip install -e .
```

For GPU runs, install a PyTorch build that matches the local CUDA version before
installing the remaining dependencies.

## Model Construction

The built-in SGM-Net-N architecture can be instantiated directly:

```bash
python - <<'PY'
import torch
from sgmnet import SGMNet

model = SGMNet()
model.model.eval()
x = torch.randn(1, 3, 640, 640)
with torch.no_grad():
    y = model.model(x)
print(tuple(y[0].shape) if isinstance(y, tuple) else y.shape)
PY
```

Expected output shape for SGM-Net-N at 640 resolution:

```text
(1, 5, 8400)
```

## Validation Command

Use the same dataset config, split, and local checkpoint when comparing
numbers:

```bash
python val.py \
  --weights path/to/checkpoint.pt \
  --data path/to/data.yaml \
  --split val \
  --imgsz 640 \
  --batch 16
```

The command prints a paper-style model-info table and metric table, and writes:

```text
runs/val/sgmnet/paper_data.txt
```

## What To Record

When reporting reproduction results, record:

- dataset source and version;
- train/val/test split definition;
- validation split name;
- image size;
- batch size;
- device type;
- PyTorch version;
- SGM-Net commit or release tag;
- checkpoint filename, provenance, and checksum if available.

## Common Causes Of Metric Differences

- different GWHD source, mirror, or export version;
- using `valid` versus `test`;
- changed image/label files after cache generation;
- stale `.cache` files;
- different confidence, IoU, or maximum-detection settings;
- CPU/GPU numerical differences, usually small;
- evaluating a converted, retrained, or otherwise non-matching checkpoint.
