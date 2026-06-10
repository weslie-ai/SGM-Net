# SGM-Net

Official research implementation for:

**Automated wheat ear detection for ear-count phenotyping in complex field images using spatial-geometric modulation**

SGM-Net is a lightweight wheat-ear detection model for complex field images. This
repository provides the SGM-Net-N architecture and focused training, validation,
prediction, and reporting utilities for research use.

This repository is maintained as the research codebase for SGM-Net. The code,
documentation, examples, packaging, and reproducibility utilities may continue
to be refined as the project develops.

## Highlights

- Spatial-Frequency Modulation Unit (SFM-Unit) for edge and texture enhancement.
- Gated Anisotropic Multi-scale Attention (GAMSA) inside the Anisotropic Geometric Perception Unit (AGP-Unit).
- Lightweight Slim-Neck based on `GSConv` and `VoVGSCSP` for efficient feature fusion.
- Adaptive Spatial-Geometric Regression Loss (A-SGR Loss), exposed in code as `ASGRLoss`.
- Embedded SGM-Net-N architecture definition without an external model YAML.

## Repository Layout

```text
sgmnet/                 Public SGM-Net API, architecture, data helpers, CLI
third_party/            Adapted detection runtime used by train/val workflows
docs/                   Data, reproducibility, visualization, and citation notes
examples/               Minimal Python API and prediction examples
tests/                  Lightweight runtime smoke tests
tools/                  Release hygiene checks
train.py                Training entry script
val.py                  Validation and paper-metric export script
predict.py              Inference entry script
requirements.txt        Minimal runtime dependency list
environment.yml         Optional Conda environment file
pyproject.toml          Editable package metadata and CLI entry point
NOTICE                  Upstream attribution notes
LICENSE                 AGPL-3.0 license
```

## Installation

Python 3.8 or newer is recommended. Install PyTorch following the official
instructions for your CUDA or CPU environment, then install the remaining
dependencies:

```bash
pip install -r requirements.txt
pip install -e .
```

Conda users can start from the optional environment file:

```bash
conda env create -f environment.yml
conda activate sgmnet
pip install -e .
```

For CPU-only checks, the standard PyPI PyTorch packages are sufficient. For GPU
training, install the PyTorch build that matches your local CUDA version before
running the commands above.

## Quick Check

After installation, verify the source tree and command-line interface:

```bash
python val.py --help
python predict.py --help
python -m sgmnet.cli --help
python -m pytest
python tools/release_check.py
```

The smoke tests instantiate the built-in SGM-Net-N architecture directly. They do
not require pretrained weights.

## Data

Prepare GWHD-2021 or other wheat-ear detection data from the appropriate data
source, then organize the images and labels in the standard detection layout.

See `docs/DATA.md` for dataset layout details.

The wheat-ear experiments use data derived from the Global Wheat Head Dataset
and EMBL-EBI BioStudies/BioImages resources. We thank the Global Wheat Dataset
consortium and EMBL-EBI BioStudies/BioImages for making these data resources
available:

- Global Wheat Head Dataset: https://www.global-wheat.com/gwhd.html
- EMBL-EBI BioStudies/BioImages S-BIAD2209:
  https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD2209

You can pass either an existing detection `data.yaml`:

```bash
python val.py --weights path/to/checkpoint.pt --data path/to/data.yaml
```

or a dataset root with common split folders:

```text
dataset/
  train/images/
  train/labels/
  valid/images/
  valid/labels/
  test/images/
  test/labels/
```

```bash
python val.py --weights path/to/checkpoint.pt --data path/to/dataset
```

When a dataset root is provided, SGM-Net writes a generated `.sgmnet/data.yaml`
for the current workspace. The generated file is ignored by git.

Reported numbers can vary with dataset source, preprocessing, hardware, cached
labels, and split choices. This repository focuses on the model implementation
and the main train/validation workflow.

The runtime expects local paths for datasets and checkpoints. Pass the relevant
`data.yaml`, dataset root, or checkpoint path to the entry scripts.

See `docs/REPRODUCIBILITY.md` for the recommended result-reporting checklist.

## Weights

To validate or run prediction, pass a local checkpoint explicitly:

```bash
python val.py --weights path/to/checkpoint.pt --data path/to/data.yaml --imgsz 640 --batch 16
python predict.py --weights path/to/checkpoint.pt --source path/to/images --save
```

## Validation

```bash
python val.py --weights path/to/checkpoint.pt --data path/to/data.yaml --imgsz 640 --batch 16
```

Useful options:

```bash
python val.py --help
```

The same command is available through the installed CLI:

```bash
sgmnet val --weights path/to/checkpoint.pt --data path/to/data.yaml
```

## Prediction

Run inference on an image, video, directory, glob, webcam index, or stream URL:

```bash
python predict.py --weights path/to/checkpoint.pt --source path/to/images --save
```

or:

```bash
sgmnet predict --weights path/to/checkpoint.pt --source path/to/image.jpg --save
```

Annotated outputs are written under `runs/predict/` by default. Use `--save-txt`
to export normalized detection text files and `--save-conf` to include
confidence scores.

## Training

```bash
python train.py --data path/to/data.yaml --epochs 100 --imgsz 640 --batch 16
```

or:

```bash
sgmnet train --data path/to/data.yaml --epochs 100
```

`train.py` builds the embedded SGM-Net-N architecture from `sgmnet/config.py`.
The training interface is intentionally compact and focuses on the main
research workflow.

## Visualization

Validation automatically writes standard diagnostic figures to the run directory
when plotting is enabled, including PR, P, R, F1 curves, confusion matrices, and
validation batch previews. Prediction can save annotated images or videos with
`--save`. Generated outputs under `runs/` are ignored by git and should not be
committed.

See `docs/VISUALIZATION.md` for the expected output files and examples.

## Python API

```python
from sgmnet import SGMNet

model = SGMNet("path/to/checkpoint.pt")
metrics = model.val(data="path/to/data.yaml", imgsz=640, batch=16)
```

The main public modules are also importable:

```python
from sgmnet import SFM, AGP, GAMSA, ASGRLoss
```

Runnable examples are provided in `examples/python_api.py` and
`examples/predict_image.py`.

## Scope

This repository is intended as a focused research implementation of SGM-Net-N.
It includes the core architecture, loss integration, checkpoint loading,
training, validation, prediction, and metric reporting. Additional utilities and
documentation may be updated as the project matures.

## Attribution

This repository includes adapted components from the Ultralytics detection
runtime. The upstream project is licensed under AGPL-3.0; this release keeps the
same license. See `LICENSE` and `NOTICE` for details.

When using this code, please cite the SGM-Net paper and acknowledge the upstream
detection framework where appropriate. See `docs/CITATION.md` for the current
citation note.

## Citation

Citation: Fu J.T., Zhang Y.H. Chen K.X., et al. Automated wheat ear detection for
ear-count phenotyping in complex field images using spatial-geometric
modulation, in submitting.
