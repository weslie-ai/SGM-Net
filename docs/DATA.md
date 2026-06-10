# Data Preparation

SGM-Net expects a standard object-detection dataset layout with images and
normalized text label files.

The wheat-ear experiments use data derived from the Global Wheat Head Dataset
and EMBL-EBI BioStudies/BioImages resources. We thank the Global Wheat Dataset
consortium and EMBL-EBI BioStudies/BioImages for making these resources
available:

- Global Wheat Head Dataset: https://www.global-wheat.com/gwhd.html
- EMBL-EBI BioStudies/BioImages S-BIAD2209:
  https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD2209

## Option 1: Existing `data.yaml`

Pass an existing detection data file directly:

```bash
python val.py --weights path/to/checkpoint.pt --data path/to/data.yaml
python train.py --data path/to/data.yaml --epochs 100
```

The file should define at least:

```yaml
train: path/to/train/images
val: path/to/valid/images
test: path/to/test/images  # optional

nc: 1
names: ["wheat"]
```

Relative paths are resolved by the runtime in the usual YAML-dataset manner.

## Option 2: Dataset Root

You may also pass a dataset root. SGM-Net will look for common split folders and
write a generated config under `.sgmnet/data.yaml`.

Supported folder names include:

```text
dataset/
  train/images/
  train/labels/
  valid/images/
  valid/labels/
  test/images/
  test/labels/
```

Equivalent alternatives such as `val/images`, `images/train`, and
`images/valid` are also accepted.

```bash
python val.py --weights path/to/checkpoint.pt --data-root path/to/dataset
```

## Labels

Each image should have a matching `.txt` label file with normalized bounding
boxes:

```text
class_id x_center y_center width height
```

For the wheat-ear experiments, `class_id` is `0` and the class name is `wheat`.

## Notes

- Keep datasets outside the repository or under an ignored directory.
- Generated `.cache` files and `.sgmnet/` configs are ignored by git.
- The runtime expects local dataset paths. Download archives manually, extract
  them, and pass either a local `data.yaml` or a local dataset root.
- Reported metrics can change if the dataset mirror, split, labels, image size,
  confidence/NMS settings, or preprocessing differ.
