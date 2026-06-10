# Visualization

SGM-Net produces visual outputs through the standard validation and prediction
entry points.

## Validation Figures

Validation writes diagnostic figures to the run directory when plotting is
enabled:

```bash
python val.py --weights path/to/checkpoint.pt --data path/to/data.yaml --split val
```

Default output directory:

```text
runs/val/sgmnet/
```

Common outputs include:

- `PR_curve.png`
- `P_curve.png`
- `R_curve.png`
- `F1_curve.png`
- `confusion_matrix.png`
- `confusion_matrix_normalized.png`
- `val_batch*_labels.jpg`
- `val_batch*_pred.jpg`
- `paper_data.txt`

These files are generated artifacts and should not be committed.

## Prediction Outputs

Run inference with `--save` to write annotated images or videos:

```bash
python predict.py --weights path/to/checkpoint.pt --source path/to/images --save
```

Default output directory:

```text
runs/predict/sgmnet/
```

Use text export when downstream counting or external plotting is needed:

```bash
python predict.py \
  --weights path/to/checkpoint.pt \
  --source path/to/images \
  --save-txt \
  --save-conf
```

## Custom Plots

For custom figures, prefer reading `paper_data.txt`, result CSV files, or saved
prediction text outputs into a separate analysis notebook or script outside the
core repository. This keeps the repository focused on model training,
validation, and inference.
