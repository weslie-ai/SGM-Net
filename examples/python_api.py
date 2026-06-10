"""Minimal SGM-Net Python API example.

Usage:
    python examples/python_api.py --weights path/to/checkpoint.pt --data path/to/data.yaml
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sgmnet import SGMNet


def parse_args():
    parser = argparse.ArgumentParser(description="Run a minimal SGM-Net validation example.")
    parser.add_argument("--data", required=True, help="Path to a detection data.yaml file.")
    parser.add_argument("--weights", required=True, help="Path to a local SGM-Net checkpoint.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def resolve_device(device):
    if device == "auto":
        import torch

        return 0 if torch.cuda.is_available() else "cpu"
    try:
        return int(device)
    except ValueError:
        return device


def main():
    args = parse_args()
    model = SGMNet(args.weights)
    metrics = model.val(
        data=args.data,
        imgsz=args.imgsz,
        batch=args.batch,
        device=resolve_device(args.device),
    )
    print(metrics.results_dict)


if __name__ == "__main__":
    main()
