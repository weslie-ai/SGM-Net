"""Minimal SGM-Net image prediction example.

Usage:
    python examples/predict_image.py --weights path/to/checkpoint.pt --source path/to/image.jpg --save
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sgmnet import SGMNet


def parse_args():
    parser = argparse.ArgumentParser(description="Run SGM-Net prediction on one source.")
    parser.add_argument("--source", required=True, help="Image, directory, video, webcam index, or stream URL.")
    parser.add_argument("--weights", required=True, help="Path to a local SGM-Net checkpoint.")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--save", action="store_true")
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
    results = model.predict(
        source=args.source,
        conf=args.conf,
        device=resolve_device(args.device),
        save=args.save,
    )
    print(f"Processed {len(results)} item(s).")


if __name__ == "__main__":
    main()
