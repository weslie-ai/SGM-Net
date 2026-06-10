import argparse

from sgmnet import SGMNet
from sgmnet.data import resolve_data_config


EPOCHS = 300
IMGSZ = 640
BATCH = 16
WORKERS = 8
DEVICE = "auto"


def parse_args():
    parser = argparse.ArgumentParser(description="Train SGM-Net-N.")
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument("--data", help="Path to a data.yaml file or dataset root.")
    data.add_argument("--data-root", help="Dataset root with train/valid/test folders.")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--imgsz", type=int, default=IMGSZ)
    parser.add_argument("--batch", type=int, default=BATCH)
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--device", default=DEVICE)
    parser.add_argument("--project", default="runs/train")
    parser.add_argument("--name", default="sgmnet")
    return parser.parse_args()


def resolve_device(device):
    if device == "auto":
        import torch

        return 0 if torch.cuda.is_available() else "cpu"
    try:
        return int(device)
    except (TypeError, ValueError):
        pass
    return device


def main():
    args = parse_args()
    device = resolve_device(args.device)
    print(f"Using device: {device}")
    data = resolve_data_config(args.data, root=args.data_root)
    model = SGMNet()
    model.train(
        data=data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=device,
        pretrained=False,
        amp=False,
        project=args.project,
        name=args.name,
    )


if __name__ == "__main__":
    main()
