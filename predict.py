import argparse

from sgmnet import SGMNet


IMGSZ = 640
CONF = 0.25
DEVICE = "auto"
PROJECT = "runs/predict"
NAME = "sgmnet"


def parse_args():
    parser = argparse.ArgumentParser(description="Run SGM-Net-N inference.")
    parser.add_argument("--source", required=True, help="Image, video, directory, glob, webcam index, or stream URL.")
    parser.add_argument("--weights", required=True, help="Path to a local SGM-Net checkpoint.")
    parser.add_argument("--imgsz", type=int, default=IMGSZ)
    parser.add_argument("--conf", type=float, default=CONF)
    parser.add_argument("--device", default=DEVICE)
    parser.add_argument("--project", default=PROJECT)
    parser.add_argument("--name", default=NAME)
    parser.add_argument("--save", action="store_true", help="Save annotated predictions.")
    parser.add_argument("--save-txt", action="store_true", help="Save normalized txt detections.")
    parser.add_argument("--save-conf", action="store_true", help="Include confidence scores in txt outputs.")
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
    model = SGMNet(args.weights)
    results = model.predict(
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        device=device,
        project=args.project,
        name=args.name,
        save=args.save,
        save_txt=args.save_txt,
        save_conf=args.save_conf,
    )
    print(f"Processed {len(results)} item(s).")


if __name__ == "__main__":
    main()
