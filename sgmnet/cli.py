"""Small command-line entry point for SGM-Net experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .data import resolve_data_config
from .model import SGMNet
from .reporting import model_info


def _device(value):
    if value == "auto":
        return 0 if torch.cuda.is_available() else "cpu"
    try:
        return int(value)
    except ValueError:
        return value


def _weight_size_mb(path):
    return f"{Path(path).stat().st_size / 1024 / 1024:.1f} MB"


def _format_table(headers, rows):
    widths = [len(str(h)) for h in headers]
    for row in rows:
        widths = [max(w, len(str(v))) for w, v in zip(widths, row)]
    line = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    body = ["| " + " | ".join(str(v).ljust(w) for v, w in zip(headers, widths)) + " |", line]
    body.extend("| " + " | ".join(str(v).ljust(w) for v, w in zip(row, widths)) + " |" for row in rows)
    return "\n".join([line, *body, line])


def train_cmd(args):
    data = resolve_data_config(args.data, names=(args.class_name,))
    model = SGMNet()
    model.train(
        data=data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=_device(args.device),
        pretrained=False,
        amp=args.amp,
        project=args.project,
        name=args.name,
    )


def val_cmd(args):
    data = resolve_data_config(args.data, names=(args.class_name,))
    model = SGMNet(args.weights)
    result = model.val(
        data=data,
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=_device(args.device),
        project=args.project,
        name=args.name,
    )

    _, n_p, _, flops = model_info(model.model, verbose=True, imgsz=args.imgsz)
    speed = result.speed
    preprocess = speed["preprocess"]
    inference = speed["inference"]
    postprocess = speed["postprocess"]
    total = preprocess + inference + postprocess

    info_table = _format_table(
        ["GFLOPs", "Parameters", "Preprocess/img", "Inference/img", "Postprocess/img", "FPS(total)", "FPS(infer)", "Weight size"],
        [[
            f"{flops:.1f}",
            f"{n_p:,}",
            f"{preprocess / 1000:.6f}s",
            f"{inference / 1000:.6f}s",
            f"{postprocess / 1000:.6f}s",
            f"{1000 / total:.2f}" if total else "0.00",
            f"{1000 / inference:.2f}" if inference else "0.00",
            _weight_size_mb(args.weights),
        ]],
    )

    names = list(result.names.values())
    rows = []
    for i in range(result.box.p.size):
        rows.append([
            names[i],
            f"{result.box.p[i]:.4f}",
            f"{result.box.r[i]:.4f}",
            f"{result.box.f1[i]:.4f}",
            f"{result.box.ap50[i]:.4f}",
            f"{result.box.all_ap[i, 5]:.4f}",
            f"{result.box.ap[i]:.4f}",
        ])
    rows.append([
        "all",
        f"{result.results_dict['metrics/precision(B)']:.4f}",
        f"{result.results_dict['metrics/recall(B)']:.4f}",
        f"{result.box.f1.mean():.4f}",
        f"{result.results_dict['metrics/mAP50(B)']:.4f}",
        f"{result.box.all_ap[:, 5].mean():.4f}",
        f"{result.results_dict['metrics/mAP50-95(B)']:.4f}",
    ])

    metric_table = _format_table(["Class", "Precision", "Recall", "F1", "mAP50", "mAP75", "mAP50-95"], rows)
    print("\nPaper model info:")
    print(info_table)
    print("\nPaper metrics:")
    print(metric_table)

    out_file = result.save_dir / "paper_data.txt"
    out_file.write_text(info_table + "\n\n" + metric_table + "\n", encoding="utf-8")
    print(f"\nSaved paper data to: {out_file}")


def predict_cmd(args):
    model = SGMNet(args.weights)
    results = model.predict(
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        device=_device(args.device),
        project=args.project,
        name=args.name,
        save=args.save,
        save_txt=args.save_txt,
        save_conf=args.save_conf,
    )
    print(f"Processed {len(results)} item(s).")


def build_parser():
    parser = argparse.ArgumentParser(prog="sgmnet", description="SGM-Net training, validation, and inference utilities.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="Train the built-in SGM-Net architecture.")
    train.add_argument("--data", required=True, help="Path to a detection data.yaml file or dataset root.")
    train.add_argument("--class-name", default="wheat")
    train.add_argument("--epochs", type=int, default=300)
    train.add_argument("--imgsz", type=int, default=640)
    train.add_argument("--batch", type=int, default=16)
    train.add_argument("--workers", type=int, default=8)
    train.add_argument("--device", default="auto")
    train.add_argument("--project", default="runs/train")
    train.add_argument("--name", default="sgmnet")
    train.add_argument("--amp", action="store_true")
    train.set_defaults(func=train_cmd)

    val = subparsers.add_parser("val", help="Validate an SGM-Net checkpoint.")
    val.add_argument("--weights", required=True, help="Path to a local SGM-Net checkpoint.")
    val.add_argument("--data", required=True, help="Path to a detection data.yaml file or dataset root.")
    val.add_argument("--class-name", default="wheat")
    val.add_argument("--split", default="val", choices=("train", "val", "test"))
    val.add_argument("--imgsz", type=int, default=640)
    val.add_argument("--batch", type=int, default=16)
    val.add_argument("--device", default="auto")
    val.add_argument("--project", default="runs/val")
    val.add_argument("--name", default="sgmnet")
    val.set_defaults(func=val_cmd)

    predict = subparsers.add_parser("predict", help="Run SGM-Net inference.")
    predict.add_argument("--source", required=True, help="Image, video, directory, glob, webcam index, or stream URL.")
    predict.add_argument("--weights", required=True, help="Path to a local SGM-Net checkpoint.")
    predict.add_argument("--imgsz", type=int, default=640)
    predict.add_argument("--conf", type=float, default=0.25)
    predict.add_argument("--device", default="auto")
    predict.add_argument("--project", default="runs/predict")
    predict.add_argument("--name", default="sgmnet")
    predict.add_argument("--save", action="store_true")
    predict.add_argument("--save-txt", action="store_true")
    predict.add_argument("--save-conf", action="store_true")
    predict.set_defaults(func=predict_cmd)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
