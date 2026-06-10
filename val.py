import argparse
from pathlib import Path

from sgmnet import SGMNet
from sgmnet.data import resolve_data_config
from sgmnet.reporting import model_info


IMGSZ = 640
BATCH = 16
DEVICE = "auto"
PROJECT = "runs/val"
NAME = "sgmnet"


def parse_args():
    parser = argparse.ArgumentParser(description="Validate SGM-Net-N.")
    parser.add_argument("--weights", required=True, help="Path to a local SGM-Net checkpoint.")
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument("--data", help="Path to a data.yaml file or dataset root.")
    data.add_argument("--data-root", help="Dataset root with train/valid/test folders.")
    parser.add_argument("--split", default="val", choices=("train", "val", "test"))
    parser.add_argument("--imgsz", type=int, default=IMGSZ)
    parser.add_argument("--batch", type=int, default=BATCH)
    parser.add_argument("--device", default=DEVICE)
    parser.add_argument("--project", default=PROJECT)
    parser.add_argument("--name", default=NAME)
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


def weight_size_mb(path):
    return f"{Path(path).stat().st_size / 1024 / 1024:.1f} MB"


def format_table(headers, rows):
    widths = [len(str(h)) for h in headers]
    for row in rows:
        widths = [max(w, len(str(v))) for w, v in zip(widths, row)]
    line = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    body = ["| " + " | ".join(str(v).ljust(w) for v, w in zip(headers, widths)) + " |", line]
    body.extend("| " + " | ".join(str(v).ljust(w) for v, w in zip(row, widths)) + " |" for row in rows)
    return "\n".join([line, *body, line])


def main():
    args = parse_args()
    device = resolve_device(args.device)
    print(f"Using device: {device}")
    data = resolve_data_config(args.data, root=args.data_root)
    model = SGMNet(args.weights)
    result = model.val(
        data=data,
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project=args.project,
        name=args.name,
    )

    n_l, n_p, n_g, flops = model_info(model.model, verbose=True, imgsz=args.imgsz)
    speed = result.speed
    preprocess = speed["preprocess"]
    inference = speed["inference"]
    postprocess = speed["postprocess"]
    total = preprocess + inference + postprocess

    info_table = format_table(
        ["GFLOPs", "Parameters", "Preprocess/img", "Inference/img", "Postprocess/img", "FPS(total)", "FPS(infer)", "Weight size"],
        [[
            f"{flops:.1f}",
            f"{n_p:,}",
            f"{preprocess / 1000:.6f}s",
            f"{inference / 1000:.6f}s",
            f"{postprocess / 1000:.6f}s",
            f"{1000 / total:.2f}" if total else "0.00",
            f"{1000 / inference:.2f}" if inference else "0.00",
            weight_size_mb(args.weights),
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

    metric_table = format_table(["Class", "Precision", "Recall", "F1", "mAP50", "mAP75", "mAP50-95"], rows)

    print("\nPaper model info:")
    print(info_table)
    print("\nPaper metrics:")
    print(metric_table)

    out_file = result.save_dir / "paper_data.txt"
    out_file.write_text(info_table + "\n\n" + metric_table + "\n", encoding="utf-8")
    print(f"\nSaved paper data to: {out_file}")


if __name__ == "__main__":
    main()
