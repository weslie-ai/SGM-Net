# Adapted SGM-Net runtime, AGPL-3.0 license

from pathlib import Path

import torch
import torch.nn as nn

from ultralytics.utils import yaml_load
from ultralytics.utils.checks import check_suffix, check_yaml
from ultralytics.utils.downloads import attempt_download_asset


def check_class_names(names):
    """Normalize class names to a dictionary with integer keys and string values."""
    if isinstance(names, list):
        names = dict(enumerate(names))
    if isinstance(names, dict):
        names = {int(k): str(v) for k, v in names.items()}
        n = len(names)
        if max(names.keys()) >= n:
            raise KeyError(
                f"{n}-class dataset requires class indices 0-{n - 1}, but invalid indices "
                f"{min(names.keys())}-{max(names.keys())} are defined."
            )
    return names


def default_class_names(data=None):
    """Return class names from a dataset YAML, or a generic single-class fallback."""
    if data:
        try:
            return yaml_load(check_yaml(data))["names"]
        except Exception:
            pass
    return {0: "wheat"}


class AutoBackend(nn.Module):
    """Minimal PyTorch backend adapter used by SGM-Net validation and prediction."""

    @torch.no_grad()
    def __init__(
        self,
        weights="path/to/checkpoint.pt",
        device=torch.device("cpu"),
        dnn=False,
        data=None,
        fp16=False,
        batch=1,
        fuse=True,
        verbose=True,
    ):
        super().__init__()
        self.device = device if isinstance(device, torch.device) else torch.device(device)
        self.fp16 = bool(fp16 and self.device.type != "cpu")
        self.pt = True
        self.jit = False
        self.engine = False
        self.triton = False
        self.nn_module = isinstance(weights, nn.Module)
        self.metadata = {}
        self.batch_size = batch
        self.nhwc = False
        self.task = "detect"

        if dnn:
            raise NotImplementedError("OpenCV DNN inference is not enabled in this SGM-Net runtime.")

        if self.nn_module:
            model = weights.to(self.device)
        else:
            weight_path = str(weights[0] if isinstance(weights, list) else weights)
            check_suffix(weight_path, ".pt")
            if Path(weight_path).suffix != ".pt":
                raise TypeError("SGM-Net inference expects a PyTorch .pt checkpoint.")
            if not Path(weight_path).exists():
                weight_path = attempt_download_asset(weight_path)

            from ultralytics.nn.tasks import attempt_load_weights

            model = attempt_load_weights(
                weights if isinstance(weights, list) else weight_path,
                device=self.device,
                inplace=True,
                fuse=fuse,
            )

        if fuse and hasattr(model, "fuse"):
            model = model.fuse(verbose=verbose)
        model.half() if self.fp16 else model.float()
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad = False

        self.model = model
        self.stride = max(int(getattr(model, "stride", torch.tensor([32])).max()), 32)
        self.names = check_class_names(getattr(model, "names", default_class_names(data)))
        self.transforms = getattr(model, "transforms", None)

    def forward(self, im, augment=False, visualize=False, embed=None):
        """Run PyTorch inference."""
        if self.fp16 and im.dtype != torch.float16:
            im = im.half()
        return self.model(im, augment=augment, visualize=visualize, embed=embed)

    def warmup(self, imgsz=(1, 3, 640, 640)):
        """Warm up CUDA/MPS inference with one dummy forward pass."""
        if self.device.type == "cpu":
            return
        im = torch.empty(*imgsz, dtype=torch.half if self.fp16 else torch.float, device=self.device)
        self.forward(im)

