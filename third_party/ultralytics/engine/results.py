# Adapted SGM-Net runtime, AGPL-3.0 license
"""Detection result containers used by SGM-Net."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from ultralytics.utils import SimpleClass, ops
from ultralytics.utils.plotting import Annotator, colors, save_one_box


class BaseTensor(SimpleClass):
    """Tensor wrapper with common device conversion helpers."""

    def __init__(self, data, orig_shape) -> None:
        assert isinstance(data, (torch.Tensor, np.ndarray)), "data must be torch.Tensor or np.ndarray"
        self.data = data
        self.orig_shape = orig_shape

    @property
    def shape(self):
        return self.data.shape

    def cpu(self):
        return self if isinstance(self.data, np.ndarray) else self.__class__(self.data.cpu(), self.orig_shape)

    def numpy(self):
        return self if isinstance(self.data, np.ndarray) else self.__class__(self.data.numpy(), self.orig_shape)

    def cuda(self):
        return self.__class__(torch.as_tensor(self.data).cuda(), self.orig_shape)

    def to(self, *args, **kwargs):
        return self.__class__(torch.as_tensor(self.data).to(*args, **kwargs), self.orig_shape)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.__class__(self.data[idx], self.orig_shape)


class Results(SimpleClass):
    """SGM-Net detection results for one image."""

    def __init__(self, orig_img, path, names, boxes=None, speed=None):
        self.orig_img = orig_img
        self.orig_shape = orig_img.shape[:2]
        self.boxes = Boxes(boxes, self.orig_shape) if boxes is not None else None
        self.speed = speed if speed is not None else {"preprocess": None, "inference": None, "postprocess": None}
        self.names = names
        self.path = path
        self.save_dir = None
        self._keys = ("boxes",)

    def update(self, boxes=None):
        """Update detection boxes in-place."""
        if boxes is not None:
            self.boxes = Boxes(ops.clip_boxes(boxes, self.orig_shape), self.orig_shape)

    def cpu(self):
        return self._apply("cpu")

    def numpy(self):
        return self._apply("numpy")

    def cuda(self):
        return self._apply("cuda")

    def to(self, *args, **kwargs):
        return self._apply("to", *args, **kwargs)

    def _apply(self, fn, *args, **kwargs):
        r = self.new()
        if self.boxes is not None:
            setattr(r, "boxes", getattr(self.boxes, fn)(*args, **kwargs))
        return r

    def new(self):
        return Results(orig_img=self.orig_img, path=self.path, names=self.names, speed=self.speed)

    def plot(
        self,
        conf=True,
        line_width=None,
        font_size=None,
        font="Arial.ttf",
        pil=False,
        img=None,
        im_gpu=None,
        kpt_radius=5,
        kpt_line=True,
        labels=True,
        boxes=True,
        masks=True,
        probs=True,
        show=False,
        save=False,
        filename=None,
        color_mode="class",
    ):
        """Return an annotated image for the current detections."""
        assert color_mode in {"instance", "class"}, f"Expected color_mode='instance' or 'class', not {color_mode}."
        img = np.ascontiguousarray(self.orig_img if img is None else img)
        annotator = Annotator(img, line_width, font_size, font, pil)

        if self.boxes is not None and boxes:
            for i, d in enumerate(reversed(self.boxes)):
                cls = int(d.cls)
                color = colors(cls if color_mode == "class" else i, True)
                label = None if not labels else self.names[cls]
                if label and conf:
                    label = f"{label} {float(d.conf):.2f}"
                annotator.box_label(d.xyxy.squeeze(), label, color=color)

        if show:
            annotator.show(self.path)
        if save:
            annotator.save(filename)
        return annotator.result()

    def show(self, *args, **kwargs):
        self.plot(show=True, *args, **kwargs)

    def save(self, filename=None, *args, **kwargs):
        if not filename:
            filename = f"results_{Path(self.path).name}"
        self.plot(save=True, filename=filename, *args, **kwargs)
        return filename

    def verbose(self):
        """Return a short text summary."""
        if self.boxes is None:
            return "(no detections), "
        if len(self.boxes) == 0:
            return "(no detections), "
        counts = self.boxes.cls.int().bincount()
        return "".join(f"{n} {self.names[i]}{'s' * (n > 1)}, " for i, n in enumerate(counts) if n > 0)

    def save_txt(self, txt_file, save_conf=False):
        """Save normalized detections to a txt file."""
        if self.boxes is None:
            return
        texts = []
        for d in self.boxes:
            cls = int(d.cls)
            line = (cls, *d.xywhn.view(-1))
            if save_conf:
                line += (float(d.conf),)
            texts.append(("%g " * len(line)).rstrip() % line)
        if texts:
            Path(txt_file).parent.mkdir(parents=True, exist_ok=True)
            with open(txt_file, "a", encoding="utf-8") as f:
                f.write("\n".join(texts) + "\n")

    def save_crop(self, save_dir, file_name=Path("im.jpg")):
        """Save cropped detection regions."""
        if self.boxes is None:
            return
        for d in self.boxes:
            cls = int(d.cls)
            save_one_box(
                d.xyxy,
                self.orig_img.copy(),
                file=Path(save_dir) / self.names[cls] / f"{Path(file_name).stem}.jpg",
                BGR=True,
            )

    def summary(self, normalize=False, decimals=5):
        """Return detections as a list of dictionaries."""
        if self.boxes is None:
            return []
        h, w = self.orig_shape
        data = []
        for row in self.boxes:
            box = row.xyxy.squeeze().reshape(-1, 2)
            if normalize:
                box[:, 0] /= w
                box[:, 1] /= h
            xy = box.reshape(-1).tolist()
            cls = int(row.cls)
            data.append(
                {
                    "name": self.names[cls],
                    "class": cls,
                    "confidence": round(float(row.conf), decimals),
                    "box": {
                        "x1": round(xy[0], decimals),
                        "y1": round(xy[1], decimals),
                        "x2": round(xy[2], decimals),
                        "y2": round(xy[3], decimals),
                    },
                }
            )
        return data

    def to_json(self, normalize=False, decimals=5):
        return json.dumps(self.summary(normalize=normalize, decimals=decimals), indent=2)

    def tojson(self, normalize=False, decimals=5):
        return self.to_json(normalize=normalize, decimals=decimals)


class Boxes(BaseTensor):
    """Detection boxes with xyxy, confidence, class, and optional track id."""

    def __init__(self, boxes, orig_shape) -> None:
        if boxes is None:
            boxes = torch.empty((0, 6))
        if boxes.ndim == 1:
            boxes = boxes[None, :]
        n = boxes.shape[-1]
        assert n in {6, 7}, f"expected 6 or 7 values but got {n}"
        super().__init__(boxes, orig_shape)
        self.is_track = n == 7

    @property
    def xyxy(self):
        return self.data[:, :4]

    @property
    def conf(self):
        return self.data[:, -2]

    @property
    def cls(self):
        return self.data[:, -1]

    @property
    def id(self):
        return self.data[:, -3] if self.is_track else None

    @property
    @lru_cache(maxsize=2)
    def xywh(self):
        return ops.xyxy2xywh(self.xyxy)

    @property
    @lru_cache(maxsize=2)
    def xyxyn(self):
        xyxy = self.xyxy.clone() if isinstance(self.xyxy, torch.Tensor) else np.copy(self.xyxy)
        xyxy[..., [0, 2]] /= self.orig_shape[1]
        xyxy[..., [1, 3]] /= self.orig_shape[0]
        return xyxy

    @property
    @lru_cache(maxsize=2)
    def xywhn(self):
        xywh = ops.xyxy2xywh(self.xyxy)
        xywh[..., [0, 2]] /= self.orig_shape[1]
        xywh[..., [1, 3]] /= self.orig_shape[0]
        return xywh
