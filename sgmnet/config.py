"""Programmatic SGM-Net architecture definition."""

from dataclasses import dataclass


@dataclass(frozen=True)
class LayerSpec:
    """Single SGM-Net layer declaration."""

    source: int | list[int]
    repeats: int
    module: str
    args: tuple

    def to_runtime(self):
        source = list(self.source) if isinstance(self.source, list) else self.source
        return [source, self.repeats, self.module, list(self.args)]


def _conv(channels, stride):
    return LayerSpec(-1, 1, "Conv", (channels, 3, stride))


def _sfm(channels, repeats=2, kernel=False, expansion=None):
    args = (channels, kernel) if expansion is None else (channels, kernel, expansion)
    return LayerSpec(-1, repeats, "SFM", args)


def _neck(channels):
    return LayerSpec(-1, 2, "VoVGSCSP", (channels,))


def _upsample():
    return LayerSpec(-1, 1, "nn.Upsample", (None, 2, "nearest"))


def _concat(source):
    return LayerSpec(source, 1, "Concat", (1,))


def _backbone():
    return (
        _conv(64, 2),
        _conv(128, 2),
        _sfm(256, kernel=False, expansion=0.25),
        _conv(256, 2),
        _sfm(512, kernel=False, expansion=0.25),
        _conv(512, 2),
        _sfm(512, kernel=True),
        _conv(1024, 2),
        _sfm(1024, kernel=True),
        LayerSpec(-1, 1, "SPPF", (1024, 5)),
        LayerSpec(-1, 2, "AGP", (1024, 0.5, 1)),
    )


def _head():
    return (
        _upsample(),
        _concat([-1, 6]),
        _neck(512),
        _upsample(),
        _concat([-1, 4]),
        _neck(256),
        LayerSpec(-1, 1, "GSConv", (256, 3, 2)),
        _concat([-1, 13]),
        _neck(512),
        LayerSpec(-1, 1, "GSConv", (512, 3, 2)),
        _concat([-1, 10]),
        _neck(1024),
        LayerSpec([16, 19, 22], 1, "Detect", ("nc",)),
    )


def _runtime_layers(layers):
    return [layer.to_runtime() for layer in layers]


def get_sgmnet_cfg(nc=1):
    """Build a fresh SGM-Net architecture dictionary."""
    return {
        "nc": nc,
        "depth_multiple": 0.50,
        "width_multiple": 0.25,
        "display_name": "SGM-Net",
        "backbone": _runtime_layers(_backbone()),
        "head": _runtime_layers(_head()),
    }
