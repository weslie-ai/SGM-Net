# Adapted SGM-Net runtime, AGPL-3.0 license
"""Minimal runtime configuration helpers for SGM-Net."""

from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Union

from ultralytics.utils import (
    DEFAULT_CFG_DICT,
    LOGGER,
    RANK,
    ROOT,
    RUNS_DIR,
    TESTS_RUNNING,
    IterableSimpleNamespace,
    yaml_load,
)

MODES = {"train", "val", "predict"}
TASKS = {"detect"}
TASK2DATA = {"detect": None}

CFG_FLOAT_KEYS = {
    "warmup_epochs",
    "box",
    "cls",
    "dfl",
    "degrees",
    "shear",
    "time",
    "workspace",
    "batch",
}
CFG_FRACTION_KEYS = {
    "dropout",
    "lr0",
    "lrf",
    "momentum",
    "weight_decay",
    "warmup_momentum",
    "warmup_bias_lr",
    "label_smoothing",
    "hsv_h",
    "hsv_s",
    "hsv_v",
    "translate",
    "scale",
    "perspective",
    "flipud",
    "fliplr",
    "bgr",
    "mosaic",
    "mixup",
    "copy_paste",
    "conf",
    "iou",
    "fraction",
}
CFG_INT_KEYS = {
    "epochs",
    "patience",
    "workers",
    "seed",
    "close_mosaic",
    "mask_ratio",
    "max_det",
    "vid_stride",
    "line_width",
    "nbs",
    "save_period",
}
CFG_BOOL_KEYS = {
    "save",
    "exist_ok",
    "verbose",
    "deterministic",
    "single_cls",
    "rect",
    "cos_lr",
    "overlap_mask",
    "val",
    "save_json",
    "save_hybrid",
    "half",
    "dnn",
    "plots",
    "show",
    "save_txt",
    "save_conf",
    "save_crop",
    "save_frames",
    "show_labels",
    "show_conf",
    "visualize",
    "augment",
    "agnostic_nms",
    "retina_masks",
    "show_boxes",
    "keras",
    "optimize",
    "int8",
    "dynamic",
    "simplify",
    "nms",
    "profile",
    "multi_scale",
}


def cfg2dict(cfg):
    """Convert a YAML path, namespace, or mapping into a dictionary."""
    if isinstance(cfg, (str, Path)):
        return yaml_load(cfg)
    if isinstance(cfg, SimpleNamespace):
        return vars(cfg)
    return dict(cfg or {})


def check_dict_alignment(base: Dict, custom: Dict, e=None):
    """Raise a concise error if a custom configuration contains unknown keys."""
    unknown = sorted(set(custom) - set(base))
    if unknown:
        names = ", ".join(unknown)
        raise SyntaxError(f"Unknown configuration option(s): {names}") from e


def get_cfg(cfg: Union[str, Path, Dict, SimpleNamespace] = DEFAULT_CFG_DICT, overrides: Dict = None):
    """Merge runtime configuration and return an attribute namespace."""
    cfg = cfg2dict(cfg)
    if overrides:
        overrides = cfg2dict(overrides)
        if "save_dir" not in cfg:
            overrides.pop("save_dir", None)
        check_dict_alignment(cfg, overrides)
        cfg = {**cfg, **overrides}

    for key in "project", "name":
        if key in cfg and isinstance(cfg[key], (int, float)):
            cfg[key] = str(cfg[key])

    if cfg.get("name") == "model":
        cfg["name"] = cfg.get("model", "").split(".")[0]
        LOGGER.warning(f"WARNING: 'name=model' automatically updated to 'name={cfg['name']}'.")

    check_cfg(cfg)
    return IterableSimpleNamespace(**cfg)


def check_cfg(cfg, hard=True):
    """Validate common runtime configuration value types."""
    for key, value in cfg.items():
        if value is None:
            continue
        if key in CFG_FLOAT_KEYS and not isinstance(value, (int, float)):
            if hard:
                raise TypeError(f"'{key}' must be an int or float, not {type(value).__name__}.")
            cfg[key] = float(value)
        elif key in CFG_FRACTION_KEYS:
            if not isinstance(value, (int, float)):
                if hard:
                    raise TypeError(f"'{key}' must be an int or float, not {type(value).__name__}.")
                value = cfg[key] = float(value)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"'{key}' must be between 0.0 and 1.0.")
        elif key in CFG_INT_KEYS and not isinstance(value, int):
            if hard:
                raise TypeError(f"'{key}' must be an int, not {type(value).__name__}.")
            cfg[key] = int(value)
        elif key in CFG_BOOL_KEYS and not isinstance(value, bool):
            if hard:
                raise TypeError(f"'{key}' must be a bool, not {type(value).__name__}.")
            cfg[key] = bool(value)


def get_save_dir(args, name=None):
    """Return the output directory for a training, validation, or prediction run."""
    if getattr(args, "save_dir", None):
        return Path(args.save_dir)

    from ultralytics.utils.files import increment_path

    root = (ROOT.parent / "tests/tmp/runs") if TESTS_RUNNING else RUNS_DIR
    project = Path(args.project) if args.project else root / args.task
    run_name = name or args.name or args.mode
    return increment_path(project / run_name, exist_ok=args.exist_ok if RANK in {-1, 0} else True)


def entrypoint(*args, **kwargs):
    """Use the SGM-Net command-line entry points."""
    raise RuntimeError("Use `python train.py`, `python val.py`, or the `sgmnet` command.")
