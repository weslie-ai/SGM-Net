"""Dataset configuration helpers for SGM-Net."""

from pathlib import Path


DEFAULT_NAMES = ("wheat",)

_TRAIN_CANDIDATES = ("train/images", "images/train", "train")
_VAL_CANDIDATES = ("val/images", "valid/images", "images/val", "images/valid", "val", "valid")
_TEST_CANDIDATES = ("test/images", "images/test", "test")


def _find_split(root, candidates, required=True):
    for item in candidates:
        path = root / item
        if path.exists():
            return item.replace("\\", "/")
    if required:
        tried = ", ".join(candidates)
        raise FileNotFoundError(f"Could not find a dataset split under '{root}'. Tried: {tried}")
    return None


def _format_names(names):
    lines = ["names:"]
    for i, name in enumerate(names):
        lines.append(f"  {i}: {name}")
    return "\n".join(lines)


def build_data_config(root, names=DEFAULT_NAMES, out_file=None):
    """Create a generated data.yaml from a dataset root directory."""
    root = Path(root).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Dataset root not found: {root}")

    train = _find_split(root, _TRAIN_CANDIDATES)
    val = _find_split(root, _VAL_CANDIDATES)
    test = _find_split(root, _TEST_CANDIDATES, required=False)

    out_file = Path(out_file or Path.cwd() / ".sgmnet" / "data.yaml").resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        f"path: {root.as_posix()}",
        f"train: {train}",
        f"val: {val}",
    ]
    if test:
        lines.append(f"test: {test}")
    lines.extend([f"nc: {len(names)}", _format_names(names), ""])
    out_file.write_text("\n".join(lines), encoding="utf-8")
    return str(out_file)


def resolve_data_config(data=None, root=None, names=DEFAULT_NAMES):
    """Return a data.yaml path, accepting either an existing YAML or a dataset root."""
    source = root or data
    if source is None:
        raise ValueError("Set DATA to a data.yaml path or DATA_ROOT to a dataset root directory.")

    path = Path(source).expanduser()
    if path.suffix.lower() in {".yaml", ".yml"}:
        if not path.exists():
            raise FileNotFoundError(f"Data config not found: {path}")
        return str(path.resolve())

    return build_data_config(path, names=names)
