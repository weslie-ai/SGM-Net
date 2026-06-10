"""Public SGM-Net API."""

import sys
from pathlib import Path

_VENDOR_ROOT = Path(__file__).resolve().parents[1] / "third_party"
if _VENDOR_ROOT.exists():
    vendor_path = str(_VENDOR_ROOT)
    if vendor_path not in sys.path:
        sys.path.insert(0, vendor_path)

from .losses import ASGRLoss
from .model import SGMNet
from .modules import AGP, GAMSA, SFM

__all__ = ("SGMNet", "SFM", "AGP", "GAMSA", "ASGRLoss")
