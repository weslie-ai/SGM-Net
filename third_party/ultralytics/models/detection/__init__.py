# Adapted detection runtime, AGPL-3.0 license

from ultralytics.models.detection import detect

from .model import DetectionRuntime

__all__ = ("detect", "DetectionRuntime")
