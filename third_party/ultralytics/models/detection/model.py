# Adapted detection runtime, AGPL-3.0 license

from ultralytics.engine.model import Model
from ultralytics.models.detection.detect import DetectionPredictor, DetectionTrainer, DetectionValidator
from ultralytics.nn.tasks import DetectionModel


class DetectionRuntime(Model):
    """Detection model adapter used by the SGM-Net runtime."""

    @property
    def task_map(self):
        return {
            "detect": {
                "model": DetectionModel,
                "trainer": DetectionTrainer,
                "validator": DetectionValidator,
                "predictor": DetectionPredictor,
            }
        }
