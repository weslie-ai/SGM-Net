"""SGM-Net model entry point."""

from torch import nn

from .config import get_sgmnet_cfg
from ._runtime import DEFAULT_CFG_DICT, RANK, DetectionEngine, callbacks


class SGMNet(DetectionEngine):
    """Paper-facing SGM-Net interface.

    By default, this builds the embedded SGM-Net architecture and can load a
    local SGM-Net checkpoint when a checkpoint path is provided.
    """

    def __init__(self, model=None, task="detect", verbose=False, nc=1):
        if model is None or isinstance(model, dict):
            cfg = get_sgmnet_cfg(nc=nc) if model is None else model
            self._new_from_config(cfg, task=task, verbose=verbose)
        else:
            super().__init__(model=model, task=task, verbose=verbose)

    def _new_from_config(self, cfg, task="detect", verbose=False):
        nn.Module.__init__(self)
        self.callbacks = callbacks.get_default_callbacks()
        self.predictor = None
        self.model = None
        self.trainer = None
        self.ckpt = None
        self.cfg = "sgmnet"
        self.ckpt_path = None
        self.overrides = {}
        self.metrics = None
        self.task = task

        self.model = self.task_map[self.task]["model"](cfg, verbose=verbose and RANK == -1)
        self.overrides["model"] = self.cfg
        self.overrides["task"] = self.task
        self.model.args = {**DEFAULT_CFG_DICT, **self.overrides}
        self.model.task = self.task
        self.model_name = self.cfg
