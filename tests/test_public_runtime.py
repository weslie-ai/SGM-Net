from pathlib import Path

import torch

from sgmnet import AGP, ASGRLoss, GAMSA, SFM, SGMNet
from sgmnet.cli import build_parser
from sgmnet.config import get_sgmnet_cfg
from sgmnet.data import build_data_config
from ultralytics.nn.sgm_modules.components import FDConv


def test_api_exports():
    assert SGMNet.__name__ == "SGMNet"
    assert SFM.__name__ == "SFM"
    assert AGP.__name__ == "AGP"
    assert GAMSA.__name__ == "GAMSA"
    assert ASGRLoss.__name__ == "ASGRLoss"


def test_embedded_config_is_programmatic():
    cfg = get_sgmnet_cfg(nc=1)
    assert cfg["display_name"] == "SGM-Net"
    assert cfg["depth_multiple"] == 0.50
    assert cfg["width_multiple"] == 0.25
    assert "yaml_file" not in cfg
    assert "scales" not in cfg
    assert cfg["backbone"][-1][2] == "AGP"
    assert cfg["head"][-1][2] == "Detect"


def test_sfm_uses_frequency_dynamic_conv_wrapper():
    model = SGMNet()
    sfm = model.model.model[2]
    partial_conv = sfm.m[0].spatial_mixing.partial_conv3
    assert isinstance(partial_conv, FDConv)


def test_dataset_root_config_generation(tmp_path):
    for split in ("train", "valid", "test"):
        (tmp_path / split / "images").mkdir(parents=True)
        (tmp_path / split / "labels").mkdir(parents=True)

    out_file = tmp_path / "generated.yaml"
    result = Path(build_data_config(tmp_path, out_file=out_file))
    text = result.read_text(encoding="utf-8")

    assert "train: train/images" in text
    assert "val: valid/images" in text
    assert "test: test/images" in text
    assert "0: wheat" in text


def test_cli_parser_has_commands():
    parser = build_parser()
    assert parser.parse_args(["predict", "--weights", "checkpoint.pt", "--source", "image.jpg"]).command == "predict"
    assert parser.parse_args(["val", "--weights", "checkpoint.pt", "--data", "data.yaml"]).command == "val"
    assert parser.parse_args(["train", "--data", "data.yaml"]).command == "train"


def test_architecture_forward_smoke_without_pretrained_weights():
    model = SGMNet()
    model.model.eval()
    x = torch.zeros(1, 3, 64, 64)
    with torch.no_grad():
        y = model.model(x)
    pred = y[0] if isinstance(y, tuple) else y

    assert tuple(pred.shape) == (1, 5, 84)
