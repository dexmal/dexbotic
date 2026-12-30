import json

import pytest
import torch
from safetensors.torch import save_file

from dexbotic.model.gr00tsonic.gr00tsonic_arch import load_pretrained_gr00t


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Linear(2, 2)


def write_checkpoint(ckpt_dir, shard_name):
    """Write a sharded checkpoint whose index file refers to ``shard_name``."""
    state = {"weight": torch.full((2, 2), 3.0), "bias": torch.full((2,), 4.0)}
    ckpt_dir.mkdir()
    shard = ckpt_dir / shard_name
    shard.parent.mkdir(exist_ok=True)
    save_file(state, str(shard))
    index = {"weight_map": {name: shard_name for name in state}}
    (ckpt_dir / "model.safetensors.index.json").write_text(json.dumps(index))


def assert_loaded(model):
    assert torch.all(model.model.weight == 3.0)
    assert torch.all(model.model.bias == 4.0)


@pytest.mark.parametrize("shard_name", ["model-00001-of-00001.safetensors", "sub/a.safetensors"])
def test_loads_sharded_checkpoint(tmp_path, shard_name):
    write_checkpoint(tmp_path / "ckpt", shard_name)
    model = TinyModel()
    load_pretrained_gr00t(model, str(tmp_path / "ckpt"), verbose=False)
    assert_loaded(model)


@pytest.mark.parametrize("ckpt_path", [".", "./", "../ckpt"])
def test_loads_from_relative_directory(tmp_path, monkeypatch, ckpt_path):
    write_checkpoint(tmp_path / "ckpt", "model-00001-of-00001.safetensors")
    monkeypatch.chdir(tmp_path / "ckpt")
    model = TinyModel()
    load_pretrained_gr00t(model, ckpt_path, verbose=False)
    assert_loaded(model)


@pytest.mark.parametrize("ckpt_path", [".", "../ckpt", None])
@pytest.mark.parametrize("shard_name", ["../outside.safetensors", "sub/../../outside.safetensors", None])
def test_rejects_shard_outside_checkpoint(tmp_path, monkeypatch, ckpt_path, shard_name):
    # None stands for the absolute path.
    write_checkpoint(tmp_path / "ckpt", "sub/a.safetensors")
    outside = tmp_path / "outside.safetensors"
    save_file({"weight": torch.zeros(2, 2), "bias": torch.zeros(2)}, str(outside))
    index = {"weight_map": {"weight": shard_name or str(outside)}}
    (tmp_path / "ckpt" / "model.safetensors.index.json").write_text(json.dumps(index))
    monkeypatch.chdir(tmp_path / "ckpt")
    with pytest.raises(ValueError, match="points outside"):
        load_pretrained_gr00t(TinyModel(), ckpt_path or str(tmp_path / "ckpt"), verbose=False)
