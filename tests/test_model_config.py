import json
from copy import deepcopy

import pytest
import torch

from model.config import build_configs_from_dict


@pytest.mark.parametrize("part,index,block_type", [
    ("pre_model", 0, "decoder"),
    ("post_model", 1, "mhsa"),
])
def test_block_config_checkpoint_compatibility(
    tmp_path, tiny_cfg_dict, tiny_vocab_sizes, tiny_models, part, index, block_type
):
    model = tiny_models[index].eval()
    model_class = type(model)
    legacy = model.config.to_dict()
    legacy.pop("layers")
    model.save_pretrained(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps(legacy))
    legacy_model, load_info = model_class.from_pretrained(tmp_path, output_loading_info=True)
    assert not load_info["missing_keys"]
    assert not load_info["unexpected_keys"]

    yaml_config = deepcopy(tiny_cfg_dict)
    spec = yaml_config[part]
    spec["attn_config"] = {
        key: spec.pop(key)
        for key in ("mhsa_heads", "attn_dim", "mhca_heads", "mhca_attn_dim")
        if key in spec
    }
    spec["layers"] = [{"type": block_type}, {}]
    spec.pop("mhsa_layers")
    explicit_model = model_class(build_configs_from_dict(yaml_config, tiny_vocab_sizes)[index]).eval()
    explicit_model.load_state_dict(legacy_model.state_dict(), strict=True)
    ids = torch.tensor([[1, 2, 3]])
    with torch.inference_mode():
        torch.testing.assert_close(explicit_model(ids)[0], legacy_model(ids)[0], rtol=0, atol=0)

    spec["layers"].append({"ffn_dim": 48})
    changed_model = model_class(build_configs_from_dict(yaml_config, tiny_vocab_sizes)[index])
    changed_path = tmp_path / "changed"
    changed_model.save_pretrained(changed_path)
    reloaded, load_info = model_class.from_pretrained(changed_path, output_loading_info=True)
    assert not load_info["missing_keys"]
    assert not load_info["unexpected_keys"]
    assert reloaded.config.mhsa_layers == 3
    assert reloaded.layers[2]["ffn"].up_proj.out_features == 48


def test_encoder_preserves_sample_boundaries(tiny_models):
    model = tiny_models[1]
    model.gradient_checkpointing = True
    ids = torch.tensor([1, 2, 3, 4, 5, 6])
    lengths = [1, 3, 2]
    offsets = torch.tensor([0, 1, 4, 6])
    actual, mask = model(ids, offsets, min_seqlen=1, max_seqlen=3)
    with torch.no_grad():
        independent = [model(sample[None, :]) for sample in ids.split(lengths)]
    torch.testing.assert_close(actual, torch.cat([hidden[0] for hidden, _ in independent]))
    torch.testing.assert_close(mask, torch.cat([valid[0] for _, valid in independent]))
    actual.square().mean().backward()
    grad = model.layers[0]["ffn"].up_proj.weight.grad
    assert grad is not None and torch.isfinite(grad).all()
