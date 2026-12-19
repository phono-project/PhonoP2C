import json

import numpy as np
import pytest
import torch

from dicts_pipeline.dict_experience import accumulate, check_checkpoint, pack, predict
from model.config import build_configs_from_dict
from model.model import PhonoP2CPostModel, PhonoP2CPreModel
from model.wrapper import PhonoP2CTrainWrapper


def test_reject_retrieval_even_without_terms_weights(tmp_path):
    (tmp_path / "pre_model").mkdir()
    config = tmp_path / "pre_model/config.json"
    config.write_text(json.dumps({"layers": [{"term_mhca": True}]}))
    with pytest.raises(ValueError, match="without retrieval"):
        check_checkpoint(tmp_path)
    config.write_text(json.dumps({"layers": [{}]}))
    check_checkpoint(tmp_path)
    (tmp_path / "terms_model").mkdir()
    with pytest.raises(ValueError, match="without retrieval"):
        check_checkpoint(tmp_path)


def test_overlapping_hits_and_cost():
    counts = np.zeros((2, 4, 8))
    hits = np.array([[0, 0, 1, 0, 2], [0, 0, 0, 1, 2], [1, 3, 1, 1, 1]])
    scores = np.array([[1, 0, 2], [1, 1, 13], [0, 0, 1]])
    accumulate(counts, hits, scores, 10)
    accumulate(counts, hits[:0], scores, 10)
    np.testing.assert_equal(counts[0, 0], [2, 4, 1, 2, 2, 1, 15, 12])
    np.testing.assert_equal(counts[1, 3], [1, 1, 1, 1, 1, 1, 13, 10])


def test_teacher_batch_independence(tiny_cfg_dict, tiny_vocab_sizes):
    pre, post = build_configs_from_dict(tiny_cfg_dict, tiny_vocab_sizes)
    model = PhonoP2CTrainWrapper(PhonoP2CPreModel(pre), PhonoP2CPostModel(post),
                                 torch.nn.CrossEntropyLoss(), 0).eval()
    a = dict(prefix_ids=[1], suffix_ids=[1, 2], postfix_ids=[1, 2],
             target_ids=[2, 3], prefix_lengths=0, uncond_target_ids=[-100])
    b = dict(prefix_ids=[1, 3], suffix_ids=[2], postfix_ids=[3],
             target_ids=[4], prefix_lengths=2, uncond_target_ids=[3, 2])
    rows = [(a, []), (b, [(0, 2, True, 0, 1)])]
    *batch, hits = pack(rows)
    assert hits.tolist() == [[0, 2, 1, 2, 1]]
    device = torch.device("cpu")
    expected = np.vstack([predict(model, pack([row])[:-1], device) for row in rows])
    np.testing.assert_allclose(predict(model, batch, device), expected, atol=1e-5)


def test_disjoint_parts():
    from dicts_pipeline.dict_experience import sample_ids

    parts = [sample_ids(60, 20, 77, i) for i in range(3)]
    np.testing.assert_equal(np.sort(np.concatenate(parts)), np.arange(60))
    with pytest.raises(ValueError):
        sample_ids(60, 20, 77, 3)
