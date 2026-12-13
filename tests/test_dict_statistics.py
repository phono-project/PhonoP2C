import numpy as np
import pyarrow.parquet as pq

from datasets_pipeline.dict_statistics import classify, partitions, save
from datasets_pipeline.term_retrieval import TermHit


def test_classify_preserves_boundary_and_truncation():
    hits = [
        TermHit(0, [2, 3], [10, 11], 1),
        TermHit(1, [1, 2], [9, 10], 0),
        TermHit(2, [1], [9], 0),
        TermHit(3, [2, 4], [10, 11], 1),
    ]
    limits = dict(max_terms=2, max_sequence_length=4)
    args = (hits, [1, 2, 3], [False, False, True], [4, 2, 2, 4])
    assert list(classify(*args, limits)) == [
        (0, 3, True, 2, True), (1, 0, True, 2, False),
        (2, 2, True, 1, False), (3, 3, False, 2, False),
    ]
    limits.update(max_sequence_length=256)
    assert [v[-1] for v in classify(*args, limits)] == [True, True, False, False]


def test_sampling_independent_of_worker_count():
    shards = [{"samples": n} for n in [7, 1, 16, 5]]
    def sample(workers):
        jobs = partitions(shards, dict(num_samples=18, seed=42), workers)
        return [(i, int(j)) for worker in jobs for i, _, ids in worker for j in ids]
    assert len(set(sample(1))) == 18
    assert sorted(sample(3)) == sample(1)


def test_stats_aggregate_modes_and_count_shared_text(tmp_path):
    data = np.zeros((2, 25), dtype=np.int64)
    data[0, -1] = 6
    data[0, :6] = [3, 2, 6, 2, 1, 4]
    data[0, 12:18] = [1, 1, 1, 1, 1, 1]
    path = tmp_path / "stats.parquet"
    totals = save(path, data, ["重重"] * 2, ["chong chong", "zhong zhong"], [0, 0])
    a, b = pq.read_table(path).to_pylist()
    assert a["corpus_count"] == b["corpus_count"] == 6
    assert a["retrieved_count"] == totals["retrieved_count"] == 4
    assert a["selected_token_cost"] == 5
    assert a["boundary_full_token_cost"] == 1
    assert b["retrieved_count"] == 0


def test_selected_matches_training_transform(tmp_path, tokenizer):
    import json
    import random
    from datasets_pipeline.dataset import transform_pinyin_predict_train
    from datasets_pipeline.dict_statistics import scan
    from datasets_pipeline.term_retrieval import TermDictionary

    (tmp_path / "dict.csv").write_text(
        "word,pinyin\n中国,zhong guo\n中国人,zhong guo ren\n国人,guo ren\n",
        encoding="utf-8",
    )
    cfg = dict(augmentation=dict(heteronym_confusion=0., drop_last_vowel=0.3),
               online_policy=dict(strategy="golden-sequence"),
               term_retrieval=dict(max_terms=1, max_sequence_length=3,
                                   order="length_desc", abbreviation_max_word_length=3))
    normal = TermDictionary(tmp_path, tokenizer, **cfg["term_retrieval"])
    uncapped = TermDictionary(tmp_path, tokenizer, **dict(cfg["term_retrieval"],
                                                         max_terms=100, max_sequence_length=256))
    row = dict(text_list=list("中国人中国"), labels=[1]*5,
               pinyin_list=json.dumps("zhong guo ren zhong guo".split()))
    data = np.zeros((3, 4, 6), dtype=np.int64)
    corpus = np.zeros(3, dtype=np.int64)
    state = random.getstate()
    try:
        random.seed(15)
        scan([row]*20, cfg, 0, uncapped, [2, 3, 2], {"中国": 0, "中国人": 1, "国人": 2}, data, corpus)
        random.seed(15)
        transformed = transform_pinyin_predict_train(
            {k: [v]*20 for k, v in row.items()}, tokenizer, cfg["augmentation"],
            cfg["online_policy"], 0, normal)
    finally:
        random.setstate(state)
    expected = [hit.term_id for hits in transformed["retrieval_terms"] for hit in hits]
    assert expected
    np.testing.assert_array_equal(data[:, :, 3].sum(1), np.bincount(expected, minlength=3))
    assert corpus.tolist() == [40, 20, 20]
