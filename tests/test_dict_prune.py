import csv

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from omegaconf import OmegaConf

from dicts_pipeline.dict_prune import run_dict_prune


def test_uncapped_thresholds_and_stable_order(tmp_path):
    dest = tmp_path / "out"
    cfg = OmegaConf.create(dict(stats_dir=str(tmp_path), output_dir=str(dest),
                                pruning=dict(min_retrieved_count=100, min_match_rate=0.001)))
    stats = pa.table(dict(term_id=list(range(5)), retrieved_count=[99, 100, 1000, 1001, 0],
                          matched_count=[0, 0, 1, 1, 0], selected_count=[0]*5,
                          word=["甲", "乙", "丙", "丁", "戊"], pinyin=["jia", "yi", "bing", "ding", "wu"]))
    pq.write_table(stats, tmp_path / "stats.parquet")
    run_dict_prune(cfg)
    with (dest / "dict.csv").open(encoding="utf-8", newline="") as file:
        assert list(csv.reader(file)) == [
            ["word", "pinyin"], ["甲", "jia"], ["丙", "bing"], ["戊", "wu"]]
    assert pq.read_table(dest / "removed.parquet").equals(stats.take([1, 3]))
    with pytest.raises(FileExistsError):
        run_dict_prune(cfg)


def test_empirical_pruning_filters_only_full_before_limit(tmp_path, tokenizer):
    import hashlib
    import json
    from dicts_pipeline.dict_prune import run_empirical_prune
    from dicts_pipeline.term_retrieval import TermDictionary

    base = tmp_path / "base"
    base.mkdir()
    source = base / "dict.csv"
    source.write_text("word,pinyin\n中国人民,zhong guo ren min\n中国人,zhong guo ren\n中国,zhong guo\n")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    (tmp_path / "metadata.json").write_text(json.dumps(dict(
        dataset=dict(dict_dir=str(base)), sha256={str(source): digest}, task=dict(checkpoint="teacher")
    )))
    pq.write_table(pa.table(dict(
        word=["中国人民", "中国人", "中国"], pinyin=["zhong guo ren min", "zhong guo ren", "zhong guo"],
        full_matched_count=[10, 9, 10], full_matched_tokens=[40, 27, 20], full_capped_nll=[0.4, 0., 0.21]
    )), tmp_path / "stats.parquet")
    out = tmp_path / "out"
    cfg = OmegaConf.create(dict(dataset=dict(dict_dir=str(base), extended_dict_dir=str(base)),
                                task=dict(stats_dir=str(tmp_path), output_dir=str(out),
                                          min_full_matches=10, max_full_mean_nll=0.01)))
    run_empirical_prune(cfg)
    for folder in (out, out / "extended"):
        index = TermDictionary(folder, tokenizer, max_terms=1, max_sequence_length=256,
                               order="length_desc", abbreviation_max_word_length=3)
        assert index.disabled_full_count == 1
        assert index.recall("", ["zhong", "guo", "ren", "min"])[0].term_id == 1
        assert index.recall("", ["zhong", "guo"])[0].term_id == 2
        assert index.recall("", ["z", "g", "r", "m"])[0].term_id == 0
        assert index.recall("中国", ["ren", "min"])[0].term_id == 0
        assert index.recall("中国", ["r", "m"])[0].term_id == 0
    with pytest.raises(FileExistsError):
        run_empirical_prune(cfg)
