import csv

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from omegaconf import OmegaConf

from datasets_pipeline.dict_prune import run_dict_prune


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
