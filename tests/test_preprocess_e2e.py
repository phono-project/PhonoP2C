import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from datasets_pipeline.preprocessor import run_preprocess
from datasets_pipeline.loader import Training, Evaluation, balance
from datasets_pipeline.storage import Shards
from dicts_pipeline.term_retrieval import TermDictionary
from tokenizer import P2CTokenizer


def tiny_config(tmp_path):
    with initialize_config_dir(
        version_base=None, config_dir=str(Path(__file__).resolve().parents[1] / "config")
    ):
        cfg = compose(config_name="config", overrides=["task=preprocess"])
    pc = cfg.preprocess
    pc.root = str(tmp_path)
    pc.workers = 1
    pc.shard_bytes = 8192
    pc.reference_dict = str(tmp_path)
    pc.split = {"val": 0.3, "test": 0.2}
    pc.validation.general = 20
    pc.validation.test_scale = 0.5
    pc.validation.beam_fraction = 0.5
    pc.validation.retrieval = dict(empty=4, wrong=2, rare=3, common=2, homophone=1, boundary=1)
    pc.validation.generalization = dict(in_vocab=1, oov=1)
    pc.validation.max_reserve_occurrences = 100
    cfg.dataset.dataset_dir = str(tmp_path / "v3")
    cfg.dataset.shuffle.window_batches = 2
    cfg.dataset.shuffle.max_steps = 6
    return cfg


def sources(root):
    (root / "dict.csv").write_text("word,pinyin\n中国,zhong guo\n中国人民,zhong guo ren min\n学习,xue xi\n")
    for j, src in enumerate(["LCCC", "MMC", "zhihu-kol", "IC2"]):
        path = root / src
        if src == "IC2":
            path = path / "education/chinese/high"
        path.mkdir(parents=True)
        rows = [f"{src}{i}，今天我们学习中文，天气很好。" for i in range(180)]
        if j < 2:
            (path / "s.jsonl").write_text("".join(json.dumps([r]) + "\n" for r in rows))
        else:
            cols = {"text": rows} if j == 3 else {"INSTRUCTION": rows, "RESPONSE": ["你好"] * len(rows)}
            pq.write_table(pa.table(cols), path / "s.parquet")


def test_v3_pipeline(tmp_path):
    cfg = tiny_config(tmp_path)
    sources(tmp_path)
    report = run_preprocess(cfg)
    root = Path(cfg.dataset.dataset_dir)
    assert report["train_rows"] > 0
    assert report["shortages"]["val"]["oov"] == 1
    assert not (root / "groups.db").exists()
    tok = P2CTokenizer.from_config(cfg.dataset.vocabs_config)
    tok.load_character_pinyin_frequency(root / "frequency.json")
    assert "学" in tok.character_pinyin_frequency
    di = TermDictionary(tmp_path, tok, **cfg.dataset.term_retrieval)
    groups = set(r["group"] for r in Shards(root / "train"))
    for split in ("val", "test"):
        for path in sorted((root / split).iterdir()):
            ds = Evaluation(path, tok, di)
            other = {r["group"] for r in ds.data}
            assert groups.isdisjoint(other)
            groups |= other
            assert sum(r["beam"] for r in ds.data) == round(len(ds) * 0.5)
            for item in ds:
                assert 0 < len(item["target_ids"]) == len(item["postfix_ids"]) <= 32
                assert item["target_ids"] in item["meta"]["references"]
    train = Training(OmegaConf.to_container(cfg.dataset, resolve=True), tok, di, 4)
    train.set_epoch(1)
    batches = list(train)
    assert len(batches) == 6 and all(len(b) == 4 for b in batches)
    train.set_epoch(1, skip=3)
    assert list(train) == batches[3:]
    assert len(set(np.concatenate(train.orders))) == len(train) * 4
    with pytest.raises(FileExistsError):
        run_preprocess(cfg)


def test_balanced_permutation():
    order = balance([(i // 4, i // 4, 1, 1) for i in range(32)], 4, np.random.default_rng(123))
    assert sorted(order.ravel()) == list(range(32))
    for b in order:
        assert sorted(b // 4) == list(range(8))


def test_reservations_filter_whole_training_group(tmp_path, monkeypatch):
    from datasets_pipeline.corpus import Corpus

    cfg = tiny_config(tmp_path)
    cfg.preprocess.external_terms = str(tmp_path / "terms.txt")
    (tmp_path / "terms.txt").write_text("深度学习\n")
    cfg.preprocess.validation.general = 0
    cfg.preprocess.validation.no_context_prob = 1.0
    cfg.preprocess.validation.test_scale = 0.0
    sources(tmp_path)
    original = Corpus.freeze

    def freeze(self):
        original(self)
        self.db.execute("UPDATE docs SET split='train'")
        for i, (word, split) in enumerate(
            [
                ("中国人民", "val"),
                ("深度学习", "val"),
                ("中国人民\n不应混入", "train"),
                ("深度学习\n隐藏上文", "train"),
            ]
        ):
            self.db.execute(
                "INSERT INTO docs(src,domain,gid,body,split,prob) VALUES('MMC','',?,?,?,1)",
                (str(i + 1), word, split),
            )

    monkeypatch.setattr(Corpus, "freeze", freeze)
    report = run_preprocess(cfg)
    assert report["training"]["excluded_groups"] == 2
    root = Path(cfg.dataset.dataset_dir)
    assert json.loads((root / "reserved.json").read_text()) == {"中国人民": "val", "深度学习": "val"}
    assert not {3, 4}.intersection(row["group"] for row in Shards(root / "train"))
    assert {r["bucket"] for r in Shards(root / "val/generalization")} == {"in_vocab", "oov"}


def test_near_duplicate_grouping(tmp_path):
    from datasets_pipeline.corpus import Corpus

    cfg = OmegaConf.to_container(tiny_config(tmp_path).preprocess)
    db = Corpus(tmp_path / "groups", cfg)
    doc = "".join(chr(0x4E00 + i) for i in range(250))
    for i, text in enumerate([doc, doc, doc + "甲", "你好", "你好啊"]):
        db.add(str(i), "", i, [text], 1)
    db.freeze()
    assert db.db.execute("SELECT count(*) FROM docs WHERE parent IS NULL").fetchone()[0] == 3
    db.db.close()


def test_length_limit_and_clean_pinyin(tokenizer):
    import random
    from datasets_pipeline.dataset import _select_suffix
    from datasets_pipeline.preprocessor import process_raw_text

    text = "中国人民" * 60
    cfg = dict(
        truncation_len_min=16, truncation_len_max=64, max_text_len=72, ban_text_len=96, min_chinese_ratio=0.5
    )
    rows = process_raw_text(text, tokenizer, cfg, 16)
    assert "".join("".join(r["text_list"]) for r in rows) == text
    for r in rows:
        for no_context in (0, 1):
            x, y, p = _select_suffix(
                r["text_list"],
                r["pinyin_list"],
                r["labels"],
                dict(no_context_prob=no_context, forward_prob=0),
                0,
                random.Random(12),
            )
            assert 0 < len(y) == len(p) <= 32
            assert p == [{"中": "zhong", "国": "guo", "人": "ren", "民": "min"}[c] for c in y]
            if no_context:
                assert not x


def test_pair_metrics():
    from metrics.retrieval import update, scores

    counts = {}
    row = dict(bucket="rare", source="IC2", industry="law", start=0, end=1, references=[[1], [2]])
    update(counts, row, [[1]], [1], [2], True, 0, 0)
    update(counts, row, [[2]], [1], [1], False, 0, 0)
    update(counts, row, [[2]], [1], [2], False, 0, 0)
    m = scores(counts, 1)
    assert m["Beam-Top1"] == m["Term-Recall"] == m["Retrieval-Harm"] == 1 / 3
    assert m["Retrieval-Gain"] == 0 and m["MultiRef-TopK"] == 1


def test_multiworker_cursor_and_quotas(tmp_path):
    import torch

    cfg = tiny_config(tmp_path)
    sources(tmp_path)
    cfg.preprocess.external_terms = None
    cfg.preprocess.workers = 2
    run_preprocess(cfg)
    tok = P2CTokenizer.from_config(cfg.dataset.vocabs_config)
    settings = OmegaConf.to_container(cfg.dataset, resolve=True)
    train = Training(settings, tok, None, 8)

    def ids(skip):
        train.set_epoch(0, skip)
        return [
            [(r["full_prefix_ids"], r["postfix_ids"]) for r in batch]
            for batch in torch.utils.data.DataLoader(
                train, batch_size=None, num_workers=2, multiprocessing_context="fork"
            )
        ]

    original = ids(0)
    for skip in (1, 3, 5):
        assert ids(skip) == original[skip:]
    before = train.counts.copy()
    train.record(before * np.array([1, 2, 3, 4]))
    train.finish_epoch()
    train.set_epoch(1)
    assert np.array_equal(train.offsets, before % train.size)
    assert train.counts.sum() == before.sum()
    assert np.all(train.counts <= train.size)
    assert np.all(np.diff(train.bounds, axis=0).sum(axis=1) == 16)


def test_extended_comparison_uses_default_as_baseline():
    from metrics.retrieval import update, scores

    counts = {}
    row = dict(bucket="oov_rare", source="IC2", industry="law", start=1, end=3, references=[[1, 2, 3]])
    default = [[1, 2, 4], [5, 2, 3]]
    extended = [[5, 2, 3], [1, 2, 3]]
    update(counts, row, default, [1, 2, 3], [1, 2, 3], False, 0, 0)
    update(counts, row, extended, [1, 2, 3], default[0], True, 0, 0, namespace="extended")
    m = scores(counts, 2)
    assert m["Term-Gain"] == -1 and m["Term-ACC@2-beam"] == 1
    assert m["extended/bucket/oov_rare/Term-Gain"] == 1
    assert m["extended/Retrieval-Gain"] == 0 and m["extended/S-ACC@2-beam"] == 1
    assert m["Term-Recall"] == 0 and m["extended/Term-Recall"] == 1


def test_dashboard_limits_and_baselines():
    from metrics.retrieval import dashboard

    details = {
        "conditional_loss": 1.0, "ACC": 0.9, "S-ACC": 0.8, "S-ACC@2-beam": 0.85,
        "Retrieval-Gain": 0.1, "Retrieval-Harm": 0.03,
        "Term-ACC": 0.7, "Term-Gain": 0.2, "bucket/wrong/Retrieval-Harm": 0.07,
        "bucket/in_vocab/Term-Gain": 0.4, "bucket/oov_rare/Term-ACC": 0.5,
        "bucket/oov_rare/Term-Gain": -0.2, "extended/bucket/oov_rare/Term-Gain": 0.15,
        "industry/law/ACC": 0.6, "source/MMC/ACC": 0.3, "extra": 1,
    }
    online = {}
    for suite in ("general", "retrieval", "generalization"):
        online.update(dashboard(suite, details, 2))
    assert len(online) == 13
    assert online["val/S-ACC@2-beam"] == 0.85
    assert online["retrieval/Wrong-Harm"] == 0.07
    assert online["generalization/OOV-Extended-Term-Gain"] == 0.15
    assert dashboard("general", {"ACC": 0.9}, 3) == {"val/ACC": 0.9}
