"""Preprocessor tests: segmentation modes, flat format, freq counting, val."""



# --------------------------------------------------------------------------
# Segmentation modes
# --------------------------------------------------------------------------
def test_segment_char_mode(tokenizer_no_freq):
    from datasets_pipeline.preprocessor import segment_text
    from datasets_pipeline.constants import CHINESE_LABEL

    segs, labels, seg_pinyin = segment_text("今天天气很好", tokenizer_no_freq,
                                            mode="char")
    assert segs == ["今", "天", "天", "气", "很", "好"]
    assert labels == [CHINESE_LABEL] * 6
    assert len(seg_pinyin) == 6
    for nested in seg_pinyin:
        assert len(nested) == 1
        assert len(nested[0]) >= 1


def test_segment_word_mode(tokenizer_no_freq):
    from datasets_pipeline.preprocessor import segment_text
    from datasets_pipeline.constants import CHINESE_LABEL

    segs, labels, seg_pinyin = segment_text("今天天气很好", tokenizer_no_freq,
                                            mode="word")
    assert "".join(segs) == "今天天气很好"
    assert labels == [CHINESE_LABEL] * len(segs)
    assert all(len(py) == len(seg) for seg, py in zip(segs, seg_pinyin))


def test_char_mode_keeps_word_pronunciation(tokenizer_no_freq):
    """In char mode jieba/pypinyin still disambiguate within the run."""
    from datasets_pipeline.preprocessor import segment_text

    segs, labels, seg_pinyin = segment_text("长大以后", tokenizer_no_freq,
                                            mode="char")
    # 长 inside the word "长大" reads "zhang" (not the default "chang")
    assert segs[0] == "长"
    assert "zhang" in seg_pinyin[0][0]


def test_pause_and_non_chinese_runs(tokenizer_no_freq):
    from datasets_pipeline.preprocessor import segment_text
    from datasets_pipeline.constants import PAUSE_LABEL, NON_CHINESE_LABEL

    # note: segment_text expects NFKC-normalized text (half-width punctuation)
    segs, labels, _ = segment_text("你好朋友,world你好啊", tokenizer_no_freq,
                                   max_non_chinese_len=16, mode="char")
    assert "," in segs
    assert labels[segs.index(",")] == PAUSE_LABEL
    assert "world" in segs
    assert labels[segs.index("world")] == NON_CHINESE_LABEL


def test_long_non_chinese_run_dropped(tokenizer_no_freq):
    from datasets_pipeline.preprocessor import segment_text

    segs, labels, _ = segment_text("你好AAAAAA你好", tokenizer_no_freq,
                                   max_non_chinese_len=4, mode="char")
    assert all("A" not in s for s in segs)


# --------------------------------------------------------------------------
# Flat sample format
# --------------------------------------------------------------------------
def test_flat_sample_format(tokenizer_no_freq):
    from datasets_pipeline.preprocessor import process_raw_text
    from datasets_pipeline.constants import CHINESE_LABEL

    sampling = {
        "truncation_len_min": 8, "truncation_len_max": 16,
        "max_text_len": 24, "ban_text_len": 32,
        "min_chinese_ratio": 0.5,
    }
    samples = process_raw_text("今天天气很好，我们出去散步。", tokenizer_no_freq,
                               sampling, 16, "char")
    assert samples
    for s in samples:
        pinyin_flat = s["pinyin_list"]
        n_chinese = sum(len(seg) for seg, lab in zip(s["text_list"], s["labels"])
                        if lab == CHINESE_LABEL)
        assert isinstance(pinyin_flat, list)
        assert all(isinstance(py, str) for py in pinyin_flat)
        assert len(pinyin_flat) == n_chinese


def test_word_mode_flat_format(tokenizer_no_freq):
    from datasets_pipeline.preprocessor import process_raw_text
    from datasets_pipeline.constants import CHINESE_LABEL

    sampling = {
        "truncation_len_min": 8, "truncation_len_max": 16,
        "max_text_len": 24, "ban_text_len": 32,
        "min_chinese_ratio": 0.5,
    }
    samples = process_raw_text("今天天气很好，我们出去散步。", tokenizer_no_freq,
                               sampling, 16, "word")
    assert samples
    for s in samples:
        pinyin_flat = s["pinyin_list"]
        n_chinese = sum(len(seg) for seg, lab in zip(s["text_list"], s["labels"])
                        if lab == CHINESE_LABEL)
        assert len(pinyin_flat) == n_chinese
