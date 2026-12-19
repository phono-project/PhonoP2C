"""Build a word-to-pinyin CSV from the THUOCL and Rime-format dictionaries."""

import csv
from collections.abc import Iterator
from pathlib import Path
from tempfile import NamedTemporaryFile
from unicodedata import name

from hydra.utils import to_absolute_path
from omegaconf import DictConfig
from pypinyin import Style, lazy_pinyin


def _read_words(source: Path) -> Iterator[str]:
    # utf-8-sig also handles the BOM in THUOCL's place names. Universal
    # newlines handle that file's CR-only line endings.
    with source.open(encoding="utf-8-sig") as lines:
        if source.name.endswith(".dict.yaml"):
            # Rime dictionary headers are YAML, followed by tab-separated data.
            for line in lines:
                if line.strip() == "...":
                    break
            else:
                raise ValueError(f"Missing Rime header terminator in {source}")

        for line in lines:
            word = line.partition("\t")[0].strip()
            if word and not word.startswith("#"):
                yield word


def _is_han(char: str) -> bool:
    return char == "〇" or name(char, "").startswith(
        ("CJK UNIFIED IDEOGRAPH-", "CJK COMPATIBILITY IDEOGRAPH-")
    )


def run_dict_preprocess(cfg: DictConfig) -> None:
    max_length = cfg.max_word_length
    if max_length < 2:
        raise ValueError("max_word_length must be at least 2")

    input_dir = Path(to_absolute_path(cfg.input_dir))
    output_file = Path(to_absolute_path(cfg.output_file))
    sources: set[Path] = set()
    for pattern in cfg.sources:
        paths = input_dir.glob(pattern)
        matches = {path.resolve() for path in paths if path.is_file()}
        if not matches:
            raise FileNotFoundError(f"No files match {input_dir / pattern}")
        sources.update(matches)
    if output_file.resolve() in sources:
        raise ValueError("output_file points to a source dictionary")

    words = {
        word
        for source in sources
        for word in _read_words(source)
        if 2 <= len(word) <= max_length and all(map(_is_han, word))
    }

    output_file.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        dir=output_file.parent,
        prefix=f".{output_file.name}.",
        delete=False,
    ) as temp_file:
        temp_path = Path(temp_file.name)
        try:
            writer = csv.writer(temp_file, lineterminator="\n")
            writer.writerow(("word", "pinyin"))
            for word in sorted(words):
                syllables = lazy_pinyin(
                    word,
                    style=Style.NORMAL,
                    errors="ignore",
                )
                # Keep only words with a reading for every character.
                if len(syllables) == len(word):
                    writer.writerow((word, " ".join(syllables)))
                    written += 1
            temp_file.close()
            temp_path.replace(output_file)
        finally:
            temp_path.unlink(missing_ok=True)

    print(
        f"Wrote {written:,} words from {len(sources)} files to {output_file} "
        f"({len(words) - written:,} words with missing readings skipped)."
    )
