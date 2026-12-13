import csv
import subprocess
import sys
from pathlib import Path


def test_dict_preprocess_hydra_task(tmp_path):
    input_dir = tmp_path / "datasets" / "dict_base"
    sources = {
        "thuocl/THUOCL_test.txt": (
            "\ufeff重庆 \t10\r西安\t9\r西 安\t8\r独\t7\r甲乙丙\t6\r"
        ),
        "rime-ice/base.dict.yaml": (
            "---\n词典\t注音\n...\n西安\tignored\n女儿\tignored\n"
        ),
        "rime-ice/ext.dict.yaml": "---\n...\n臺灣\tignored\n㐀𱍑\tignored\n",
        "fcitx5-pinyin-zhwiki/zhwiki-20261018.dict.yaml": (
            "---\n...\n# comment\n〇年\n测试2\tignored\n"
        ),
    }
    for relative_path, contents in sources.items():
        source = input_dir / relative_path
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(contents.encode("utf-8"))

    entry_point = Path(__file__).resolve().parents[1] / "main.py"
    subprocess.run(
        [
            sys.executable,
            "-B",
            str(entry_point),
            "task=dict_preprocess",
            "task.max_word_length=2",
        ],
        cwd=tmp_path,
        check=True,
    )

    output_file = tmp_path / "datasets" / "dict_v1" / "dict.csv"
    with output_file.open(encoding="utf-8", newline="") as f:
        assert list(csv.reader(f)) == [
            ["word", "pinyin"],
            ["〇年", "ling nian"],
            ["女儿", "nv er"],
            ["臺灣", "tai wan"],
            ["西安", "xi an"],
            ["重庆", "chong qing"],
        ]
    assert {path.name for path in tmp_path.iterdir()} == {"datasets"}
