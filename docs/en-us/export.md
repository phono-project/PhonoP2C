# Retrieval model and dictionary packages

## 1. Export

Run from the repository root. Create the parent directory OUT. CORE is the absolute path to the 0.2 shared library. CHECKPOINT points to the training output final_model. SEGMENT_PACKAGE supplies the existing unquantized segmentation graph and character vocabulary from a legacy package. Prepare separate model.json and dict.json files with distinct IDs and correct revision, attribution and license. The example is for local testing.

```json
{"id":"beta01-rvq96","revision":1,"name":"Phono RVQ96","languages":["zh-CN"],"author":"Phono","license":"NOASSERTION","description":"Local audit build","sources":["RVQ96"]}
```

```sh
pixi run --locked python main.py task=export task.checkpoint_dir="$CHECKPOINT" task.metadata=model.json task.segment_package="$SEGMENT_PACKAGE" task.output_dir="$OUT/model"
pixi run --locked python -m export.package "$OUT/base" --metadata dict.json dictionary datasets/pretrain_v3_eval1/dict/dict.csv --model "$OUT/model" --core "$CORE" --workers 4
pixi run --locked python -m export.verify "$CHECKPOINT" "$OUT/model" "$OUT/base" "$CORE"
python3.14 tools/build_pack.py "$OUT/model" "$OUT"
python3.14 tools/build_pack.py "$OUT/base" "$OUT"
```

The PT2E dynamic W8A8 backbone uses fill, step and post. The term graph returns F32 KV. The operator manifest sits beside the package. CSV columns are `word,pinyin` with space-separated full syllables. Omit --core and --model for a plain dictionary. Unencodable rows retain NULL codes. Duplicate pairs fail. Workers preserve input order. The verifier compares the checkpoint, ET output and native re-encoding. Archive separately using Python 3.14 ZIP method 93 with readback verification. Review licenses and validate archive digests before distribution.

Model 3.0 uses program contract 2.0. The exporter reads submodel configurations and weights. The contract uses separate embeddings, one term attention slot, bundled KV RVQ and optional V refinement. Stages use power-of-two center counts, least significant bits first. Each token starts at a byte boundary with zero padding in unused high bits. Term inputs concatenate text and pinyin embeddings of independent widths.

Set lanes, precision, max_hits, max_tokens and abbreviation_limit through task.options. Override default term length with +task.options.max_length. The module CLI accepts JSON via model --options. Precision w8a8 or f32 applies to the backbone. Sessions choose search width. The cross-repository compatibility test varies depth, widths, vocabularies, codebooks, windows and retrieval budgets using synthetic weights and the same shared library.

```sh
PHONO_SEGMENT="$SEGMENT_PACKAGE" PHONO_CORE="$CORE" pixi run --locked python -m pytest -q tests/test_deployment.py
```

## 2. `demo.py` — Inference Demo

The demo accepts the checkpoint, vocabulary configuration, context text, pinyin syllables, beam size, device, and dtype as command-line options:

```bash
python demo.py \
  --checkpoint checkpoints/<run>/final_model \
  --text "" \
  --pinyin ni hao \
  --beam-size 3
```

It first runs greedy decoding and then, when the beam size is greater than one, prints N-best beam-search results and execution time.
