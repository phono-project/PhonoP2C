# PhonoP2C documentation

[Project home](../../README.md) · [中文](../zh-cn/README.md)

PhonoP2C generates Chinese characters from preceding Chinese text and pinyin syllables. This repository provides tools for corpus processing, model training, inference, and deployment export. See the project home for environment setup and basic commands.

## Read by task

| Task | Guide | Contents |
| --- | --- | --- |
| Prepare training data | [Data preprocessing](preprocess.md) | Corpus sampling, normalization, pinyin annotation, MDS / Arrow datasets, and the training data layer |
| Train and understand the model | [Models and training](train.md) | Encoder and decoder, training configuration, losses, evaluation, and checkpoints |
| Try and deploy models | [Export and inference](export.md) | PyTorch demos, ExecuTorch export, quantization, and v2.2 package building |

## From corpus to deployment

1. Prepare corpora according to the [dataset configuration](../../config/dataset/pretrain_v2.yaml). Configure and run `tools/subset.py` first if sampling is needed.
2. From the repository root, run `pixi run python main.py task=preprocess` to produce training and validation data.
3. Adjust training and device settings, then run `pixi run python main.py task=train` to produce a checkpoint containing `pre_model/` and `post_model/`.
4. Try the checkpoint with `pixi run python demo.py --checkpoint <checkpoint-dir> --text "今天" --pinyin tian qi hen hao`.
5. Configure the export task, run `pixi run python main.py task=export`, then follow the export guide to assemble a phono-core package with `tools/build_pack_v2_2.py`.

`demo.py` reads PyTorch checkpoints; phono-core reads packages assembled from exported models. See the guides above for each stage's inputs and arguments.

## Main source entry points

| Path | Purpose |
| --- | --- |
| [main.py](../../main.py), [tasks/](../../tasks/) | Hydra entry point, training, and preprocessing tasks |
| [datasets_pipeline/preprocessor.py](../../datasets_pipeline/preprocessor.py) | Corpus preprocessing; standalone entry point: `pixi run python -m datasets_pipeline.preprocessor --preprocess` |
| [datasets_pipeline/dataset.py](../../datasets_pipeline/dataset.py) | Online data transforms and training data loading |
| [model/](../../model/), [tokenizer/](../../tokenizer/) | Models and vocabulary encoding/decoding |
| [config/](../../config/) | Data, model, training, device, and export configuration |
| [export/](../../export/), [tools/build_pack_v2_2.py](../../tools/build_pack_v2_2.py) | Program export and model package building |

## Environment and tests

The current [pixi.toml](../../pixi.toml) targets Linux x86_64, Python 3.13, CUDA 13, and the cu130 build of PyTorch. Run commands in this project's Pixi environment; the configuration file defines the dependencies.

```sh
pixi install
pixi run python -m pytest tests
```

See [models and training](train.md) for training options and device configuration. For application integration and prebuilt demos, see [phono-core](https://github.com/phono-project/phono-core).
