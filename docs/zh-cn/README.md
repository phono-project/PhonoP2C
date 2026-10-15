# PhonoP2C 文档

[项目首页](../../README.md) · [English](../en-us/README.md)

PhonoP2C 根据中文上文和拼音音节生成汉字。本仓库提供从语料处理、模型训练到推理和部署导出的工具。环境准备与基本命令见项目首页。

## 按任务阅读

| 任务 | 文档 | 内容 |
| --- | --- | --- |
| 准备训练数据 | [数据预处理](preprocess.md) | 语料抽样、规范化、拼音标注、MDS / Arrow 数据集及训练数据层 |
| 训练与理解模型 | [模型与训练](train.md) | 编码器与解码器、训练配置、损失、评估与检查点 |
| 试用和部署模型 | [导出与推理](export.md) | PyTorch 推理演示、ExecuTorch 导出、量化及 v2.2 模型包构建 |

## 从语料到部署

1. 按 [数据集配置](../../config/dataset/pretrain_v2.yaml)准备语料；需要抽样时先配置并运行 `tools/subset.py`。
2. 在仓库根目录运行 `pixi run python main.py task=preprocess`，生成训练与验证数据。
3. 调整训练与设备配置后，运行 `pixi run python main.py task=train`，得到包含 `pre_model/` 和 `post_model/` 的检查点。
4. 用 `pixi run python demo.py --checkpoint <checkpoint-dir> --text "今天" --pinyin tian qi hen hao` 试用检查点。
5. 配置导出任务，运行 `pixi run python main.py task=export`，再按导出文档使用 `tools/build_pack_v2_2.py` 组装 phono-core 模型包。

`demo.py` 读取 PyTorch 检查点；phono-core 读取导出后组装的模型包。各阶段的输入和参数见上表中的文档。

## 主要源码入口

| 路径 | 用途 |
| --- | --- |
| [main.py](../../main.py)、[tasks/](../../tasks/) | Hydra 任务入口、训练与预处理任务 |
| [datasets_pipeline/preprocessor.py](../../datasets_pipeline/preprocessor.py) | 语料预处理；独立入口为 `pixi run python -m datasets_pipeline.preprocessor --preprocess` |
| [datasets_pipeline/dataset.py](../../datasets_pipeline/dataset.py) | 在线数据变换与训练数据加载 |
| [model/](../../model/)、[tokenizer/](../../tokenizer/) | 模型与词表编解码 |
| [config/](../../config/) | 数据、模型、训练、设备和导出配置 |
| [export/](../../export/)、[tools/build_pack_v2_2.py](../../tools/build_pack_v2_2.py) | 导出程序与模型包构建 |

## 运行环境与测试

当前 [pixi.toml](../../pixi.toml) 声明 Linux x86_64、Python 3.13、CUDA 13 和 cu130 版 PyTorch。使用本项目的 Pixi 环境运行命令；依赖以配置文件为准。

```sh
pixi install
pixi run python -m pytest tests
```

训练选项及设备配置见 [模型与训练](train.md)。应用接入与预编译演示见 [phono-core](https://github.com/phono-project/phono-core)。
