# 检索模型与词典发行包

## 1. 导出

在仓库根目录运行。先创建输出父目录 OUT。CORE 是 0.2 共享库绝对路径，CHECKPOINT 指向训练输出的 final_model，SEGMENT_PACKAGE 指向带有原版分割图和字符表的旧包。仅复用分割资源。分别填写 model.json 和 dict.json 的 ID、修订号、来源和许可。以下元数据只供本机测试。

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

PT2E 动态 W8A8 主干包含 fill、step、post，词编码器输出 F32 KV。脚本生成清单及旁置的算子表。词典 CSV 表头为 `word,pinyin`，全拼使用单个空格分隔。省略 --core 和 --model 可生成纯文本词典。不可编码的词保留空码，重复字音对拒绝。多进程按输入顺序写入。verify 比较原始 PyTorch、ET 浮点输出和核心重编码结果。最后两步使用独立 Python 3.14 标准库执行 ZIP 方法 93 并回读校验，发布前单独核实许可和归档摘要。

模型格式 3.0 的程序契约为 2.0。导出器读取各子模型配置和实际权重。约定独立嵌入、单个词注意力槽、联合 KV 残差量化及可选的 V 精修。每级中心数为 2 的幂，逐级低位优先写入，每个 token 单独对齐到字节，高位补零。词编码器的输入为文本和拼音嵌入的拼接。两侧宽度可独立变化。

通过 task.options 设置 lanes、precision、max_hits、max_tokens 和 abbreviation_limit。用 +task.options.max_length 覆盖默认词长上限。命令行模块也接受 model --options 的 JSON。precision 可为 w8a8 或 f32，只作用于主干。运行时搜索宽度由会话设置。跨仓库兼容性测试独立构造随机权重模型，改变层数、宽度、词表、码本、窗口和召回预算后经过导出器与同一动态库。

```sh
PHONO_SEGMENT="$SEGMENT_PACKAGE" PHONO_CORE="$CORE" pixi run --locked python -m pytest -q tests/test_deployment.py
```

## 2. `demo.py` — 推理演示

Demo 通过命令行接收 checkpoint、词表配置、上下文、拼音、beam size、设备和 dtype：

```bash
python demo.py \
  --checkpoint checkpoints/<run>/final_model \
  --text "" \
  --pinyin ni hao \
  --beam-size 3
```

程序首先执行 greedy 解码；当 beam size 大于一时，继续输出 N-best beam-search 结果及耗时。
