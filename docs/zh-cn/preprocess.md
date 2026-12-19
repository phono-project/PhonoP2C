# V3 数据构造

在 PhonoP2C 根目录运行。用 [preprocess](../../config/preprocess/pretrain_v3.yaml) 配置原料、去重、划分、注音、样本与验证配额。用 [dataset](../../config/dataset/pretrain_v3.yaml) 指定成品位置、词表、在线增强、召回及混洗。两个组默认均为 `pretrain_v3`。

```sh
pixi run python main.py task=preprocess --cfg job --resolve
pixi run python main.py task=preprocess
pixi run python main.py task=dict_statistics
pixi run python main.py task=dict_prune
```

首步预览配置。实际构造需要空的 `dataset.dataset_dir`，默认 `datasets/pretrain_v3`。改目录时，后三个任务传入相同路径。参考词典为 `preprocess.reference_dict/dict.csv`，可先用 `task=dict_preprocess` 构建。无术语模型可略过统计和剪枝。统计默认从训练集无放回取一千万条，小规模试跑需显式降低 `task.sampling.num_samples`。按内存调整 `task.processing.num_workers`。统计区分截断前后、简拼及边界命中，按原词序过滤召回至少 100 次且正确率低于 0.001 的词条。

## 构造顺序

1. 读取 LCCC、MMC 的 JSONL 对话组、知乎问答、IC2 中文 High 文档。IC2 按行业行数的平方根分配预计 120 万篇的初始文档预算，使用确定性概率抽样。设置 `preprocess.sources.IC2.documents=null` 可读取全量。这个预算仍需按清洗后产率校准。
2. 规范化后跨来源按整组去重。短组只精确去重，至少 64 字的组另用字符 5-gram、128 维 MinHash 和 Jaccard ≥ 0.85 合并候选。SQLite 临时索引保存在输出目录。重复簇保留最先出现的代表，按稳定哈希划分训练、开发、测试候选池，期望比例 98%、1.5%、0.5%。每轮发言、问题和回答单独切片。多进程仅用于注音与切片。
3. 开发和测试先取 General，再从其他组确定预留词。完整训练候选记录在切片前检查，含预留词的整组剔除。训练长切片与评估候选完全相同时剔除。只在最终训练样本中计数，读音表写入成品目录的 `frequency.json`。参考词表内和词表外均优先使用零频或极少出现的词，记录是否人为移除。词表外默认取 jieba 名词词条减去原词典，仅作为候选标签，可用每行一词的审核文件替换 `preprocess.external_terms`，或设为 null 禁用。
4. 固定输入、完整读音、实际拼音、参考跨度、来源、组 ID、基线分类及 Beam 清单。常规验证不扰动多音字。基准召回使用原词典与构造时的召回配置，不依赖之后的剪枝。开发各组配额为 General 20 万、Retrieval 4 万、Generalization 2 万，独立测试按 10% 缩放。主桶依次判定无候选、全错、跨界、同音竞争、低频、常见。未填满的配额记录在 `report.json`，不重复填充。训练器只读 val，不读 test。
5. 检查 `report.json`、`reserved.json`、`config.json` 和 `sha256.json`。原始记录的组 ID 由来源、行业、文件哈希及行号决定。每个子集用独立的 `index.json` 和无压缩 Arrow IPC 分片，默认约 256 MiB。训练行使用按字符对齐的上下文 ID 与拼音 ID，拼音列的 0 表示非目标，其余为词表 ID 加一。运行时 mmap，在线得到上文、目标和增强后的拼音，再动态召回。

## 训练与验证

全局 batch 默认为 4096。训练阶段按目标汉字给 LCCC、MMC、知乎和 IC2 分配 20%、20%、25%、35%。用分片的第零轮目标长度估计首轮配额，IC2 校正文档抽样概率后按行业有效字量的平方根分配。每轮根据实际目标长度修正，按最紧缺来源限制步数，上限 20736，向下对齐 32 步窗口。来源内无放回，跨轮轮换。每个窗口按来源、行业、目标长度、简拼数、上文长度均摊，`dataset.shuffle.balanced=false` 用于随机对照。保持数据、采样参数、并行拓扑和 worker 数不变以恢复相同顺序。

常规 Beam 按冻结清单取约 10%，最后一步或 `task.full_beam=true` 时用完整开发集。启用术语时，`task.paired_retrieval=true` 对照真实召回和纯 dummy，纠正率与破坏率分母均为该桶全部解码输入。词级指标只统计带跨度的样本。完整结果按 general、retrieval、generalization 写入检查点目录下的 validation.jsonl。自然同音输入保留多参考命中率。最终测试集独立保存。

## 无召回模型的词典经验统计

```sh
pixi run python main.py task=dict_experience dataset=pretrain_v3_eval1 task.checkpoint=checkpoints/base-beta-01-datasetv3-noretrieval/final_model
```

从 train 无放回均匀采样，沿用在线增强和当前 dataset.dict_dir 的实际截断规则。只接受无术语分支的检查点。默认抽取 100 万条，可配置 task.sampling.num_samples、seed 和 epoch。task.output_dir 必须为空，默认写入数据目录下的 dict_experience，生成 stats.parquet 与 metadata.json。词条 ID 以本次词典为准，跨词典比较应使用词和读音。

每行记录一个词条的总量及 full、abbreviated、boundary_full、boundary_abbreviated 分项。selected_count 和 token_cost 包含错误候选，不计 dummy 和已提交文字。只有剩余跨度完全匹配才累计 matched_count、matched_tokens、逐字 teacher forcing 的 top1_errors、top3_errors、nll 和逐字截断后的 capped_nll（task.nll_cap 默认 10）。重叠词分别累计，错误数之和不代表去重后的错误覆盖。任务不修改词典。

保持数据、样本数和种子相同，设置 `task.sampling.part=1` 并更换输出目录可复核默认第 0 份之外的样本。各份训练行互不重叠。
