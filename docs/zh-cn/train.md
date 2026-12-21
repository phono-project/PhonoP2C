# 训练与模型语义

本文说明当前源码与默认配置，不代表某个已发布 checkpoint 的历史训练参数。复现实验需要训练时解析后的完整配置、数据清单和源码提交。

## 运行入口与环境

在本项目目录使用项目自己的 pixi 环境：

```sh
pixi run python main.py task=train dataset=pretrain_v3
pixi run python main.py task=train --cfg job --resolve
pixi run test
```

当前 `pixi.toml` 仅声明 Linux，并依赖 CUDA 13；不要将其他子项目的 Windows 环境视为等价训练环境。Hydra 组合入口见 [config.yaml](../../config/config.yaml)。多进程训练由 torchrun 和 [分布式辅助代码](../../utils/distributed.py)管理；`task.batchsize` 的解释以 Trainer 的分布式配置检查为准。

`main.py` 在 `system.set_seed=true` 时设置 Python、NumPy 与 Torch 种子；默认是 `false`。直接调用预处理模块的 CLI 不经过该初始化。多进程、设备和算子仍可能影响可复现性，应记录实际入口与解析后的配置。

## 当前默认值

配置文件是权威来源，以下是本次文档修订时的概览：

| 配置 | 当前设置 |
| --- | --- |
| [base.yaml](../../config/model/base.yaml) | 维度 768；pre 为 8 层因果解码器，post 为 4 层双向拼音编码器；自注意力维度 256、4 heads；FFN 维度 2048；最大中文／拼音长度 128／32 |
| [train.yaml](../../config/task/train.yaml) | 7 epochs；global batchsize 4096；AdamW；最大学习率 4e-4，最小 4e-5；betas [0.9, 0.95]；weight decay 1e-3；warmup 7500，decay ≤ 150000 steps；梯度裁剪 1.0 |
| 损失 | CE；`unconditional_loss_lambda=1.0`；focal 和 label smoothing 是可选配置，并非当前默认 |
| 自由解码验证 | beam width 3；chunk size 64；固定分层子集，末步全量 |
| [system/default.yaml](../../config/system/default.yaml) | CUDA、bf16、float8 线性层训练加速、8-bit 优化器、compile；gradient checkpointing 默认开启，当前 DDP 路径会禁用并提示 |

训练时 float8 加速与部署 W8A8 量化是不同阶段，不能互相替代说明。导出与校准参见 [export.md](export.md)。

模型 YAML 的 `layers` 按执行顺序列出完整的块，列表长度决定块数。`{}` 使用该模型的默认块类型和 `ffn_common_dim`，也可以用 `{ffn_dim: 3072}` 覆盖单块的 FFN 宽度。`attn_config` 为同一个模型的所有注意力块提供配置。默认块类型是 pre 的 `decoder` 和 post 的 `mhsa`。旧 YAML 的 `mhsa_layers` 和平铺注意力字段仍可读取。

每个 decoder 层可分别将 `self_kv`、`pinyin_mhca` 和 `ffn` 设为 `false`，默认均为 `true`。自注意力和跨注意力在整个 decoder 中各需至少启用一层，两类缓存各有独立的紧凑层轴。

post 也支持 `convnext_v2_1d`，可与 `mhsa` 混用。`kernel_size` 指定单个奇数卷积核，`kernel_sizes` 则把通道近似均分给多个尺度。卷积使用双向补零并保留音节数，GRN 只统计每条序列自己的有效音节。示例见 [small_scheme2_conv.yaml](../../config/model/small_scheme2_conv.yaml)。

## 两遍前向与缓存契约

[pre 模型](../../model/model.py)是中文因果解码器：自注意力后可交叉关注拼音编码器，再经过 FFN；最终 `lm_proj` 输出汉字 logits。[post 模型](../../model/model.py)是双向拼音编码器，返回隐藏状态与逐位置合法字掩码，不输出汉字 logits，也不交叉关注 pre。

第一遍不使用拼音条件，建立中文历史的 self-attention KV，并按配置计算无条件损失。第二遍以历史最后一个 token 作为条件分支的首个查询，随后使用右移的目标字符；decoder 交叉关注整段拼音，逐位置约束输出。两项损失由 [训练包装器](../../model/wrapper.py)组合：

`loss = conditional_loss + unconditional_loss_lambda * unconditional_loss`

将 lambda 设为零会跳过无条件损失的计算与日志，但第二遍所需的无条件历史前向仍然存在。

[Python beam search](../../model/beam_search.py)先预填充 `prefix[:-1]`，再对末 token 进行 pass 2。该末位置产生的条件 self-attention KV 必须保留到本次生成结束；它不能作为以后已提交文本的无条件历史。交叉注意力 KV 来自拼音隐藏状态，与这份条件 self-attention KV 不是同一个张量。运行时提交文本应通过无条件路径重新填充。

## 训练、验证与产物

[Trainer](../../tasks/train.py)加载 tokenizer、训练流与冻结验证集，构建 pre/post 及损失包装器，执行前向、反向、裁剪和调度。分布式路径处理 token 数加权；保存时由主进程分别写出 pre/post 的 `save_pretrained` 产物。

验证中的逐 token ACC、Top-K ACC、S-ACC 和 ECE 使用 teacher-forced 条件 logits；它们不等于自由解码的候选整串命中率。Trainer 另对按固定清单选出的样本运行 beam 解码。发布比较时应明确使用哪一类指标、分母、样本选择、beam 宽度及展示候选数量。

### 查看训练指标

W&B 的 `train` 记录损失、学习率、梯度范数、每字召回数和召回词频直方图。`val` 展示通用集的条件损失、字和整串准确率、Beam 整串命中率、召回净增益和破坏率。`retrieval` 展示专项整词准确率、整词及整串净增益和错误候选桶的破坏率。`generalization` 展示预留词增益、稀有 OOV 默认整词准确率和扩词后的整词增益。

同一输入上，`Retrieval-Gain` 比较 Beam 首选整串命中率，`Term-Gain` 比较首选目标词跨度的命中率。两者默认用真实召回减去仅有 dummy 的结果。`OOV-Extended-Term-Gain` 用扩展词典减去默认词典。差值乘 100 得到百分点。缺少对照或样本的指标不上传。

检查点目录中的 `validation.jsonl` 每行保存一步内一个验证集的完整指标，包含行业、来源、拼写等切片。`mix.jsonl` 保存 32 步和 128 步的训练混合比例与输入统计。

训练产物应附带：解析配置与随机种子、源码提交、数据与划分标识、词表及读音频率哈希、checkpoint 哈希；部署产物另附导出／校准配置、工具版本与二进制构建信息。当前目录中的 YAML 不能替代历史记录。

研究报告与跨项目实验已独立放在集合根目录 `research/`；此处仅维护 PhonoP2C 训练实现的说明。

## 经验剪枝微调

先运行 [经验统计](preprocess.md)，再从项目根目录生成新的词典并微调。

```sh
pixi run python main.py task=dict_empirical_prune dataset=pretrain_v3_eval1
pixi run python main.py task=fine-tune model=small_selfkv3_slim_term_encoder dataset=pretrain_v3_eval1_empirical logging=ft_empirical_prune
```

生成器检查源词典哈希，要求输出目录不存在。普通全拼正确匹配至少 10 次且每字平均截断 NLL 不超过 0.01 的词和读音写入 disabled_full.csv。默认和扩展词典都要保留此文件和 dict.csv。索引在截断前排除这些普通全拼匹配，保留原 ID、简拼和跨边界匹配。

fine-tune 使用 Slim 最终权重，task.weights_only=true 让优化器、调度器和采样从头开始。训练 1 轮，预热 500 步，学习率从峰值 4e-5 衰减至 4e-6。修改实验时请使用独立的日志和检查点目录。

## 冻结 Slim 的逐词路由

```sh
pixi run --as-is python main.py task=term_router dataset=pretrain_v3_eval1 model=small_selfkv3_slim_term_encoder logging=slim_relevance system.num_workers=8
```

使用原始 Slim 检查点、原词典和 train 上的 dict_experience_10m。只优化 Router 的投影和相关性分类器。正例要求未提交的完整词段与目标相同。拼音特征来自 Post，字特征来自共享嵌入，统计特征包含匹配次数、是否有匹配和每字截断 NLL。扩展词典必须在原词典末尾追加，新词的统计特征为零。

训练后用同一轮接下来的 32 批按实际词长标定全局分数阈值。每个阈值保留分数大于等于阈值的整词。对 val 各集在同一批上重跑原始召回及各档 Beam 3。token_cut 不计 dummy。positive_retention 以所有原本正确的候选为分母，term_retention 只看原本已召回的标注词，loss1_pp 和 term_loss_pp 为基线减路由后的准确率百分点。检查点目录保存路由权重、阈值和各分组计数。评测重复执行 Post，不能据此推算部署延迟。

辅助特征消融使用上面的命令，将任务和日志组换成 `task=term_router_span logging=slim_relevance_span`。此版本设置 `stats_dir: null`，不加载经验表。仅拼接两个浮点数，分别为未提交字数除以 4，以及召回截断后同起点、同未提交字数的命中数除以 16。计数包含自身，不去重，不裁剪。输入从 208 维降至 194 维。每个版本独立训练和标定阈值。

Span3 使用 `task=term_router_span3 logging=slim_relevance_span3`，继承 Span2 的训练和评测参数。未提交字数和已提交字数（原词长减未提交字数）分别以 1 到 6 为阈值，同跨度命中数以 2、4、8、16、32 为阈值。达到阈值的位为 1，共 17 位。无简拼比例或经验表。与 Span2 对比时，编码方式和已提交长度同时发生变化。

## 使用冻结的 Span3 微调解码器

```sh
pixi run --as-is python main.py task=ft_span3_60 model=small_selfkv3_slim_term_encoder dataset=pretrain_v3_eval1 logging=ft_span3_60
```

从原始 Slim 权重开始，载入 Span3 在训练池标定的 60% 档阈值。冻结 Router、Post、汉字及拼音 Embedding，仅训练 Pre 和 Term Encoder 一轮。冻结的 Post 使用 BF16，Router 使用 FP32。按词过滤后保留每条样本的 dummy 和原始位置，训练与验证均使用过滤后的候选，扩展词典单独打分。train/term_token_cut 只统计非 dummy 的 token。阈值固定，实际削减率随批次变化。检查点的 router 子目录保存路由权重、标定阈值和来源配置，configs/config.yaml 记录使用的档位。单独载入主模型不会自动启用过滤。

## Slim Term Encoder 独立 K/V 残差向量量化

```sh
pixi run --as-is python main.py task=train model=small_selfkv3_slim_term_encoder_rvq24 dataset=pretrain_v3_eval1 logging=base_beta01_datasetv3_slimtermencoder_rvq24bit
```

从头训练，使用原始 Slim 的数据、召回和调度。Term Encoder 投影后、跨注意力 RoPE 前，每个真实 token 的 64 维 K 和 64 维 V 各用独立的 8 级码本，每级 8 个码字。每侧的 8 个索引按低位优先打包成 3 字节，两侧共 6 字节。训练和 Beam 验证使用量化重建向量。dummy 不参与统计或损失。训练时在拼回所有分块后更新一次码本，首批用残差聚类初始化，随后按 0.98 的衰减率更新 EMA。梯度通过整条量化链使用一次直通估计。两侧重建均方误差的均值乘 0.01 计入总损失。W&B 的 rvq_loss 已加权，rvq_k_utilization 和 rvq_v_utilization 是各级归一化困惑度的几何平均。完整训练状态随 terms_model 保存。推理只需要码字和索引，无需 EMA 计数与累积和。训练任务不导出整本词典。

## Slim Term Encoder RVQ48bit BundledKV

```sh
pixi run --as-is python main.py task=train model=small_selfkv3_slim_term_encoder_rvq48_bundledkv dataset=pretrain_v3_eval1 logging=base_beta01_datasetv3_slimtermencoder_rvq48bit_bundledkv
```

将每个 token 的 K、V 依次拼为 128 维向量，每级用同一个索引选择一对 K、V 残差。8 级各有 64 个码字，共 48 bit（6 字节）。联合重建的均方误差仍乘 0.01，EMA 衰减率仍为 0.98。W&B 使用 rvq_kv_utilization 记录联合码本的归一化困惑度几何平均。

## Slim Term Encoder RVQ96bit BundledKV VRefine

```sh
pixi run --as-is python main.py task=train model=small_selfkv3_slim_term_encoder_rvq96_bundledkv_vrefine dataset=pretrain_v3_eval1 logging=base_beta01_datasetv3_slimtermencoder_rvq96bit_bundledkv_vrefine
```

从头训练 Slim，跨注意力 RoPE 前先用 12 级联合码本重建 K、V，再用 4 级独立码本量化原始 V 减去联合重建 V 的残差，K 保持不变。每级 64 个码字，前 9 字节为联合索引，后 3 字节为 V 残差索引。各级采用 EMA（0.98），整条链使用一次直通估计。辅助损失是最终 K、V 拼接后的重建均方误差乘以 0.01，排除 dummy。rvq_kv_utilization 和 rvq_v_utilization 分别记录联合码本和 V 残差码本的归一化困惑度几何平均。
