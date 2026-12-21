# Training and model semantics

This document describes current source and defaults, not the historical configuration of a published checkpoint. Reproduction requires the resolved training configuration, data manifest and source revision.

## Entry point and environment

Run from this project using its own pixi environment:

```sh
pixi run python main.py task=train dataset=pretrain_v3
pixi run python main.py task=train --cfg job --resolve
pixi run test
```

The current manifest supports Linux and depends on CUDA 13. A sibling project's Windows environment is not an equivalent training environment. See [Hydra configuration](../../config/config.yaml). Distributed training uses torchrun and the [distributed utilities](../../utils/distributed.py); consult Trainer's distributed configuration checks for batch-size semantics.

With `system.set_seed=true`, `main.py` seeds Python, NumPy and Torch. The default is false. The standalone preprocessing CLI bypasses that initialization. Record the actual entry point and resolved configuration; multiprocessing, devices and operators can still affect reproducibility.

## Current defaults

Configuration files remain authoritative. At this documentation revision:

| Configuration | Setting |
| --- | --- |
| [base.yaml](../../config/model/base.yaml) | Dimension 768; 8-layer causal pre decoder; 4-layer bidirectional pinyin post encoder; self-attention dimension 256 with 4 heads; FFN dimension 2048; Chinese/pinyin length limits 128/32 |
| [train.yaml](../../config/task/train.yaml) | 7 epochs; global batchsize 4096; AdamW; max/min LR 4e-4/4e-5; betas [0.9, 0.95]; weight decay 1e-3; 7500 warmup and 150000 decay steps; gradient clipping 1.0 |
| Loss | CE; unconditional loss weight 1.0; focal loss and label smoothing are optional, not current defaults |
| Free-decoding validation | Beam width 3; chunk size 64; fixed stratified subset, all samples on the final step |
| [system/default.yaml](../../config/system/default.yaml) | CUDA, bf16, float8 linear-layer training acceleration, 8-bit optimizer and compilation; gradient checkpointing enabled by default but currently disabled with a warning under DDP |

Float8 training acceleration and W8A8 deployment quantization are separate stages. See [export.md](export.md) for export and calibration.

In model YAML, `layers` lists complete blocks in execution order and determines the block count. An empty mapping (`{}`) uses the model's default block type and `ffn_common_dim`. Use `{ffn_dim: 3072}` to change the FFN width of one block. Attention blocks in a model share its `attn_config` settings. The default types are `decoder` for pre and `mhsa` for post. Older YAML with `mhsa_layers` and flat attention fields remains supported.

Each decoder layer can independently set `self_kv`, `pinyin_mhca`, and `ffn` to `false`. All three default to `true`. Self-attention and cross-attention each need at least one enabled layer in the decoder, and each cache uses its own compact layer axis.

Post also accepts `convnext_v2_1d` blocks alongside `mhsa`. Use `kernel_size` for a single odd kernel or `kernel_sizes` to split channels approximately evenly among multiple scales. Symmetric zero padding preserves the syllable count, and GRN uses only valid syllables from the same sequence. See [small_scheme2_conv.yaml](../../config/model/small_scheme2_conv.yaml) for an example.

## Two passes and the cache contract

The [pre model](../../model/model.py) is the Chinese causal decoder: self-attention, optional cross-attention to pinyin, then FFN; its `lm_proj` produces Chinese logits. The post model is a bidirectional pinyin encoder returning hidden states and per-position legal-character masks. Post neither emits Chinese logits nor cross-attends to pre.

Pass 1 has no pinyin condition. It builds Chinese history self-attention KV and optionally computes unconditional loss. Pass 2 starts with the last history token, followed by shifted target characters; the decoder attends to the full pinyin sequence and constrains each output position. The [training wrapper](../../model/wrapper.py) combines:

`loss = conditional_loss + unconditional_loss_lambda * unconditional_loss`

A zero lambda skips unconditional loss computation and logging, not the history forward pass required by conditional decoding.

[Python beam search](../../model/beam_search.py) prefills `prefix[:-1]`, then processes the last prefix token in pass 2. Its conditional self-attention KV must remain visible throughout that generation, but must not become unconditional history for later committed text. Pinyin cross-attention KV is a different tensor. Runtime commits must prefill selected text through the unconditional path.

## Training, validation and artifacts

[Trainer](../../tasks/train.py) loads the tokenizer, training stream and frozen validation data; constructs pre/post and their loss wrapper; and performs forward/backward passes, clipping and scheduling. Distributed execution handles token-count weighting. The main rank saves pre/post separately with `save_pretrained`.

Validation token ACC, Top-K ACC, S-ACC and ECE use teacher-forced conditional logits. They are not exact whole-candidate accuracy under free decoding. Trainer separately performs beam decoding on a fixed subset. Comparisons must specify metric, denominator, sample selection, search width and displayed candidate count.

### Reading training metrics

W&B groups losses, learning rate, gradient norm, recalled terms per character and the term frequency histogram under `train`. The `val` group covers general accuracy, conditional loss, sentence accuracy, Beam coverage, retrieval gain and harm. The `retrieval` group tracks term accuracy, term and sentence gains, and harm on the wrong-candidate bucket. The `generalization` group tracks held-out in-vocabulary term gain, rare OOV term accuracy with the default dictionary, and the gain from extending the dictionary.

`Retrieval-Gain` measures the change in Beam top-1 sentence accuracy. `Term-Gain` measures the change in top-1 accuracy on the target span. Both compare normal retrieval with dummy-only memory on identical inputs. `OOV-Extended-Term-Gain` compares the extended dictionary with the default dictionary. Multiply differences by 100 for percentage points. Metrics without samples or a required baseline are omitted.

The checkpoint directory contains `validation.jsonl` with one record per validation step and suite, including all slices, and `mix.jsonl` with training mix and input statistics over 32 and 128 steps.

Attach resolved configuration and seeds, source revision, data/split identity, vocabulary and pronunciation-frequency hashes, and checkpoint hashes to training artifacts. Deployment additionally requires export/calibration settings, tool versions and binary build provenance. Today's YAML cannot substitute for historical records.

Cross-project research reports and experiments live under the collection root's `research/`; this document describes the PhonoP2C training implementation.

## Fine-tuning with empirical pruning

Run [dictionary experience statistics](preprocess.md) first. Then build the dictionary and fine-tune from the project root.

```sh
pixi run python main.py task=dict_empirical_prune dataset=pretrain_v3_eval1
pixi run python main.py task=fine-tune model=small_selfkv3_slim_term_encoder dataset=pretrain_v3_eval1_empirical logging=ft_empirical_prune
```

The builder verifies the source dictionary hash and requires a new output directory. Keep disabled_full.csv alongside dict.csv in both the default and extended dictionaries. The index skips ordinary full-pinyin matches before truncation for word/reading pairs with at least 10 exact matches and mean capped NLL per matched character at most 0.01. Term IDs, abbreviated matching and boundary matching stay intact.

With task.weights_only=true, fine-tuning loads the final Slim weights and starts fresh optimizer, scheduler and sampling states. The one-epoch schedule warms up for 500 steps and decays from 4e-5 to 4e-6. Use separate logging and checkpoint directories for new experiments.

## Term routing with frozen Slim weights

```sh
pixi run --as-is python main.py task=term_router dataset=pretrain_v3_eval1 model=small_selfkv3_slim_term_encoder logging=slim_relevance system.num_workers=8
```

Use the original Slim checkpoint, original dictionary and training-only dict_experience_10m. Only the router projections and relevance classifier receive gradients. Positive hits match the complete uncommitted target span. Features use Post states, shared character embeddings, match counts, a seen flag and capped NLL per character. The extended dictionary must append entries to the original. New entries have zero prior features.

The next 32 batches of the same permutation calibrate global token-weighted thresholds. Keep whole words scoring at least the threshold. Beam 3 validation pairs each operating point with unfiltered retrieval on the same batches. token_cut excludes dummy tokens. positive_retention counts all originally correct hits and term_retention covers originally recalled annotated terms. loss1_pp and term_loss_pp measure baseline accuracy minus routed accuracy in percentage points. The checkpoint directory stores router weights, thresholds and grouped counts. Evaluation repeats Post computation and does not measure deployment latency.

For the auxiliary feature ablation, substitute `task=term_router_span logging=slim_relevance_span` in the command above. Setting `stats_dir: null` skips the experience table and retains two floats. Divide the uncommitted character count by 4 and the number of hits sharing that start and uncommitted length after retrieval limits by 16. Count the hit itself, including duplicates, without clipping. The input shrinks from 208 to 194 dimensions. Train and calibrate each variant independently.

Use `task=term_router_span3 logging=slim_relevance_span3` for Span3 with the Span2 training and evaluation settings. Uncommitted and committed lengths each use thresholds 1 through 6. Same-span counts use 2, 4, 8, 16 and 32. Each of the 17 bits indicates whether its threshold was reached. This variant omits abbreviation ratios and experience priors. The comparison with Span2 changes both the encoding and the availability of committed length.

## Decoder fine-tuning with frozen Span3

```sh
pixi run --as-is python main.py task=ft_span3_60 model=small_selfkv3_slim_term_encoder dataset=pretrain_v3_eval1 logging=ft_span3_60
```

Start from the original Slim weights and the Span3 threshold calibrated for a 60% token cut. Only Pre and the term encoder train for one epoch. Post (BF16), both embedding tables and the router (FP32) stay frozen. Whole-word filtering preserves the dummy and original positions. Validation uses routed candidates and rescoring for the extended dictionary. The train/term_token_cut metric excludes dummy tokens and varies by batch. The router subdirectory of each checkpoint stores the router weights, calibration thresholds and source configuration. The active cut is recorded in configs/config.yaml. Loading the backbone alone does not enable filtering.

## Independent residual quantizers for Slim term keys and values

```sh
pixi run --as-is python main.py task=train model=small_selfkv3_slim_term_encoder_rvq24 dataset=pretrain_v3_eval1 logging=base_beta01_datasetv3_slimtermencoder_rvq24bit
```

Train from scratch with the Slim data, retrieval and schedule. Before cross-attention RoPE, each real token has independent 64-dimensional key and value quantizers with eight stages of eight entries each. Pack indices low bits first into three bytes per side, six bytes per token. Training and beam validation consume reconstructed vectors. Dummies contribute neither statistics nor loss. Initialize by clustering successive residuals on the first real batch and update EMA with decay 0.98 once per reassembled training batch. Apply one straight-through gradient per cascade. Add 0.01 times the average of the two reconstruction MSEs to the objective. W&B logs weighted rvq_loss and the geometric mean of normalized stage perplexities per side. The terms_model checkpoint includes the EMA state. Inference only needs the codewords and indices. Training does not export a full dictionary.

## Slim Term Encoder RVQ48bit BundledKV

```sh
pixi run --as-is python main.py task=train model=small_selfkv3_slim_term_encoder_rvq48_bundledkv dataset=pretrain_v3_eval1 logging=base_beta01_datasetv3_slimtermencoder_rvq48bit_bundledkv
```

Concatenate K and V into one 128-dimensional vector per token. Each of eight stages selects one of 64 paired residuals with a single index, for 48 bits (6 bytes) total. Joint MSE retains the 0.01 weight and EMA decay remains 0.98. W&B reports the geometric mean of normalized stage perplexities as rvq_kv_utilization.

## Slim Term Encoder RVQ96bit BundledKV VRefine

```sh
pixi run --as-is python main.py task=train model=small_selfkv3_slim_term_encoder_rvq96_bundledkv_vrefine dataset=pretrain_v3_eval1 logging=base_beta01_datasetv3_slimtermencoder_rvq96bit_bundledkv_vrefine
```

Train Slim from scratch. Before cross-attention RoPE, reconstruct K and V with 12 joint stages. Four more stages encode the difference between the original V and its joint reconstruction, leaving K unchanged. Each stage has 64 entries. Store nine bytes of joint indices followed by three bytes of V residual indices. Use EMA decay 0.98 and one straight-through estimator for the entire cascade. The commitment loss is 0.01 times the final concatenated KV reconstruction MSE, excluding dummy tokens. The metrics rvq_kv_utilization and rvq_v_utilization report geometric mean normalized perplexity for the joint and V-only stages respectively.
