"""
PostfixLM training loop (new-standard encoder-decoder architecture).

Trains both PhonoP2CPreModel (causal decoder) and PhonoP2CPostModel (pinyin
encoder) jointly using NJT batches.  The whole two-pass forward (unconditional
pass + conditional cross-attended pass) is wrapped in PhonoP2CTrainWrapper and
torch.compile is applied to the wrapper.  The two losses (unconditional /
conditional) are logged separately; pre and post models are saved
individually.
"""

import os
import json
import logging
from collections import Counter, deque

import torch
import torch.distributed as dist
import bitsandbytes as bnb
from transformers import get_wsd_schedule
from safetensors.torch import load_file, save_file
import numpy as np
import wandb
from pathlib import Path
from metrics import retrieval
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader
from torch.nn.parallel import DistributedDataParallel
from rich.progress import (
    Progress,
    BarColumn,
    TextColumn,
    TimeRemainingColumn,
    TimeElapsedColumn,
    TaskProgressColumn,
)

from datasets_pipeline.loader import Training, Evaluation
from datasets_pipeline.dataset import collate_terms, make_collate_fn, term_model_inputs
from dicts_pipeline.term_retrieval import TermDictionary
from model.frozen_router import FrozenSpan3
from model.config import build_configs_from_dict, build_terms_config
from model.convnext import ConvNeXtV2Block1d
from model.model import PhonoP2CPreModel, PhonoP2CPostModel
from model.wrapper import PhonoP2CTrainWrapper
from model.beam_search import beam_search_batch
from tokenizer import P2CTokenizer

from torchao.float8 import Float8LinearConfig, convert_to_float8_training
from utils.float8 import module_filter_fn
from loss import get_loss_fn
from metrics import MetricsAccumulator
from utils.distributed import (
    DistributedContext,
    DistributedEvalSampler,
    ddp_local_mean_scale,
)

from rich.progress import ProgressColumn
from rich.text import Text


class IterationSpeedColumn(ProgressColumn):
    def render(self, task):
        speed = task.speed
        if speed is None:
            return Text("? it/s", style="bold blue")
        return Text(f"{speed:.2f} it/s", style="bold blue")


class MofNCompleteColumn(ProgressColumn):
    def render(self, task):
        completed = int(task.completed)
        total = int(task.total) if task.total is not None else "?"
        return Text(f"{completed}/{total}", style="grey50")


def _build_progress(cfg: DictConfig, disable: bool = False) -> Progress:
    pcfg = cfg.output.progress_bar
    columns = [
        TextColumn("[progress.description]{task.description}"),
        BarColumn(bar_width=pcfg.get("bar_width", None)),
        TaskProgressColumn(),
    ]
    if pcfg.get("show_time_elapsed", True):
        columns.append(TimeElapsedColumn())

    if pcfg.get("show_time_remaining", True):
        columns.append(TextColumn("•"))
        columns.append(TimeRemainingColumn())

    if pcfg.get("show_ratio", True):
        columns.append(TextColumn("•"))
        columns.append(MofNCompleteColumn())

    if pcfg.get("show_speed", True):
        columns.append(TextColumn("•"))
        columns.append(IterationSpeedColumn())

    columns.append(TextColumn("{task.fields[postfix]}"))
    return Progress(
        *columns,
        refresh_per_second=pcfg.get("refresh_per_second", 10),
        transient=pcfg.get("transient", True),
        disable=disable,
    )


def build_model_configs(cfg: DictConfig, tokenizer: P2CTokenizer) -> tuple:
    """Build PreModelConfig and PostModelConfig from YAML, filling vocab sizes."""
    d = OmegaConf.to_container(cfg.model, resolve=True)
    d = dict(d) if d else {}

    vocab_sizes = {
        "context": tokenizer.context_vocab_size,
        "pinyin": tokenizer.pinyin_vocab_size,
        "chinese": tokenizer.chinese_vocab_size,
    }
    return build_configs_from_dict(d, vocab_sizes)


class Trainer:
    def __init__(self, cfg: DictConfig, distributed: DistributedContext | None = None):
        self.cfg = cfg
        self.distributed = distributed or DistributedContext(
            rank=0,
            local_rank=0,
            world_size=1,
            device=torch.device(cfg.system.device),
        )
        self.device = self.distributed.device
        self.is_main = self.distributed.is_main
        if self.is_main and self.distributed.is_distributed:
            print(
                f"DDP enabled: world_size={self.distributed.world_size}, "
                f"device={self.device}, per-rank batch_size={cfg.task.batchsize // self.distributed.world_size}, "
                f"global batch_size={cfg.task.batchsize}"
            )

        # Logging
        log_level = cfg.output.logging.get("log_level", "WARNING").upper()
        logging.basicConfig(
            level=getattr(logging, log_level, logging.WARNING),
            format="%(asctime)s [%(levelname)s] %(message)s",
        )

        # Tokenizer
        self.tokenizer = P2CTokenizer.from_config(cfg.dataset.vocabs_config)

        root = Path(cfg.dataset.dataset_dir)
        self.tokenizer.load_character_pinyin_frequency(root/"frequency.json")

        # Model config
        self.pre_cfg, self.post_cfg = build_model_configs(cfg, self.tokenizer)
        self.terms_model = None
        self.term_dictionary = None
        self.extended_dictionary = None
        self.term_frequencies = Counter()
        terms_cfg = build_terms_config(OmegaConf.to_container(cfg.model, resolve=True), self.pre_cfg)
        if terms_cfg is not None:
            self.terms_model = PhonoP2CPostModel(terms_cfg).to(self.device)

        # Build logits mask
        if self.is_main:
            print("Building pinyin->Chinese possibility map...")
        logits_mask = self.tokenizer.create_possibility_map().to(self.device)
        if self.is_main:
            print(f"  Mask: {logits_mask.shape}, nonzero={logits_mask.sum().item()} "
                  f"({100 * logits_mask.sum().item() / logits_mask.numel():.1f}%)")

        # Build models
        self.pre_model = PhonoP2CPreModel(self.pre_cfg).to(self.device)

        self.post_model = PhonoP2CPostModel(self.post_cfg).to(self.device)
        self.post_model.logits_mask = logits_mask

        load_from = cfg.task.get("load_from")
        if load_from:
            pre_path = os.path.join(load_from, "pre_model")
            post_path = os.path.join(load_from, "post_model")
            if not os.path.isdir(pre_path) or not os.path.isdir(post_path):
                raise FileNotFoundError(
                    f"Checkpoint {load_from!r} must contain pre_model/ and post_model/"
                )
            self.pre_model = PhonoP2CPreModel.from_pretrained(pre_path).to(self.device)
            self.post_model = PhonoP2CPostModel.from_pretrained(post_path).to(self.device)
            self.post_model.logits_mask = logits_mask
            if self.terms_model is not None:
                self.terms_model = PhonoP2CPostModel.from_pretrained(
                    os.path.join(load_from, "terms_model")
                ).to(self.device)
            if self.is_main:
                print(f"Loaded model parameters from {load_from}")

        total_params = (sum(p.numel() for p in self.pre_model.parameters()) +
                        sum(p.numel() for p in self.post_model.parameters()))
        if self.terms_model is not None:
            total_params += sum(p.numel() for p in self.terms_model.parameters())
        if self.pre_cfg.split_embeddings:
            total_params += (self.pre_cfg.vocab_size + self.post_cfg.vocab_size) * self.pre_cfg.model_dim
        if self.is_main:
            print(f"Pre model:  {sum(p.numel() for p in self.pre_model.parameters()) / 1e6:.2f}M params")
            print(f"Post model: {sum(p.numel() for p in self.post_model.parameters()) / 1e6:.2f}M params")
            if self.terms_model is not None:
                print(f"Terms model: {sum(p.numel() for p in self.terms_model.parameters()) / 1e6:.2f}M params")
            print(f"Total:      {total_params / 1e6:.2f}M params")

        routing = cfg.task.get("frozen_router")
        # Float8 acceleration
        if cfg.system.ao_acceleration == 'float8':
            fp8_config = Float8LinearConfig(pad_inner_dim=True)
            self.pre_model = convert_to_float8_training(self.pre_model, module_filter_fn=module_filter_fn, config=fp8_config)
            if routing is None:
                self.post_model = convert_to_float8_training(self.post_model, module_filter_fn=module_filter_fn, config=fp8_config)
            if self.terms_model is not None:
                self.terms_model = convert_to_float8_training(
                    self.terms_model, module_filter_fn=module_filter_fn, config=fp8_config
                )

        # Gradient checkpointing: recompute layer activations in backward to
        # cut peak activation memory, letting a larger batchsize fill the ALUs.
        if cfg.system.get("gradient_checkpointing", False) and not self.distributed.is_distributed:
            self.pre_model.gradient_checkpointing = True
            self.post_model.gradient_checkpointing = routing is None
            if self.terms_model is not None:
                self.terms_model.gradient_checkpointing = True
        elif cfg.system.get("gradient_checkpointing", False) and self.is_main:
            print(
                "WARNING: gradient checkpointing is disabled under DDP: PyTorch 2.13 "
                "currently gives NJT ragged dimensions different symbolic IDs "
                "during checkpoint recomputation. This changes memory/compute "
                "usage only; the model and loss are unchanged."
            )

        # Loss function (delivered into the wrapper so the loss is computed
        # inside the compiled region for better optimization).
        self.loss_type = cfg.task.get("loss_type", "ce")
        self.loss_fn = get_loss_fn(
            loss_type=self.loss_type,
            focal_loss_alpha=cfg.task.get("focal_loss_alpha", 0.25),
            focal_loss_gamma=cfg.task.get("focal_loss_gamma", 1.0),
            label_smoothing_epsilon=cfg.task.get("label_smoothing_epsilon", None),
        )

        # Weight of the unconditional loss in the total loss.  A value of 0.0
        # disables it entirely (skipping its computation and wandb logging).
        self.unconditional_loss_lambda = cfg.task.get("unconditional_loss_lambda", 1.0)

        # Two-pass training wrapper
        self.train_wrapper = PhonoP2CTrainWrapper(
            self.pre_model, self.post_model, self.loss_fn, self.unconditional_loss_lambda,
            terms_model=self.terms_model,
        ).to(self.device)
        if load_from and self.pre_cfg.split_embeddings:
            emb = load_file(os.path.join(load_from, "embeddings.safetensors"))
            self.train_wrapper.text_embed.load_state_dict({"weight": emb["text"]})
            self.train_wrapper.pinyin_embed.load_state_dict({"weight": emb["pinyin"]})
        self.routing = None
        if routing is not None:
            if not load_from or self.terms_model is None or not self.pre_cfg.split_embeddings:
                raise ValueError("Frozen routing requires a retrieval checkpoint with shared embeddings")
            self.routing = FrozenSpan3(self.train_wrapper, routing, load_from)
            if self.is_main:
                print(f"Frozen Span3 threshold {self.routing.threshold}, training Pre and Terms only")
        self.model = self.train_wrapper

        # Compile the wrapped forward pass
        if cfg.task.compile_model:
            mode = cfg.task.get("compile_mode", "default")
            import torch._dynamo.config as dynamo_config
            dynamo_config.capture_scalar_outputs = True
            dynamo_config.capture_dynamic_output_shape_ops = True
            if self.terms_model is not None:
                self.terms_model.compile(mode=mode, dynamic=True)
            self.model = torch.compile(self.model, mode=mode, dynamic=True)

        if self.distributed.is_distributed:
            self.model = DistributedDataParallel(
                self.model,
                device_ids=[self.device.index],
                output_device=self.device.index,
                broadcast_buffers=False,
            )

        # Logging
        self.log_cfg = cfg.logging.train
        self.checkpoint_dir = self.log_cfg.checkpoint_dir
        if self.is_main:
            os.makedirs(self.checkpoint_dir, exist_ok=True)
        self.distributed.barrier()
        if self.terms_model is not None and self.terms_model.rvq is not None:
            self.terms_model.train()
            if self.is_main:
                rvq = self.terms_model.rvq
                if rvq.joint is not None:
                    extra = rvq.joint.v_refine
                    detail = f" including {extra.bits} V-only bits" if extra is not None else ""
                    print(f"Term RVQ: {rvq.joint.bits} bits for bundled KV{detail}")
                else:
                    print(f"Term RVQ: {rvq.key.bits} bits each for K and V, independent codebooks")
        if self.log_cfg.log_with_wandb and self.is_main:
            wandb.init(
                project=self.log_cfg.project_name,
                name=self.log_cfg.run_name,
                notes=self.log_cfg.get("notes", ""),
                config=OmegaConf.to_container(cfg, resolve=True),
            )

        # Data pipeline
        if self.terms_model is not None:
            self.term_dictionary = TermDictionary(
                cfg.dataset.dict_dir,
                self.tokenizer,
                **OmegaConf.to_container(cfg.dataset.term_retrieval, resolve=True),
            )
            if self.is_main:
                print(f"Dictionary: {self.term_dictionary.size:,} encodable entries")

        dataset = OmegaConf.to_container(cfg.dataset, resolve=True)
        if self.terms_model is not None and cfg.task.paired_retrieval and dataset.get("extended_dict_dir"):
            self.extended_dictionary = TermDictionary(
                dataset["extended_dict_dir"], self.tokenizer, **dataset["term_retrieval"]
            )
            if self.is_main:
                print(f"Generalization only: {self.extended_dictionary.size:,} extended entries")
        self.train_ds = Training(
            dataset,
            self.tokenizer,
            self.term_dictionary,
            cfg.task.batchsize,
            self.distributed.rank,
            self.distributed.world_size,
        )
        self.train_loader = DataLoader(
            self.train_ds, batch_size=None, collate_fn=make_collate_fn(), num_workers=cfg.system.num_workers
        )
        self.epoch_steps = len(self.train_ds)
        self.total_steps = self.epoch_steps * cfg.task.epochs
        if cfg.task.get("warmup_steps") is not None:
            warmup_steps = cfg.task.warmup_steps
        elif cfg.task.get("warmup_ratio") is not None:
            warmup_steps = int(self.total_steps * cfg.task.warmup_ratio)
        else:
            warmup_steps = 0

        # Validation dataset
        self.val_loaders = {}
        for suite in ("general", "retrieval", "generalization"):
            path = root / "val" / suite
            if not path.exists():
                continue
            data = Evaluation(path, self.tokenizer, self.term_dictionary)
            sampler = DistributedEvalSampler(
                data, rank=self.distributed.rank, world_size=self.distributed.world_size
            )
            self.val_loaders[suite] = DataLoader(
                data,
                batch_size=self.train_ds.batch,
                sampler=sampler,
                pin_memory=True,
                collate_fn=make_collate_fn(include_term_hits=True),
                num_workers=cfg.system.num_workers,
            )
        if "general" not in self.val_loaders:
            raise ValueError("Missing V3 General validation split")

        # Collect all parameters from both models
        def get_optimizer_params(model, weight_decay):
            if not any(p.requires_grad for p in model.parameters()):
                return []
            decay = set()
            no_decay = set()
            whitelist_weight_modules = (torch.nn.Linear, torch.nn.Conv1d)
            blacklist_weight_modules = (torch.nn.LayerNorm, torch.nn.RMSNorm, torch.nn.Embedding)

            for mn, m in model.named_modules():
                for pn, p in m.named_parameters():
                    fpn = f"{mn}.{pn}" if mn else pn

                    if pn.endswith('bias') or (pn == "grn_scale" and isinstance(m, ConvNeXtV2Block1d)):
                        no_decay.add(fpn)
                    elif pn.endswith('weight') and isinstance(m, whitelist_weight_modules):
                        decay.add(fpn)
                    elif pn.endswith('weight') and isinstance(m, blacklist_weight_modules):
                        no_decay.add(fpn)

            param_dict = {pn: p for pn, p in model.named_parameters()}
            inter_params = decay & no_decay
            union_params = decay | no_decay
            assert len(inter_params) == 0, f"Parameters {str(inter_params)} made it into both decay/no_decay sets!"
            assert len(param_dict.keys() - union_params) == 0, f"Parameters {str(param_dict.keys() - union_params)} were not separated!"

            optim_groups = [
                {"params": [param_dict[pn] for pn in sorted(list(decay))], "weight_decay": weight_decay},
                {"params": [param_dict[pn] for pn in sorted(list(no_decay))], "weight_decay": 0.0},
            ]
            return optim_groups

        param_groups = get_optimizer_params(self.pre_model, cfg.task.weight_decay) + \
                       get_optimizer_params(self.post_model, cfg.task.weight_decay)
        if self.terms_model is not None:
            param_groups += get_optimizer_params(self.terms_model, cfg.task.weight_decay)
        if self.pre_cfg.split_embeddings:
            for module in (self.train_wrapper.text_embed, self.train_wrapper.pinyin_embed):
                param_groups += get_optimizer_params(module, cfg.task.weight_decay)


        if cfg.task.optimizer == "adamw":
            if cfg.system.optim_8bit:
                if cfg.system.optim_paged:
                    self.optim = bnb.optim.PagedAdamW8bit(
                        param_groups,
                        lr=cfg.task.max_learning_rate,
                        weight_decay=cfg.task.weight_decay,
                        betas=tuple(cfg.task.betas),
                    )
                else:
                    self.optim = bnb.optim.AdamW8bit(
                        param_groups,
                        lr=cfg.task.max_learning_rate,
                        weight_decay=cfg.task.weight_decay,
                        betas=tuple(cfg.task.betas),
                    )
            else:
                if cfg.system.optim_paged:
                    self.optim = bnb.optim.PagedAdamW32bit(
                        param_groups,
                        lr=cfg.task.max_learning_rate,
                        weight_decay=cfg.task.weight_decay,
                        betas=tuple(cfg.task.betas),
                    )
                else:
                    self.optim = bnb.optim.AdamW32bit(
                        param_groups,
                        lr=cfg.task.max_learning_rate,
                        weight_decay=cfg.task.weight_decay,
                        betas=tuple(cfg.task.betas),
                    )
        elif cfg.task.optimizer == "ademamix":
            if cfg.system.optim_8bit:
                if cfg.system.optim_paged:
                    self.optim = bnb.optim.PagedAdEMAMix8bit(param_groups, lr=cfg.task.max_learning_rate, weight_decay=cfg.task.weight_decay)
                else:
                    self.optim = bnb.optim.PagedAdEMAMix8bit(param_groups, lr=cfg.task.max_learning_rate, weight_decay=cfg.task.weight_decay)
            else:
                if cfg.system.optim_paged:
                    self.optim = bnb.optim.PagedAdEMAMix32bit(param_groups, lr=cfg.task.max_learning_rate, weight_decay=cfg.task.weight_decay)
                else:
                    self.optim = bnb.optim.PagedAdEMAMix32bit(param_groups, lr=cfg.task.max_learning_rate, weight_decay=cfg.task.weight_decay)

        if warmup_steps >= self.total_steps:
            raise ValueError("warmup_steps must be shorter than the training budget")
        self.decay_steps = min(cfg.task.decay_steps, self.total_steps-warmup_steps)
        self.schd = get_wsd_schedule(
            self.optim,
            num_warmup_steps=warmup_steps,
            num_decay_steps=self.decay_steps,
            num_training_steps=self.total_steps,
            min_lr_ratio=cfg.task.min_learning_rate / cfg.task.max_learning_rate,
        )

        resume = load_from and not cfg.task.get("weights_only", False)
        if resume:
            optimizer_path = os.path.join(load_from, "optim_state", "optimizer.pt")
            if not os.path.isfile(optimizer_path):
                raise FileNotFoundError(f"Checkpoint {load_from!r} is missing optim_state/optimizer.pt")
            self.optim.load_state_dict(torch.load(optimizer_path, map_location=self.device))

            scheduler_path = os.path.join(load_from, "optim_state", "scheduler.pt")
            if os.path.isfile(scheduler_path):
                self.schd.load_state_dict(torch.load(scheduler_path, map_location=self.device))
            if self.is_main:
                print(f"Loaded optimizer state from {load_from}")
        self.use_amp = cfg.system.mixed_precision == "bf16"

        # Beam search metric settings
        self.beam_width = cfg.task.get("beam_width", 3)
        # Number of samples decoded per batched beam-search call (controls the
        # KV-cache memory of the decode batch, B * beam_width).
        self.beam_chunk_size = cfg.task.get("beam_chunk_size", 64)
        self.mix_history = deque(maxlen=128)
        self.step = 0
        if resume:
            cursor = Path(load_from) / "optim_state/sampling.json"
            if cursor.exists():
                state = json.loads(cursor.read_text())
                self.step = state["step"]
                for key in ("offsets", "counts", "observed"):
                    getattr(self.train_ds,key)[:] = state[key]

    def _save_checkpoint(self, save_path: str) -> None:
        if self.is_main:
            pre_to_save = self.pre_model._orig_mod if hasattr(self.pre_model, "_orig_mod") else self.pre_model
            post_to_save = self.post_model._orig_mod if hasattr(self.post_model, "_orig_mod") else self.post_model

            pre_to_save.save_pretrained(os.path.join(save_path, "pre_model"), safe_serialization=True)
            post_to_save.save_pretrained(os.path.join(save_path, "post_model"), safe_serialization=True)
            if self.terms_model is not None:
                self.terms_model.save_pretrained(os.path.join(save_path, "terms_model"), safe_serialization=True)
            if self.pre_cfg.split_embeddings:
                save_file({
                    "text": self.train_wrapper.text_embed.weight.detach().cpu(),
                    "pinyin": self.train_wrapper.pinyin_embed.weight.detach().cpu(),
                }, os.path.join(save_path, "embeddings.safetensors"))

            if self.routing is not None:
                self.routing.save(save_path)
            optim_path = os.path.join(save_path, "optim_state")
            os.makedirs(optim_path, exist_ok=True)
            state = {key:getattr(self.train_ds,key).tolist() for key in ("offsets","counts","observed")}
            (Path(optim_path)/"sampling.json").write_text(json.dumps(dict(step=self.step,**state)))
            torch.save(self.optim.state_dict(), os.path.join(optim_path, "optimizer.pt"))
            torch.save(self.schd.state_dict(), os.path.join(optim_path, "scheduler.pt"))

            config_path = os.path.join(save_path, "configs")
            os.makedirs(config_path, exist_ok=True)
            OmegaConf.save(self.cfg, os.path.join(config_path, "config.yaml"), resolve=True)
        self.distributed.barrier()

    def _forward_batch(self, batch, model=None):
        prefix_njt = batch["prefix_ids_njt"].to(self.device)
        suffix_njt = batch["suffix_ids_njt"].to(self.device)
        uncond_target_njt = batch["uncond_target_ids_njt"].to(self.device)
        postfix_njt = batch["postfix_ids_njt"].to(self.device)
        target_njt = batch["target_ids_njt"].to(self.device)
        prefix_lens = batch["prefix_lengths"].to(self.device)

        flat_prefix = prefix_njt.values()
        prefix_offsets = prefix_njt.offsets()
        flat_suffix = suffix_njt.values()
        suffix_offsets = suffix_njt.offsets()
        flat_uncond_target = uncond_target_njt.values()
        flat_postfix = postfix_njt.values()
        flat_target_ids = target_njt.values()

        prefix_seq_lens = prefix_offsets[1:] - prefix_offsets[:-1]
        min_sl_prefix = prefix_seq_lens.min().item()
        max_sl_prefix = prefix_seq_lens.max().item()

        suffix_seq_lens = suffix_offsets[1:] - suffix_offsets[:-1]
        min_sl_suffix = suffix_seq_lens.min().item()
        max_sl_suffix = suffix_seq_lens.max().item()

        full_lens = prefix_lens + suffix_seq_lens
        min_sl_full = full_lens.min().item()
        max_sl_full = full_lens.max().item()

        frozen_hidden = None
        if self.routing is not None:
            before = batch["term_positions"].numel() - prefix_lens.numel()
            frozen_hidden = self.routing.route(
                batch, self.term_dictionary.lengths, flat_postfix, suffix_offsets, min_sl_suffix, max_sl_suffix
            )
            after = batch["term_positions"].numel() - prefix_lens.numel()
            batch["route_counts"] = (before, after)
        forward_model = self.model if model is None else model
        out = forward_model(
            flat_prefix, prefix_offsets, flat_suffix, suffix_offsets,
            flat_postfix, flat_uncond_target, flat_target_ids, prefix_lens,
            min_sl_prefix, max_sl_prefix, min_sl_suffix, max_sl_suffix,
            min_sl_full, max_sl_full,
            frozen_post_hidden=frozen_hidden,
            term_inputs=term_model_inputs(batch, self.device) if self.terms_model is not None else None,
        )

        return out, flat_target_ids, suffix_offsets, flat_uncond_target

    def validate(self, model, loader, epoch, global_step, progress, suite="general"):
        model.eval()
        metrics_acc = MetricsAccumulator(ece_bins=self.cfg.task.ece_bins, ece_top_k=self.cfg.task.ece_top_k)
        beam_counts = {}
        val_cond_loss_sum = 0.0
        val_cond_tokens = 0
        val_uncond_loss_sum = 0.0
        val_uncond_tokens = 0

        pre_model = self.pre_model
        post_model = self.post_model

        # Beam membership is part of the frozen input, independent of rank.
        beam_samples: list[tuple] = []

        val_task = progress.add_task(
            f"[cyan]Validating Epoch {epoch + 1}/{self.cfg.task.epochs}",
            total=len(loader),
            postfix="",
        )

        with torch.no_grad():
            for batch in loader:
                with torch.amp.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.use_amp):
                    out, flat_target_ids, target_offsets, flat_uncond_target = self._forward_batch(
                        batch, model=model
                    )

                cond_tokens = flat_target_ids.numel()
                val_cond_loss_sum += out.conditional_loss.item() * cond_tokens
                val_cond_tokens += cond_tokens
                if out.unconditional_loss is not None:
                    uncond_tokens = int((flat_uncond_target != -100).sum().item())
                    val_uncond_loss_sum += out.unconditional_loss.item() * uncond_tokens
                    val_uncond_tokens += uncond_tokens

                # Update metrics (conditional logits are the predictions)
                metrics_acc.update(out.conditional_logits.detach(), flat_target_ids, target_offsets)

                # Use the CPU batch so deferred beam search does not retain
                # every validation target (and its backing storage) in VRAM.
                for index, (prefix_t, postfix_t, target_t) in enumerate(
                    zip(
                        batch["full_prefix_ids_njt"].unbind(),
                        batch["postfix_ids_njt"].unbind(),
                        batch["target_ids_njt"].unbind(),
                    )
                ):
                    meta = batch["meta"][index]
                    if meta["beam"] or self.cfg.task.full_beam or global_step == self.total_steps:
                        beam_samples.append(
                            (
                                prefix_t.tolist(),
                                postfix_t.tolist(),
                                target_t.tolist(),
                                batch["retrieval_terms"][index] if self.terms_model is not None else None,
                                meta,
                            )
                        )

                progress.update(val_task, advance=1, postfix=f"[red]loss: {out.loss.item():.4f}")

        # Group by pinyin length so each beam-search batch is rectangular.
        beam_groups: dict[int, list] = {}
        for prefix, pinyin, target, hits, meta in beam_samples:
            beam_groups.setdefault(len(pinyin), []).append((prefix, pinyin, target, hits, meta))

        # Standalone progress bar for the beam-search metric.
        beam_dtype = torch.bfloat16 if self.use_amp else None
        beam_task = progress.add_task(
            f"[cyan]S-ACC@{self.beam_width}-beam",
            total=len(beam_samples),
            postfix=f"[red]{len(beam_samples)} local samples",
        )
        for group in beam_groups.values():
            for i in range(0, len(group), self.beam_chunk_size):
                chunk = group[i : i + self.beam_chunk_size]
                prefixes = [c[0] for c in chunk]
                pinyins = [c[1] for c in chunk]

                def decode(hits):
                    term_inputs = (
                        term_model_inputs(collate_terms(hits), self.device) if hits is not None else None
                    )
                    with torch.amp.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.use_amp):
                        _, ids = beam_search_batch(
                            pre_model,
                            post_model,
                            prefixes,
                            pinyins,
                            beam_width=self.beam_width,
                            device=self.device,
                            dtype=beam_dtype,
                            retrieval_model=self.train_wrapper if self.pre_cfg.split_embeddings else None,
                            term_inputs=term_inputs,
                        )
                    return ids.tolist()

                paired = self.terms_model is not None and self.cfg.task.paired_retrieval
                candidates = [c[3] for c in chunk] if self.terms_model is not None else None
                predictions = decode(candidates)
                baseline = decode([[] for _ in chunk]) if paired else None
                # Each comparison uses the same frozen inputs. The extension is
                # evaluated against normal retrieval, normal retrieval against dummy.
                def record(beams, candidates, dictionary, reference, namespace=""):
                    for j, (prefix, pinyin, target, _, meta) in enumerate(chunk):
                        recalled = None
                        if dictionary is not None:
                            start, end = meta["start"], meta["end"]
                            chars = self.tokenizer.encode_context(self.tokenizer.ids_to_text(target))
                            recalled = any(
                                h.start == max(0, start)
                                and h.char_ids == chars[max(0, start):end]
                                and dictionary.lengths[h.term_id] == end - start
                                for h in candidates[j]
                            )
                        initials = sum(
                            self.tokenizer.is_pinyin_initial(self.train_ds.syllables[k]) for k in pinyin
                        )
                        retrieval.update(
                            beam_counts, meta, beams[j], target,
                            reference[j][0] if reference is not None else None,
                            recalled, len(prefix) - 1, initials, namespace=namespace,
                        )

                record(predictions, candidates, self.term_dictionary, baseline)
                if suite == "generalization" and self.extended_dictionary is not None:
                    extra = [
                        self.extended_dictionary.recall(
                            self.tokenizer.ids_to_context_text(prefix[1:]),
                            [self.train_ds.syllables[k] for k in pinyin],
                        )
                        for prefix, pinyin in zip(prefixes, pinyins)
                    ]
                    if self.routing is not None:
                        packed = dict(collate_terms(extra), retrieval_terms=extra)
                        width = len(pinyins[0])
                        self.routing.route(
                            packed, self.extended_dictionary.lengths,
                            torch.tensor(pinyins, device=self.device).flatten(),
                            torch.arange(len(extra)+1, device=self.device) * width, width, width,
                        )
                        extra = packed["retrieval_terms"]
                    record(decode(extra), extra, self.extended_dictionary, predictions, "extended")
                progress.update(beam_task, advance=len(chunk))
        progress.remove_task(beam_task)

        progress.remove_task(val_task)

        model.train()
        if self.routing is not None:
            for module in self.routing.frozen:
                module.eval()

        totals = torch.tensor(
            [
                val_cond_loss_sum,
                val_cond_tokens,
                val_uncond_loss_sum,
                val_uncond_tokens,
            ],
            dtype=torch.float64,
            device=self.device,
        )
        if self.distributed.is_distributed:
            dist.all_reduce(totals, op=dist.ReduceOp.SUM)

        avg_cond_loss = (totals[0] / totals[1].clamp_min(1)).item()
        avg_uncond_loss = (totals[2] / totals[3].clamp_min(1)).item()
        avg_val_loss = avg_cond_loss + self.unconditional_loss_lambda * avg_uncond_loss

        if self.distributed.is_distributed:
            gathered_states = [None] * self.distributed.world_size if self.is_main else None
            dist.gather_object(
                (metrics_acc.state_dict(), beam_counts),
                object_gather_list=gathered_states,
                dst=0,
                group=self.distributed.object_group,
            )
            if self.is_main:
                metrics_acc.reset()
                beam_counts = {}
                for state, counts in gathered_states:
                    metrics_acc.merge_state_dict(state)
                    for key, values in counts.items():
                        beam_counts.setdefault(key, Counter()).update(values)
                m = metrics_acc.compute()
            else:
                m = {}
        else:
            m = metrics_acc.compute()

        if self.is_main:
            beam_metrics = retrieval.scores(beam_counts, self.beam_width)
            m.update(beam_metrics)
            details = {
                "loss": avg_val_loss,
                "conditional_loss": avg_cond_loss,
                "ACC": m["acc"],
                "Top3-ACC": m["top3_acc"],
                "Top5-ACC": m["top5_acc"],
                "S-ACC": m["s_acc"],
                "ECE": m["ece"],
                **beam_metrics,
            }
            if self.unconditional_loss_lambda != 0.0:
                details["unconditional_loss"] = avg_uncond_loss
            self._write_metrics("validation", global_step, suite=suite, metrics=details)
            if self.log_cfg.log_with_wandb:
                summary = retrieval.dashboard(suite, details, self.beam_width)
                if summary:
                    wandb.log(summary, step=global_step)

        return avg_val_loss, m

    def _write_metrics(self, name, step, **data):
        with (Path(self.checkpoint_dir) / f"{name}.jsonl").open("a", encoding="utf-8") as f:
            print(json.dumps({"step": step, **data}, ensure_ascii=False), file=f)

    def _record_mix(self, batch):
        domain, lengths, initials, ctx = np.asarray(batch["meta"]).T
        chars = np.bincount(domain, weights=lengths, minlength=len(self.train_ds.groups))
        stats = np.r_[
            chars,
            initials.sum(),
            (ctx == 0).sum(),
            batch["term_positions"].numel() if "term_positions" in batch else 0,
        ].astype(np.int64)
        if self.distributed.is_distributed:
            values = torch.as_tensor(stats, device=self.device)
            dist.all_reduce(values)
            stats = values.cpu().numpy()
        self.train_ds.record(stats[:-3])
        self.mix_history.append(stats)
        result = {}
        if self.is_main:
            for window in (32, 128):
                if self.step % window or len(self.mix_history) < window:
                    continue
                totals = np.sum(list(self.mix_history)[-window:], axis=0)
                prefix = f"train/mix_{window}/"
                chars = totals[:-3].sum()
                for i, (src, _, _, _) in enumerate(self.train_ds.groups):
                    key = prefix + src
                    result[key] = result.get(key, 0) + totals[i] / chars
                result[prefix + "initial_share"] = totals[-3] / chars
                result[prefix + "empty_share"] = totals[-2] / (window * self.cfg.task.batchsize)
                result[prefix + "target_chars"] = chars / window
                result[prefix + "term_tokens"] = totals[-1] / window
            if result:
                self._write_metrics("mix", self.step, metrics=result)

    def _retrieval_metrics(self, batch, target_tokens, step):
        if self.term_dictionary is None or not self.log_cfg.log_with_wandb:
            return {}
        term_ids = batch["term_ids"]
        self.term_frequencies.update(term_ids.tolist())
        count = target_tokens.new_tensor(term_ids.numel())
        if self.distributed.is_distributed:
            dist.all_reduce(count, op=dist.ReduceOp.SUM)
        metrics = {"train/retrieval_terms_per_char": (count / target_tokens.clamp_min(1)).item()}
        interval = self.log_cfg.histogram_interval
        if interval > 0 and step % interval == 0:
            counts = np.zeros(self.term_dictionary.size, dtype=np.int64)
            if self.term_frequencies:
                ids, freq = zip(*self.term_frequencies.items())
                counts[list(ids)] = freq
            self.term_frequencies.clear()
            if self.distributed.is_distributed:
                reduced = torch.from_numpy(counts).to(self.device)
                dist.reduce(reduced, dst=0, op=dist.ReduceOp.SUM)
                counts = reduced.cpu().numpy()
            if self.is_main:
                metrics["train/retrieval_term_frequency"] = wandb.Histogram(counts)
        return metrics

    def train(self):
        # Validation intentionally bypasses the DDP wrapper: rank shards can
        # contain different batch counts, and inference needs no gradient sync.
        model = self.model.module if self.distributed.is_distributed else self.model
        cfg = self.cfg

        progress = _build_progress(cfg, disable=not self.is_main)
        global_step = self.step

        with progress:
            epoch_task = progress.add_task("[yellow]Epochs", total=cfg.task.epochs, postfix="")
            decay_start_step = max(0, self.total_steps - self.decay_steps)
            before_decay_saved = False

            for epoch in range(global_step // self.epoch_steps, cfg.task.epochs):
                self.train_ds.set_epoch(epoch, global_step % self.epoch_steps)

                batch_task = progress.add_task(
                    f"[green]Training Epoch {epoch + 1}/{self.cfg.task.epochs}",
                    total=self.epoch_steps,
                    postfix="[red]loss: N/A"
                )

                for batch in self.train_loader:
                    if not before_decay_saved and global_step == decay_start_step:
                        self._save_checkpoint(os.path.join(self.checkpoint_dir, "before_decay"))
                        before_decay_saved = True

                    self.optim.zero_grad()

                    with torch.amp.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.use_amp):
                        out, flat_target_ids, _, flat_uncond_target = self._forward_batch(batch)

                    # Each rank's CE/focal loss is a mean over its local tokens.
                    # NJT batches have different token counts, so a plain DDP
                    # average would not equal the loss of the combined global
                    # batch. Scale each local mean such that DDP's gradient
                    # average becomes an exact global token-weighted mean.
                    local_token_counts = torch.tensor(
                        [
                            flat_target_ids.numel(),
                            int((flat_uncond_target != -100).sum().item()),
                            batch["term_positions"].numel() - len(batch["prefix_lengths"])
                            if out.rvq_loss is not None else 0,
                        ],
                        dtype=torch.float64,
                        device=self.device,
                    )
                    global_token_counts = local_token_counts.clone()
                    if self.distributed.is_distributed:
                        dist.all_reduce(global_token_counts, op=dist.ReduceOp.SUM)

                    if self.distributed.is_distributed:
                        cond_scale = ddp_local_mean_scale(
                            local_token_counts[0],
                            global_token_counts[0],
                            self.distributed.world_size,
                        )
                        loss_for_backward = out.conditional_loss * cond_scale
                        if out.unconditional_loss is not None:
                            uncond_scale = ddp_local_mean_scale(
                                local_token_counts[1],
                                global_token_counts[1],
                                self.distributed.world_size,
                            )
                            loss_for_backward = loss_for_backward + (
                                self.unconditional_loss_lambda
                                * out.unconditional_loss
                                * uncond_scale
                            )
                        if out.rvq_loss is not None:
                            loss_for_backward = loss_for_backward + out.rvq_loss * ddp_local_mean_scale(
                                local_token_counts[2], global_token_counts[2], self.distributed.world_size
                            )
                    else:
                        loss_for_backward = out.loss

                    loss_for_backward.backward()

                    if cfg.task.gradient_clip_val > 0:
                        all_params = self.train_wrapper.parameters()
                        norm = torch.nn.utils.clip_grad_norm_(all_params, cfg.task.gradient_clip_val)
                    else:
                        norm = torch.tensor(0.0, device=self.device)

                    self.optim.step()
                    self.schd.step()

                    global_step += 1
                    self.step = global_step
                    train_stats = torch.stack([
                        out.conditional_loss.detach().double() * local_token_counts[0],
                        (
                            out.unconditional_loss.detach().double()
                            * local_token_counts[1]
                            if out.unconditional_loss is not None
                            else local_token_counts.new_zeros(())
                        ),
                        norm.detach().double(),
                        out.rvq_loss.detach().double() * local_token_counts[2]
                        if out.rvq_loss is not None else local_token_counts.new_zeros(()),
                    ])
                    if self.distributed.is_distributed:
                        dist.all_reduce(train_stats, op=dist.ReduceOp.SUM)
                    conditional_loss = (
                        train_stats[0] / global_token_counts[0].clamp_min(1)
                    ).item()
                    unconditional_loss = (
                        train_stats[1] / global_token_counts[1].clamp_min(1)
                    ).item()
                    scalar_loss = conditional_loss + (
                        self.unconditional_loss_lambda * unconditional_loss
                    )
                    if out.rvq_loss is not None:
                        rvq_loss = (train_stats[3] / global_token_counts[2].clamp_min(1)).item()
                        scalar_loss += rvq_loss
                    grad_norm = (
                        train_stats[2] / self.distributed.world_size
                    ).item()

                    progress.update(batch_task, advance=1, postfix=f"[red]loss: {scalar_loss:.4f}")

                    self._record_mix(batch)
                    retrieval_stats = self._retrieval_metrics(batch, global_token_counts[0], global_step)
                    if self.routing is not None:
                        counts = torch.tensor(batch["route_counts"], device=self.device)
                        if self.distributed.is_distributed:
                            dist.all_reduce(counts)
                        before, after = counts.tolist()
                        if before:
                            retrieval_stats["train/term_token_cut"] = 1 - after / before
                    if self.log_cfg.log_with_wandb and self.is_main:
                        log_data = {
                            "train/loss": scalar_loss,
                            "train/conditional_loss": conditional_loss,
                            "train/adamw_lr": self.optim.param_groups[0]["lr"],
                            "train/grad_norm": grad_norm,
                            **retrieval_stats,
                        }
                        if self.unconditional_loss_lambda != 0.0:
                            log_data["train/unconditional_loss"] = unconditional_loss
                        if out.rvq_loss is not None:
                            log_data["train/rvq_loss"] = rvq_loss
                            rvq = self.terms_model.rvq
                            if rvq.joint is not None:
                                log_data["train/rvq_kv_utilization"] = rvq.joint.utilization().item()
                                if rvq.joint.v_refine is not None:
                                    log_data["train/rvq_v_utilization"] = rvq.joint.v_refine.utilization().item()
                            else:
                                log_data["train/rvq_k_utilization"] = rvq.key.utilization().item()
                                log_data["train/rvq_v_utilization"] = rvq.value.utilization().item()
                        wandb.log(log_data, step=global_step)

                    # Validation
                    should_validate = (
                        global_step % self.log_cfg.val_interval == 0
                        or global_step == self.total_steps
                    )
                    if should_validate:
                        for suite, loader in self.val_loaders.items():
                            loss, _ = self.validate(model, loader, epoch, global_step, progress, suite)
                            if suite == "general":
                                avg_val_loss = loss

                        progress.update(
                            epoch_task,
                            postfix=f"[red]val_loss={avg_val_loss:.4f}"
                        )

                    if global_step >= self.total_steps:
                        break

                self.train_ds.finish_epoch()
                progress.update(
                    epoch_task,
                    advance=1
                )

                progress.remove_task(batch_task)

                # Pre and post models are saved individually
                if (epoch + 1) % self.log_cfg.save_interval == 0:
                    save_path = os.path.join(self.checkpoint_dir, f"epoch_{epoch + 1}")
                    self._save_checkpoint(save_path)

                if global_step >= self.total_steps:
                    break

        save_path = os.path.join(self.checkpoint_dir, "final_model")
        self._save_checkpoint(save_path)

        if self.log_cfg.log_with_wandb and self.is_main:
            wandb.finish()
