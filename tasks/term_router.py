"""Fit a relevance head on frozen Slim features and measure paired beam accuracy."""

import hashlib
import json
from collections import Counter, defaultdict
from functools import partial
from itertools import islice
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from omegaconf import OmegaConf
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader

from datasets_pipeline.dataset import collate_terms, term_model_inputs
from datasets_pipeline.loader import Evaluation, Training
from dicts_pipeline.term_retrieval import TermDictionary
from model.beam_search import beam_search_batch
from model.model import PhonoP2CPostModel, PhonoP2CPreModel
from model.term_router import RelevanceRouter, pack, score, thresholds
from model.wrapper import PhonoP2CTrainWrapper
from tokenizer import P2CTokenizer


def load_frozen(root, tok):
    pre = PhonoP2CPreModel.from_pretrained(root / "pre_model")
    post = PhonoP2CPostModel.from_pretrained(root / "post_model")
    terms = PhonoP2CPostModel.from_pretrained(root / "terms_model")
    if not torch.equal(post.logits_mask, tok.create_possibility_map()):
        raise ValueError("Checkpoint vocabulary mismatch")
    model = PhonoP2CTrainWrapper(pre, post, None, 0, terms)
    embeddings = load_file(root / "embeddings.safetensors")
    model.text_embed.load_state_dict({"weight": embeddings["text"]})
    model.pinyin_embed.load_state_dict({"weight": embeddings["pinyin"]})
    return model.requires_grad_(False).eval()


def priors(root, dataset, size):
    source = Path(dataset["dict_dir"]) / "dict.csv"
    meta = json.loads((root / "metadata.json").read_text())
    if hashlib.sha256(source.read_bytes()).hexdigest() != meta["sha256"][str(source)]:
        raise ValueError("Experience dictionary mismatch")
    table = pq.read_table(
        root / "stats.parquet", columns=["term_id", "matched_count", "matched_tokens", "capped_nll"]
    )
    if not np.array_equal(table["term_id"].to_numpy(), np.arange(size)):
        raise ValueError("Experience term IDs mismatch")
    count = table["matched_count"].to_numpy()
    nll = table["capped_nll"].to_numpy() / np.maximum(1, table["matched_tokens"].to_numpy())
    return np.column_stack((count > 0, np.log1p(count) / 5, nll)).astype(np.float32)


def fit(task, batches, model, router, log):
    optimizer = torch.optim.AdamW(router.parameters(), lr=task.learning_rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, task.steps, eta_min=task.learning_rate / 10
    )
    device = model.text_embed.weight.device
    weight = torch.tensor(task.positive_weight, device=device)
    totals = np.zeros(3)
    for step in range(1, task.steps + 1):
        batch = next(batches)
        y = torch.as_tensor(batch[-2], device=device)
        logits = score(model, router, batch)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y, pos_weight=weight)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(router.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        totals += [loss.item() * len(y), batch[-2].sum(), len(y)]
        if step == 1 or step % 25 == 0 or step == task.steps:
            log(
                {
                    "train/step": step,
                    "train/loss": totals[0] / totals[2],
                    "train/positive_fraction": totals[1] / totals[2],
                    "train/lr": schedule.get_last_lr()[0],
                }
            )
            totals.fill(0)
    router.eval()
    scores, sizes = [], []
    with torch.no_grad():
        for _ in range(task.calibration_steps):
            batch = next(batches)
            scores.append(score(model, router, batch).cpu().numpy())
            sizes.append(batch[-1])
    return thresholds(np.concatenate(scores), np.concatenate(sizes), task.cuts)


def measure(row, beams, baseline, keep, good, index):
    hits, y, meta = row["retrieval_terms"], row["target_ids"], row["meta"]
    sizes = [len(h.char_ids) for h in hits]
    c = Counter(
        n=1,
        tokens=sum(sizes),
        kept=sum(n for n, k in zip(sizes, keep) if k),
        positive=int(sum(good)),
        retained=int(sum(good[keep])),
        top1=int(beams[0] == y),
        top3=int(y in beams),
        base1=int(baseline[0] == y),
        base3=int(y in baseline),
        harm=int(baseline[0] == y and beams[0] != y),
        rescue=int(baseline[0] != y and beams[0] == y),
    )
    a, b = max(0, meta["start"]), meta["end"]
    if b > a:
        matched = [
            i
            for i, h in enumerate(hits)
            if good[i]
            and h.start == a
            and sizes[i] == b - a
            and index.lengths[h.term_id] == b - meta["start"]
        ]
        c.update(
            terms=1,
            recalled=int(bool(matched)),
            survived=int(any(keep[i] for i in matched)),
            correct=int(beams[0][a:b] == y[a:b]),
            base_correct=int(baseline[0][a:b] == y[a:b]),
            correct3=int(any(z[a:b] == y[a:b] for z in beams)),
        )
    return c


def metrics(c):
    n = c["n"]
    m = dict(
        top1=c["top1"] / n,
        top3=c["top3"] / n,
        loss1_pp=100 * (c["base1"] - c["top1"]) / n,
        loss3_pp=100 * (c["base3"] - c["top3"]) / n,
        tokens_per_sample=c["kept"] / n,
        harm=c["harm"] / n,
        rescue=c["rescue"] / n,
    )
    if c["tokens"]:
        m["token_cut"] = 1 - c["kept"] / c["tokens"]
    if c["positive"]:
        m["positive_retention"] = c["retained"] / c["positive"]
    if c["terms"]:
        m.update(
            term_acc=c["correct"] / c["terms"],
            term_top3=c["correct3"] / c["terms"],
            term_loss_pp=100 * (c["base_correct"] - c["correct"]) / c["terms"],
            term_recall=c["survived"] / c["terms"],
        )
    if c["recalled"]:
        m["term_retention"] = c["survived"] / c["recalled"]
    return m


@torch.no_grad()
def evaluate(task, data, index, stats, model, router, levels):
    groups = defaultdict(list)
    for i, row in enumerate(islice(data.data, task.eval_limit)):
        groups[len(row["pinyin"])].append(i)
    device = model.text_embed.weight.device
    results = defaultdict(lambda: defaultdict(Counter))
    for length, indices in groups.items():
        for start in range(0, len(indices), task.beam_batch):
            rows = [data[i] for i in indices[start : start + task.beam_batch]]
            batch = pack(rows, index, stats, span3=task.get("span3", False))
            logits = score(model, router, batch).cpu().numpy()
            bounds = np.cumsum([len(r["retrieval_terms"]) for r in rows])[:-1]
            labels = np.split(batch[-2], bounds)
            x = [r["full_prefix_ids"] for r in rows]
            p = [r["postfix_ids"] for r in rows]
            baseline = None
            for cut, threshold in {0.0: -np.inf, **levels}.items():
                masks = np.split(logits >= threshold, bounds)
                selected = [
                    [h for h, k in zip(r["retrieval_terms"], mask) if k] for r, mask in zip(rows, masks)
                ]
                inputs = term_model_inputs(collate_terms(selected), device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    beams = beam_search_batch(
                        model.pre_model,
                        model.post_model,
                        x,
                        p,
                        device=device,
                        dtype=torch.bfloat16,
                        retrieval_model=model,
                        term_inputs=inputs,
                    )[1].tolist()
                if baseline is None:
                    baseline = beams
                for row, pred, base, keep, good in zip(rows, beams, baseline, masks, labels):
                    counts = measure(row, pred, base, keep, good, index)
                    initials = sum(
                        index.tokenizer.is_pinyin_initial(data.syllables[t]) for t in row["postfix_ids"]
                    )
                    spelling = "full" if not initials else "initials" if initials == length else "mixed"
                    for group in ("all", "bucket/" + row["meta"]["bucket"], "pinyin/" + spelling):
                        results[cut][group].update(counts)
        print("completed length", length, "samples", len(indices), flush=True)
    return {
        cut: {group: dict(counts=c, metrics=metrics(c)) for group, c in groups.items()}
        for cut, groups in results.items()
    }


def experiment(cfg, out, log):
    task = cfg.task
    dataset = OmegaConf.to_container(cfg.dataset, resolve=True)
    base = Path(dataset["dataset_dir"])
    torch.manual_seed(task.seed)
    tok = P2CTokenizer.from_config(dataset["vocabs_config"])
    tok.load_character_pinyin_frequency(base / "frequency.json")
    model = load_frozen(Path(task.checkpoint), tok)
    span_only = task.stats_dir is None
    span3 = task.get("span3", False)
    if span3 and not span_only:
        raise ValueError("Span3 requires stats_dir: null")
    router = RelevanceRouter(model.text_embed.embedding_dim, span_only=span_only, span3=span3)
    log(
        {
            "router/parameters": sum(p.numel() for p in router.parameters()),
            "router/trainable_backbone": sum(p.numel() for p in model.parameters() if p.requires_grad),
        }
    )
    index = TermDictionary(dataset["dict_dir"], tok, **dataset["term_retrieval"])
    stats = None if span_only else priors(Path(task.stats_dir), dataset, index.size)
    train = Training(dataset, tok, index, task.batch_size)
    if task.steps + task.calibration_steps > len(train):
        raise ValueError("Training and calibration must fit in one permutation")
    train.set_epoch(0)
    workers = cfg.system.num_workers
    loader = DataLoader(
        train,
        batch_size=None,
        collate_fn=partial(pack, index=index, stats=stats, span3=span3),
        num_workers=workers,
        multiprocessing_context="fork" if workers else None,
    )
    batches = iter(loader)
    model.to(cfg.system.device)
    router.to(cfg.system.device)
    levels = fit(task, batches, model, router, log)
    del batches, loader, train
    save_file(router.state_dict(), out / "router.safetensors")
    (out / "thresholds.json").write_text(json.dumps(levels, indent=2))
    print("thresholds", levels, flush=True)
    reports = {}
    for suite in ("retrieval", "generalization", "extended", "general"):
        path = base / "val" / suite
        if suite == "extended":
            path = base / "val/generalization"
            directory = Path(dataset["extended_dict_dir"])
            if stats is not None:
                original = (Path(dataset["dict_dir"]) / "dict.csv").read_bytes()
                with (directory / "dict.csv").open("rb") as stream:
                    if stream.read(len(original)) != original:
                        raise ValueError("Extended vocabulary must append to the original dictionary")
            active = TermDictionary(directory, tok, **dataset["term_retrieval"])
            features = None if span_only else np.pad(stats, ((0, active.size - index.size), (0, 0)))
        else:
            active, features = index, stats
        print("evaluating", suite, flush=True)
        report = evaluate(task, Evaluation(path, tok, active), active, features, model, router, levels)
        reports[suite] = report
        (out / f"{suite}.json").write_text(json.dumps(report, indent=2))
        for cut, groups in report.items():
            log(
                {
                    f"{suite}/target_cut": cut,
                    **{f"{suite}/{k}": v for k, v in groups["all"]["metrics"].items()},
                }
            )
    return reports


def log_router_loss(run, values):
    # Use the optimizer step as the native x axis. Keep all diagnostics local.
    if "train/loss" in values:
        run.log({"train/loss": float(values["train/loss"])}, step=values["train/step"])


def router_comparison(reports):
    """One table for all operating points, without per-cut scalar histories."""
    fields = ["token_cut", "positive_retention", "term_retention", "loss1_pp", "loss3_pp", "term_loss_pp"]
    rows = []
    for suite, report in reports.items():
        for cut, groups in report.items():
            metrics = groups["all"]["metrics"]
            rows.append([suite, cut, *(metrics.get(key) for key in fields)])
    return ["suite", "target_cut", *fields], rows


def run_term_router(cfg):
    task, logging = cfg.task, cfg.logging.train
    if not task.cuts or not all(0 < c < 1 for c in task.cuts) or min(task.steps, task.calibration_steps) < 1:
        raise ValueError(
            "Expected positive training and calibration steps and cuts strictly between zero and one"
        )
    out = Path(logging.checkpoint_dir)
    out.mkdir(parents=True, exist_ok=False)
    config = {
        k: OmegaConf.to_container(cfg[k], resolve=True) for k in ("task", "dataset", "logging", "system")
    }
    (out / "config.json").write_text(json.dumps(config, indent=2))
    run = None
    if logging.log_with_wandb:
        import wandb

        run = wandb.init(project=logging.project_name, name=logging.run_name, config=config)
        (out / "run_url.txt").write_text(run.url or "")

    def log(values):
        print(values, flush=True)
        if run is not None:
            log_router_loss(run, values)

    try:
        reports = experiment(cfg, out, log)
        if run is not None:
            columns, rows = router_comparison(reports)
            run.log({"general/comparison": wandb.Table(columns=columns, data=rows)})
    except BaseException:
        if run is not None:
            run.finish(exit_code=1)
        raise
    if run is not None:
        run.finish()
