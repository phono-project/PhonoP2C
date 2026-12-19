"""Paired, free-decoding scores on a fixed set of inputs."""

from collections import Counter


def update(counts, row, beams, target, baseline, recalled, prefix_length, initials, namespace=""):
    n = len(target)
    length = "1-2" if n <= 2 else "3-5" if n <= 5 else "6-10" if n <= 10 else "11-32"
    context = (
        "0"
        if not prefix_length
        else "1-8" if prefix_length <= 8 else "9-32" if prefix_length <= 32 else "33+"
    )
    spelling = "full" if not initials else "initials" if initials == n else "mixed"
    tags = [
        "",
        "bucket/" + row["bucket"],
        "source/" + row["source"],
        "length/" + length,
        "context/" + context,
        "pinyin/" + spelling,
    ]
    if row["industry"]:
        tags.append("industry/" + row["industry"])
    values = Counter(
        n=1,
        top1=int(beams[0] == target),
        topk=int(target in beams),
        multi=int(any(b in row["references"] for b in beams)),
    )
    if baseline is not None:
        values.update(
            rescue=int(baseline != target and beams[0] == target),
            harm=int(baseline == target and beams[0] != target),
        )
    start, end = max(row["start"], 0), row["end"]
    if end > start:
        correct = beams[0][start:end] == target[start:end]
        values.update(
            terms=1, term_correct=int(correct),
            term_topk=int(any(b[start:end] == target[start:end] for b in beams)),
        )
        if baseline is not None:
            values["baseline_term"] = int(baseline[start:end] == target[start:end])
        if recalled is not None:
            values.update(recalled=int(recalled), used=int(recalled and correct))
    for tag in tags:
        key = f"{namespace}/{tag}".strip("/")
        counts.setdefault(key, Counter()).update(values)


def scores(counts, width):
    out = {}
    for tag, c in counts.items():
        prefix = tag + "/" if tag else ""
        n = c["n"]
        out[prefix + "beam_samples"] = n
        out[prefix + "Beam-Top1"] = c["top1"] / n
        out[prefix + f"S-ACC@{width}-beam"] = c["topk"] / n
        out[prefix + "MultiRef-TopK"] = c["multi"] / n
        if "rescue" in c:
            out[prefix + "Retrieval-Rescue"] = c["rescue"] / n
            out[prefix + "Retrieval-Harm"] = c["harm"] / n
            out[prefix + "Retrieval-Gain"] = (c["rescue"] - c["harm"]) / n
        if c["terms"]:
            out[prefix + "Term-ACC"] = c["term_correct"] / c["terms"]
            out[prefix + f"Term-ACC@{width}-beam"] = c["term_topk"] / c["terms"]
            if "baseline_term" in c:
                out[prefix + "Term-Gain"] = (c["term_correct"] - c["baseline_term"]) / c["terms"]
            if "recalled" in c:
                out[prefix + "Term-Recall"] = c["recalled"] / c["terms"]
            if c["recalled"]:
                out[prefix + "Term-ACC-given-recall"] = c["used"] / c["recalled"]
    return out


def dashboard(suite, scores, width):
    """Keep the online comparison small even as new slices are added locally."""
    if suite == "general":
        keys = ("conditional_loss", "ACC", "S-ACC", f"S-ACC@{width}-beam", "Retrieval-Gain", "Retrieval-Harm")
        fields = {k: f"val/{k}" for k in keys}
    elif suite == "retrieval":
        fields = {
            "Term-ACC": "retrieval/Term-ACC",
            "Term-Gain": "retrieval/Term-Gain",
            "Retrieval-Gain": "retrieval/Retrieval-Gain",
            "bucket/wrong/Retrieval-Harm": "retrieval/Wrong-Harm",
        }
    elif suite == "generalization":
        fields = {
            "bucket/in_vocab/Term-Gain": "generalization/InVocab-Term-Gain",
            "bucket/oov_rare/Term-ACC": "generalization/OOV-Term-ACC",
            "extended/bucket/oov_rare/Term-Gain": "generalization/OOV-Extended-Term-Gain",
        }
    else:
        raise ValueError(f"Unknown validation suite: {suite}")
    return {name: scores[key] for key, name in fields.items() if key in scores}
