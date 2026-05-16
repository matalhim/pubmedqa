import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from datasets import Dataset
from huggingface_hub import hf_hub_download
from tokenizers import BertWordPieceTokenizer
from tokenizers.implementations import BaseTokenizer

from .config import ClassifierConfig, DataConfig, data_dir
from .data import (
    _LABEL_FEATURE,
    flatten,
    load_pubmedqa_split,
    processed_dir,
    split_path,
    to_pandas,
)


@dataclass(frozen=True, slots=True)
class PreparedArtifacts:
    train: Path
    dev: Path
    test: Path
    stats_json: Path
    audit_json: Path
    splits_csv: Path
    audit_csv: Path
    distribution_png: Path
    sizes: dict[str, int]


def eda_dir() -> Path:
    return data_dir() / "eda"


def _stratified_split(ds: Dataset, dev_test_ratio: float, seed: int) -> tuple[Dataset, Dataset]:
    split = ds.train_test_split(test_size=dev_test_ratio, seed=seed, stratify_by_column="label")
    return split["train"], split["test"]


def _save(ds: Dataset, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_parquet(str(path))


def _dedupe(ds: Dataset, key: str = "pubid") -> tuple[Dataset, int]:
    df = ds.to_pandas()
    before = len(df)
    df = df.drop_duplicates(subset=key, keep="first").reset_index(drop=True)
    removed = before - len(df)
    if removed == 0:
        return ds, 0
    new_ds = Dataset.from_pandas(df, preserve_index=False)
    return new_ds.cast_column("label", _LABEL_FEATURE), removed


def _compute_stats(ds: Dataset, name: str) -> dict:
    df = to_pandas(ds)
    return {
        "name": name,
        "n_examples": int(len(df)),
        "class_distribution": {
            k: float(v)
            for k, v in df["final_decision"].value_counts(normalize=True).to_dict().items()
        },
        "class_counts": {
            k: int(v) for k, v in df["final_decision"].value_counts().to_dict().items()
        },
        "context_chars": {
            k: float(v) for k, v in df["context"].str.len().describe().to_dict().items()
        },
        "question_chars": {
            k: float(v) for k, v in df["question"].str.len().describe().to_dict().items()
        },
        "long_answer_chars": {
            k: float(v) for k, v in df["long_answer"].str.len().describe().to_dict().items()
        },
    }


def _load_bert_tokenizer(model_id: str) -> BaseTokenizer:
    vocab_path = hf_hub_download(repo_id=model_id, filename="vocab.txt")
    lowercase = "uncased" in model_id.lower()
    return BertWordPieceTokenizer(vocab=vocab_path, lowercase=lowercase)


def _audit_split(ds: Dataset, name: str, tokenizer: BaseTokenizer, max_length: int) -> dict:
    df = to_pandas(ds)
    n = len(df)
    pairs = (df["question"].fillna("") + " [SEP] " + df["context"].fillna("")).tolist()
    encodings = tokenizer.encode_batch(pairs, add_special_tokens=True)
    lengths = np.array([len(e.ids) for e in encodings])
    truncated = int((lengths > max_length).sum())
    return {
        "name": name,
        "n": n,
        "empty_question": int((df["question"].str.len() == 0).sum()),
        "empty_context": int((df["context"].str.len() == 0).sum()),
        "empty_long_answer": int((df["long_answer"].str.len() == 0).sum()),
        "duplicates_pubid": int(df["pubid"].duplicated().sum()),
        "duplicates_question": int(df["question"].duplicated().sum()),
        "token_length": {
            "min": int(lengths.min()),
            "max": int(lengths.max()),
            "mean": float(lengths.mean()),
            "p50": float(np.percentile(lengths, 50)),
            "p95": float(np.percentile(lengths, 95)),
            "p99": float(np.percentile(lengths, 99)),
        },
        "truncation": {
            "max_length": max_length,
            "n_truncated": truncated,
            "rate": float(truncated / n) if n else 0.0,
        },
    }


def _write_csv_tables(stats: dict, audits: dict[str, dict], out_dir: Path) -> tuple[Path, Path]:
    splits_rows = []
    for name in ("train", "dev", "test"):
        s = stats[name]
        row = {"split": name, "n": s["n_examples"]}
        for cls in ("yes", "no", "maybe"):
            row[f"count_{cls}"] = int(s["class_counts"].get(cls, 0))
            row[f"pct_{cls}"] = round(float(s["class_distribution"].get(cls, 0.0)), 4)
        splits_rows.append(row)
    splits_path = out_dir / "splits.csv"
    pd.DataFrame(splits_rows).to_csv(splits_path, index=False)

    audit_rows = []
    for name in ("train", "dev", "test"):
        a = audits[name]
        audit_rows.append(
            {
                "split": name,
                "n": a["n"],
                "empty_question": a["empty_question"],
                "empty_context": a["empty_context"],
                "empty_long_answer": a["empty_long_answer"],
                "dup_pubid": a["duplicates_pubid"],
                "dup_question": a["duplicates_question"],
                "tok_mean": round(a["token_length"]["mean"], 1),
                "tok_p50": round(a["token_length"]["p50"], 1),
                "tok_p95": round(a["token_length"]["p95"], 1),
                "tok_p99": round(a["token_length"]["p99"], 1),
                "tok_max": a["token_length"]["max"],
                "n_truncated_512": a["truncation"]["n_truncated"],
                "truncation_rate": round(a["truncation"]["rate"], 4),
            }
        )
    audit_path = out_dir / "audit.csv"
    pd.DataFrame(audit_rows).to_csv(audit_path, index=False)

    return splits_path, audit_path


def _plot_distribution(splits: dict[str, Dataset], out_path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    plot_df = []
    for name, ds in splits.items():
        df = to_pandas(ds)[["final_decision"]].assign(split=name)
        plot_df.append(df)
    combined = pd.concat(plot_df, ignore_index=True)
    sns.countplot(
        data=combined,
        x="final_decision",
        hue="split",
        order=["yes", "no", "maybe"],
        ax=axes[0],
    )
    axes[0].set_title("Label distribution by split")
    axes[0].set_xlabel("decision")
    axes[0].set_ylabel("count")

    for name, ds in splits.items():
        lengths = to_pandas(ds)["context"].str.len()
        axes[1].hist(lengths, bins=40, alpha=0.5, label=name)
    axes[1].set_title("Context length (chars)")
    axes[1].set_xlabel("chars")
    axes[1].legend()
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out_path


def prepare(
    cfg: DataConfig | None = None,
    artificial_sample_size: int = 30_000,
    dev_test_ratio: float = 0.5,
    classifier_model: str | None = None,
    max_length: int | None = None,
) -> PreparedArtifacts:
    cfg = cfg or DataConfig()
    clf_cfg = ClassifierConfig()
    tokenizer_id = classifier_model or clf_cfg.model_name
    max_len = max_length or clf_cfg.max_length

    labeled_raw = load_pubmedqa_split(cfg, cfg.labeled_subset)
    artificial_raw = load_pubmedqa_split(cfg, cfg.artificial_subset)

    labeled = flatten(labeled_raw)
    labeled, dups_labeled = _dedupe(labeled)
    dev, test = _stratified_split(labeled, dev_test_ratio, cfg.seed)

    sample_size = min(artificial_sample_size, len(artificial_raw))
    artificial = flatten(artificial_raw.shuffle(seed=cfg.seed).select(range(sample_size)))
    artificial, dups_artificial = _dedupe(artificial)

    train_p, dev_p, test_p = split_path("train"), split_path("dev"), split_path("test")
    _save(artificial, train_p)
    _save(dev, dev_p)
    _save(test, test_p)

    out_eda = eda_dir()
    out_eda.mkdir(parents=True, exist_ok=True)

    stats = {
        "train": _compute_stats(artificial, "train"),
        "dev": _compute_stats(dev, "dev"),
        "test": _compute_stats(test, "test"),
        "config": {
            "dataset_id": cfg.dataset_id,
            "labeled_subset": cfg.labeled_subset,
            "artificial_subset": cfg.artificial_subset,
            "artificial_sample_size": sample_size,
            "dev_test_ratio": dev_test_ratio,
            "seed": cfg.seed,
        },
    }
    stats_path = out_eda / "stats.json"
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False))

    tokenizer = _load_bert_tokenizer(tokenizer_id)
    audits = {
        "train": _audit_split(artificial, "train", tokenizer, max_len),
        "dev": _audit_split(dev, "dev", tokenizer, max_len),
        "test": _audit_split(test, "test", tokenizer, max_len),
        "deduplication": {
            "labeled_removed": dups_labeled,
            "artificial_removed": dups_artificial,
        },
        "tokenizer": tokenizer_id,
        "max_length": max_len,
    }
    audit_path = out_eda / "audit.json"
    audit_path.write_text(json.dumps(audits, indent=2, ensure_ascii=False))

    distribution_png = _plot_distribution(
        {"train": artificial, "dev": dev, "test": test},
        out_eda / "distribution.png",
    )

    splits_csv, audit_csv = _write_csv_tables(stats, audits, out_eda)

    return PreparedArtifacts(
        train=train_p,
        dev=dev_p,
        test=test_p,
        stats_json=stats_path,
        audit_json=audit_path,
        splits_csv=splits_csv,
        audit_csv=audit_csv,
        distribution_png=distribution_png,
        sizes={"train": len(artificial), "dev": len(dev), "test": len(test)},
    )


def summary(artifacts: PreparedArtifacts) -> str:
    lines = ["prepared PubMedQA splits:"]
    for split, n in artifacts.sizes.items():
        lines.append(f"  {split:5s}  {n:>6d}  ->  {getattr(artifacts, split)}")
    lines.append(f"  stats  ->  {artifacts.stats_json}")
    lines.append(f"  audit  ->  {artifacts.audit_json}")
    lines.append(f"  splits.csv ->  {artifacts.splits_csv}")
    lines.append(f"  audit.csv  ->  {artifacts.audit_csv}")
    lines.append(f"  plot   ->  {artifacts.distribution_png}")
    return "\n".join(lines)
