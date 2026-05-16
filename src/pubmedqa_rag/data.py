from collections.abc import Mapping
from dataclasses import dataclass

import pandas as pd
from datasets import ClassLabel, Dataset, DatasetDict, load_dataset

from .config import ID2LABEL, LABEL2ID, DataConfig

_LABEL_FEATURE = ClassLabel(names=[ID2LABEL[i] for i in sorted(ID2LABEL)])


@dataclass(frozen=True, slots=True)
class PubMedQARow:
    pubid: str
    question: str
    context: str
    long_answer: str
    final_decision: str
    label: int


def _join_contexts(context_field: object) -> str:
    if isinstance(context_field, Mapping):
        chunks = context_field.get("contexts") or []
    elif isinstance(context_field, list):
        chunks = context_field
    else:
        chunks = [str(context_field)]
    return " ".join(str(c).strip() for c in chunks if c).strip()


def _normalize_row(row: dict) -> dict:
    decision = (row.get("final_decision") or "").strip().lower()
    if decision not in LABEL2ID:
        decision = "maybe"
    return {
        "pubid": str(row["pubid"]),
        "question": (row.get("question") or "").strip(),
        "context": _join_contexts(row.get("context")),
        "long_answer": (row.get("long_answer") or "").strip(),
        "final_decision": decision,
        "label": LABEL2ID[decision],
    }


def _flatten(ds: Dataset) -> Dataset:
    flat = ds.map(
        _normalize_row,
        remove_columns=[c for c in ds.column_names if c not in {"pubid"}],
        desc="normalising PubMedQA rows",
    )
    return flat.cast_column("label", _LABEL_FEATURE)


def load_labeled(cfg: DataConfig) -> Dataset:
    ds = load_dataset(cfg.dataset_id, cfg.labeled_subset, cache_dir=str(cfg.cache_dir))["train"]
    return _flatten(ds)


def load_artificial(cfg: DataConfig, sample_size: int | None = None) -> Dataset:
    ds = load_dataset(cfg.dataset_id, cfg.artificial_subset, cache_dir=str(cfg.cache_dir))["train"]
    if sample_size is not None and sample_size < len(ds):
        ds = ds.shuffle(seed=cfg.seed).select(range(sample_size))
    return _flatten(ds)


def stratified_split(ds: Dataset, test_size: float = 0.1, seed: int = 42) -> DatasetDict:
    split = ds.train_test_split(test_size=test_size, seed=seed, stratify_by_column="label")
    return DatasetDict({"train": split["train"], "test": split["test"]})


def to_pandas(ds: Dataset) -> pd.DataFrame:
    return ds.to_pandas()


def class_distribution(ds: Dataset) -> dict[str, float]:
    df = to_pandas(ds)
    counts = df["final_decision"].value_counts(normalize=True).to_dict()
    return {k: float(v) for k, v in counts.items()}


def text_length_stats(ds: Dataset) -> pd.DataFrame:
    df = to_pandas(ds)
    return pd.DataFrame(
        {
            "question_chars": df["question"].str.len().describe(),
            "context_chars": df["context"].str.len().describe(),
            "long_answer_chars": df["long_answer"].str.len().describe(),
        }
    )
