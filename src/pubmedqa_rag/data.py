from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pandas as pd
from datasets import ClassLabel, Dataset, load_dataset

from .config import ID2LABEL, LABEL2ID, DataConfig, data_dir

_LABEL_FEATURE = ClassLabel(names=[ID2LABEL[i] for i in sorted(ID2LABEL)])

SplitName = Literal["train", "dev", "test"]


@dataclass(frozen=True, slots=True)
class PubMedQARow:
    pubid: str
    question: str
    context: str
    long_answer: str
    final_decision: str
    label: int


def processed_dir() -> Path:
    return data_dir() / "processed"


def split_path(name: SplitName) -> Path:
    return processed_dir() / f"pqa_{name}.parquet"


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


def flatten(ds: Dataset) -> Dataset:
    flat = ds.map(
        _normalize_row,
        remove_columns=[c for c in ds.column_names if c != "pubid"],
        desc="normalising PubMedQA rows",
    )
    return flat.cast_column("label", _LABEL_FEATURE)


def load_pubmedqa_split(cfg: DataConfig, subset: str) -> Dataset:
    return load_dataset(cfg.dataset_id, subset, cache_dir=str(cfg.cache_dir))["train"]


def load_split(name: SplitName) -> Dataset:
    path = split_path(name)
    if not path.exists():
        raise FileNotFoundError(
            f"prepared split {name!r} not found at {path}. "
            f"run `python scripts/prepare_data.py` first."
        )
    ds = Dataset.from_parquet(str(path))
    return ds.cast_column("label", _LABEL_FEATURE)


def load_all() -> dict[SplitName, Dataset]:
    return {name: load_split(name) for name in ("train", "dev", "test")}


def to_pandas(ds: Dataset) -> pd.DataFrame:
    return ds.to_pandas()
