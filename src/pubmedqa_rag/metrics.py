from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

from .config import ID2LABEL, LABEL2ID


def _to_ids(labels: Sequence[str | int]) -> np.ndarray:
    return np.asarray([LABEL2ID[x] if isinstance(x, str) else int(x) for x in labels])


def classification_report(
    y_true: Sequence[str | int],
    y_pred: Sequence[str | int],
    y_score: np.ndarray | None = None,
) -> dict[str, Any]:
    true_ids = _to_ids(y_true)
    pred_ids = _to_ids(y_pred)
    p, r, f, _ = precision_recall_fscore_support(
        true_ids, pred_ids, average="macro", zero_division=0
    )
    acc = accuracy_score(true_ids, pred_ids)
    cm = confusion_matrix(true_ids, pred_ids, labels=list(LABEL2ID.values())).tolist()
    report: dict[str, Any] = {
        "accuracy": float(acc),
        "precision_macro": float(p),
        "recall_macro": float(r),
        "f1_macro": float(f),
        "confusion_matrix": cm,
        "labels": [ID2LABEL[i] for i in LABEL2ID.values()],
    }
    if y_score is not None:
        try:
            report["auc_macro_ovr"] = float(
                roc_auc_score(true_ids, y_score, multi_class="ovr", average="macro")
            )
        except ValueError:
            report["auc_macro_ovr"] = float("nan")
    return report


def trainer_compute_metrics(eval_pred: tuple) -> dict[str, float]:
    logits, labels = eval_pred
    if hasattr(logits, "cpu"):
        logits = logits.cpu().numpy()
    preds = np.argmax(logits, axis=-1)
    p, r, f, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
    acc = accuracy_score(labels, preds)
    probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
    probs /= probs.sum(axis=-1, keepdims=True)
    try:
        auc = float(roc_auc_score(labels, probs, multi_class="ovr", average="macro"))
    except ValueError:
        auc = float("nan")
    return {
        "accuracy": float(acc),
        "precision_macro": float(p),
        "recall_macro": float(r),
        "f1_macro": float(f),
        "auc_macro_ovr": auc,
    }


def rouge_scores(references: Sequence[str], predictions: Sequence[str]) -> dict[str, float]:
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    totals = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    n = 0
    for ref, pred in zip(references, predictions, strict=True):
        if not ref or not pred:
            continue
        scores = scorer.score(ref, pred)
        for k in totals:
            totals[k] += scores[k].fmeasure
        n += 1
    denom = max(n, 1)
    return {k: v / denom for k, v in totals.items()}


def bertscore_f1(
    references: Sequence[str],
    predictions: Sequence[str],
    model_type: str = "microsoft/deberta-large-mnli",
    batch_size: int = 32,
) -> float:
    from bert_score import score

    _, _, f1 = score(
        list(predictions),
        list(references),
        model_type=model_type,
        lang="en",
        batch_size=batch_size,
        verbose=False,
    )
    return float(f1.mean())
