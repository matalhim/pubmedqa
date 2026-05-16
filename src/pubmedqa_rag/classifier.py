from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Trainer,
    TrainingArguments,
)

from .config import ID2LABEL, LABEL2ID, ClassifierConfig
from .metrics import trainer_compute_metrics


@dataclass(slots=True)
class TrainedClassifier:
    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    trainer: Trainer
    output_dir: Path
    max_length: int


def _build_text(batch: dict) -> list[str]:
    return [f"{q} [SEP] {c}" for q, c in zip(batch["question"], batch["context"], strict=True)]


def tokenize(ds: Dataset, tokenizer: PreTrainedTokenizerBase, max_length: int) -> Dataset:
    keep = {"input_ids", "attention_mask", "token_type_ids", "labels"}

    def fn(batch: dict) -> dict:
        encoded = tokenizer(
            _build_text(batch),
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        encoded["labels"] = batch["label"]
        return encoded

    remove = [c for c in ds.column_names if c not in keep and c != "label"]
    return ds.map(fn, batched=True, remove_columns=remove + ["label"])


def train(
    train_ds: Dataset,
    eval_ds: Dataset,
    cfg: ClassifierConfig,
) -> TrainedClassifier:
    run_dir = cfg.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name,
        num_labels=cfg.num_labels,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    train_tok = tokenize(train_ds, tokenizer, cfg.max_length)
    eval_tok = tokenize(eval_ds, tokenizer, cfg.max_length)

    args = TrainingArguments(
        output_dir=str(run_dir),
        num_train_epochs=cfg.num_epochs,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.eval_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        warmup_ratio=cfg.warmup_ratio,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        logging_steps=50,
        report_to="none",
        seed=cfg.seed,
        bf16=torch.cuda.is_available(),
        dataloader_num_workers=2,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_tok,
        eval_dataset=eval_tok,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=trainer_compute_metrics,
    )
    trainer.train()
    return TrainedClassifier(
        model=model,
        tokenizer=tokenizer,
        trainer=trainer,
        output_dir=run_dir,
        max_length=cfg.max_length,
    )


@torch.inference_mode()
def predict(
    clf: TrainedClassifier,
    ds: Dataset,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    clf.model.eval()
    device = clf.model.device
    tok = tokenize(ds, clf.tokenizer, clf.max_length)
    collator = DataCollatorWithPadding(clf.tokenizer)
    all_logits: list[np.ndarray] = []
    for start in range(0, len(tok), batch_size):
        end = min(start + batch_size, len(tok))
        batch_items = [tok[i] for i in range(start, end)]
        batch = collator(batch_items)
        batch.pop("labels", None)
        batch = {k: v.to(device) for k, v in batch.items()}
        out = clf.model(**batch)
        all_logits.append(out.logits.detach().cpu().numpy())
    logits = np.concatenate(all_logits, axis=0)
    probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
    probs /= probs.sum(axis=-1, keepdims=True)
    preds = probs.argmax(axis=-1)
    return preds, probs
