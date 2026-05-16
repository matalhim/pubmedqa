import os
from dataclasses import dataclass, field
from pathlib import Path

LABEL2ID: dict[str, int] = {"yes": 0, "no": 1, "maybe": 2}
ID2LABEL: dict[int, str] = {v: k for k, v in LABEL2ID.items()}


def data_dir() -> Path:
    return Path(os.environ.get("PUBMEDQA_RAG_DATA_DIR", "data"))


def output_dir() -> Path:
    return Path(os.environ.get("PUBMEDQA_RAG_OUTPUT_DIR", "outputs"))


@dataclass(frozen=True, slots=True)
class DataConfig:
    dataset_id: str = "qiaojin/PubMedQA"
    labeled_subset: str = "pqa_labeled"
    artificial_subset: str = "pqa_artificial"
    unlabeled_subset: str = "pqa_unlabeled"
    cache_dir: Path = field(default_factory=lambda: data_dir() / "hf_cache")
    seed: int = 42


@dataclass(frozen=True, slots=True)
class ClassifierConfig:
    model_name: str = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
    num_labels: int = 3
    max_length: int = 512
    batch_size: int = 16
    eval_batch_size: int = 32
    learning_rate: float = 2e-5
    num_epochs: int = 3
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    gradient_accumulation_steps: int = 1
    seed: int = 42
    output_subdir: str = "classifier"

    @property
    def run_dir(self) -> Path:
        return output_dir() / self.output_subdir


@dataclass(frozen=True, slots=True)
class RetrieverConfig:
    embedding_model: str = "pritamdeka/S-PubMedBert-MS-MARCO"
    collection_name: str = "pubmedqa_contexts"
    persist_subdir: str = "chroma"
    encode_batch_size: int = 64
    index_batch_size: int = 256
    top_k: int = 5
    distance: str = "cosine"

    @property
    def persist_dir(self) -> Path:
        return data_dir() / self.persist_subdir


@dataclass(frozen=True, slots=True)
class GeneratorConfig:
    model_name: str = "BioMistral/BioMistral-7B"
    fallback_model: str = "mistralai/Mistral-7B-Instruct-v0.2"
    max_new_tokens: int = 256
    temperature: float = 0.1
    top_p: float = 0.9
    load_in_4bit: bool = True
    classification_max_new_tokens: int = 8
