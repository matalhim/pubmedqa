from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("pubmedqa-rag")
except PackageNotFoundError:
    __version__ = "0.1.0"

from .config import (
    ID2LABEL,
    LABEL2ID,
    ClassifierConfig,
    DataConfig,
    GeneratorConfig,
    RetrieverConfig,
)
from .data import load_all, load_split

__all__ = [
    "ID2LABEL",
    "LABEL2ID",
    "ClassifierConfig",
    "DataConfig",
    "GeneratorConfig",
    "RetrieverConfig",
    "load_all",
    "load_split",
    "__version__",
]
