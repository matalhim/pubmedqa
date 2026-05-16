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

__all__ = [
    "ID2LABEL",
    "LABEL2ID",
    "ClassifierConfig",
    "DataConfig",
    "GeneratorConfig",
    "RetrieverConfig",
    "__version__",
]
