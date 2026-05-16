from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import cast

import chromadb
import numpy as np
from chromadb.api.models.Collection import Collection
from sentence_transformers import SentenceTransformer
from tqdm.auto import tqdm

from .config import RetrieverConfig


@dataclass(frozen=True, slots=True)
class RetrievedDoc:
    doc_id: str
    text: str
    distance: float
    metadata: dict[str, str | int | float] | None = None


class ChromaRetriever:
    def __init__(self, cfg: RetrieverConfig, device: str | None = None) -> None:
        self.cfg = cfg
        self.encoder = SentenceTransformer(cfg.embedding_model, device=device)
        cfg.persist_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(cfg.persist_dir))
        self.collection: Collection = self.client.get_or_create_collection(
            name=cfg.collection_name,
            metadata={"hnsw:space": cfg.distance},
        )

    @property
    def size(self) -> int:
        return cast(int, self.collection.count())

    def _embed(self, texts: Sequence[str]) -> list[list[float]]:
        embeddings = self.encoder.encode(
            list(texts),
            batch_size=self.cfg.encode_batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return cast(np.ndarray, embeddings).tolist()

    def index(
        self,
        doc_ids: Sequence[str],
        texts: Sequence[str],
        metadatas: Sequence[dict[str, str | int | float]] | None = None,
        show_progress: bool = True,
    ) -> None:
        n = len(texts)
        step = self.cfg.index_batch_size
        bar = tqdm(range(0, n, step), disable=not show_progress, desc="indexing")
        for start in bar:
            end = min(start + step, n)
            chunk_ids = [str(i) for i in doc_ids[start:end]]
            chunk_text = list(texts[start:end])
            chunk_meta = list(metadatas[start:end]) if metadatas is not None else None
            embeddings = self._embed(chunk_text)
            self.collection.upsert(
                ids=chunk_ids,
                documents=chunk_text,
                embeddings=embeddings,
                metadatas=chunk_meta,
            )

    def query(self, text: str, top_k: int | None = None) -> list[RetrievedDoc]:
        k = top_k or self.cfg.top_k
        emb = self._embed([text])
        result = self.collection.query(query_embeddings=emb, n_results=k)
        ids = result["ids"][0]
        docs = result["documents"][0]
        dists = result["distances"][0]
        metas = result.get("metadatas", [[None] * len(ids)])[0]
        return [
            RetrievedDoc(doc_id=i, text=d, distance=float(dist), metadata=m)
            for i, d, dist, m in zip(ids, docs, dists, metas, strict=True)
        ]

    def batch_query(
        self, texts: Iterable[str], top_k: int | None = None
    ) -> list[list[RetrievedDoc]]:
        k = top_k or self.cfg.top_k
        texts_list = list(texts)
        emb = self._embed(texts_list)
        result = self.collection.query(query_embeddings=emb, n_results=k)
        outputs: list[list[RetrievedDoc]] = []
        for ids, docs, dists, metas in zip(
            result["ids"],
            result["documents"],
            result["distances"],
            result.get("metadatas", [[None] * k for _ in texts_list]),
            strict=True,
        ):
            outputs.append(
                [
                    RetrievedDoc(doc_id=i, text=d, distance=float(dist), metadata=m)
                    for i, d, dist, m in zip(ids, docs, dists, metas, strict=True)
                ]
            )
        return outputs

    def reset(self) -> None:
        self.client.delete_collection(self.cfg.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.cfg.collection_name,
            metadata={"hnsw:space": self.cfg.distance},
        )
