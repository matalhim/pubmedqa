from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from tqdm.auto import tqdm

from .generator import BiomedGenerator, GeneratedAnswer
from .retriever import ChromaRetriever, RetrievedDoc


@dataclass(slots=True)
class RagPrediction:
    pubid: str
    question: str
    retrieved: list[RetrievedDoc]
    predicted_label: str
    raw_label: str
    long_answer: str

    @property
    def retrieved_context(self) -> str:
        return "\n\n".join(f"[{i + 1}] {d.text}" for i, d in enumerate(self.retrieved))


class RagPipeline:
    def __init__(
        self,
        retriever: ChromaRetriever,
        generator: BiomedGenerator,
        top_k: int = 5,
        max_context_chars: int = 6000,
    ) -> None:
        self.retriever = retriever
        self.generator = generator
        self.top_k = top_k
        self.max_context_chars = max_context_chars

    def _format_context(self, docs: Sequence[RetrievedDoc]) -> str:
        parts: list[str] = []
        used = 0
        for i, doc in enumerate(docs, start=1):
            piece = f"[{i}] {doc.text}"
            if used + len(piece) > self.max_context_chars:
                break
            parts.append(piece)
            used += len(piece)
        return "\n\n".join(parts)

    def predict_one(self, pubid: str, question: str, with_generation: bool = True) -> RagPrediction:
        docs = self.retriever.query(question, top_k=self.top_k)
        context = self._format_context(docs)
        answer: GeneratedAnswer = self.generator.answer(
            question, context, with_long=with_generation
        )
        return RagPrediction(
            pubid=pubid,
            question=question,
            retrieved=docs,
            predicted_label=answer.label,
            raw_label=answer.raw_label,
            long_answer=answer.long_answer,
        )

    def predict_many(
        self,
        rows: Iterable[dict],
        with_generation: bool = True,
        show_progress: bool = True,
    ) -> list[RagPrediction]:
        rows_list = list(rows)
        predictions: list[RagPrediction] = []
        bar = tqdm(rows_list, disable=not show_progress, desc="rag predict")
        for row in bar:
            predictions.append(
                self.predict_one(
                    pubid=row["pubid"],
                    question=row["question"],
                    with_generation=with_generation,
                )
            )
        return predictions
