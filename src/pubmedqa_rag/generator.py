import re
from dataclasses import dataclass

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from .config import GeneratorConfig

CLASSIFY_TEMPLATE = """You are a biomedical research assistant. Read the context and answer with a single word: yes, no, or maybe.

Use "yes" if the context clearly supports the affirmative answer.
Use "no" if the context clearly supports the negative answer.
Use "maybe" if the evidence is mixed, inconclusive, or insufficient to decide.

---
Context: A randomized trial of 200 patients showed that drug X reduced symptoms by 40% vs placebo (p<0.001), with no serious adverse events.
Question: Is drug X effective for the condition?
Answer: yes

---
Context: A study of 150 patients found no significant difference in outcomes between treatments A and B (HR 1.02, 95% CI 0.87-1.20).
Question: Does treatment A improve outcomes compared to B?
Answer: no

---
Context: Conflicting evidence: one study showed a 30% reduction in mortality, but another smaller study found no effect, with limited power in both.
Question: Does intervention X reduce mortality?
Answer: maybe

---
Context: {context}

Question: {question}

Answer:"""

LONG_ANSWER_TEMPLATE = (
    "You are a biomedical research assistant. Read the abstract excerpts below and "
    "write a concise conclusion (2-4 sentences) that answers the research question. "
    "Ground every claim in the provided context.\n\n"
    "Context:\n{context}\n\nQuestion: {question}\n\nConclusion:"
)

_LABEL_PATTERN = re.compile(r"\b(yes|no|maybe)\b", re.IGNORECASE)


def _resolve_model(name: str, fallback: str) -> str:
    try:
        AutoTokenizer.from_pretrained(name)
        return name
    except Exception:
        return fallback


@dataclass(slots=True)
class GeneratedAnswer:
    label: str
    raw_label: str
    long_answer: str


class BiomedGenerator:
    def __init__(self, cfg: GeneratorConfig) -> None:
        self.cfg = cfg
        model_name = _resolve_model(cfg.model_name, cfg.fallback_model)
        self.model_name = model_name

        quantization_config: BitsAndBytesConfig | None = None
        if cfg.load_in_4bit and torch.cuda.is_available():
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )

        self.tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=quantization_config,
            device_map="auto",
            dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        )
        self.model.eval()

    @torch.inference_mode()
    def _generate(self, prompt: str, max_new_tokens: int) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=3072).to(
            self.model.device
        )
        out = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=self.cfg.temperature > 0,
            temperature=max(self.cfg.temperature, 1e-5),
            top_p=self.cfg.top_p,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        generated = out[0, inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()

    def classify(self, question: str, context: str) -> tuple[str, str]:
        prompt = CLASSIFY_TEMPLATE.format(question=question, context=context)
        raw = self._generate(prompt, max_new_tokens=self.cfg.classification_max_new_tokens)
        match = _LABEL_PATTERN.search(raw)
        label = match.group(1).lower() if match else "maybe"
        return label, raw

    def long_answer(self, question: str, context: str) -> str:
        prompt = LONG_ANSWER_TEMPLATE.format(question=question, context=context)
        return self._generate(prompt, max_new_tokens=self.cfg.max_new_tokens)

    def answer(self, question: str, context: str, with_long: bool = True) -> GeneratedAnswer:
        label, raw = self.classify(question, context)
        long_text = self.long_answer(question, context) if with_long else ""
        return GeneratedAnswer(label=label, raw_label=raw, long_answer=long_text)
