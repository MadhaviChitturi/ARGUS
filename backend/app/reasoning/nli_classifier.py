"""DeBERTa-based NLI classifier returning entailment, contradiction, and neutral probabilities."""

from __future__ import annotations

import os
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

NLILabel = Literal["entailment", "contradiction", "neutral"]


class NLIResult(BaseModel):
    """Structured NLI probability output."""

    label: NLILabel
    entailment: float = Field(..., ge=0.0, le=1.0)
    contradiction: float = Field(..., ge=0.0, le=1.0)
    neutral: float = Field(..., ge=0.0, le=1.0)
    model_name: str


def _load_nli_components(model_name: str) -> tuple[Any, Any]:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.eval()
    return tokenizer, model


class NLIClassifier:
    """Wrapper around a pretrained DeBERTa NLI checkpoint."""

    def __init__(self, model_name: Optional[str] = None) -> None:
        self.model_name = model_name or os.getenv(
            "NLI_MODEL", "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
        )
        self._tokenizer: Any = None
        self._model: Any = None

    def _ensure_loaded(self) -> None:
        if self._tokenizer is None or self._model is None:
            self._tokenizer, self._model = _load_nli_components(self.model_name)

    def predict(self, premise: str, hypothesis: str) -> NLIResult:
        """Compute entailment, contradiction, and neutral probabilities for a claim pair."""
        import torch

        self._ensure_loaded()
        inputs = self._tokenizer(
            premise,
            hypothesis,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        with torch.no_grad():
            logits = self._model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)[0].tolist()

        id2label = getattr(self._model.config, "id2label", {0: "entailment", 1: "neutral", 2: "contradiction"})
        scores: dict[str, float] = {"entailment": 0.0, "contradiction": 0.0, "neutral": 0.0}
        for idx, prob in enumerate(probs):
            lbl = str(id2label.get(idx, "")).lower()
            if "entail" in lbl:
                scores["entailment"] = round(float(prob), 4)
            elif "contra" in lbl:
                scores["contradiction"] = round(float(prob), 4)
            elif "neut" in lbl:
                scores["neutral"] = round(float(prob), 4)

        best_label: NLILabel = max(scores, key=lambda k: scores[k])  # type: ignore[assignment]
        return NLIResult(
            label=best_label,
            entailment=scores["entailment"],
            contradiction=scores["contradiction"],
            neutral=scores["neutral"],
            model_name=self.model_name,
        )
