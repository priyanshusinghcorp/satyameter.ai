"""Natural Language Inference: does the evidence entail, contradict, or say nothing about a claim?"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class NLIScores:
    entailment: float
    contradiction: float
    neutral: float


def map_labels(id2label: dict) -> dict[str, int]:
    """Map a model's label names to class indexes without assuming their order."""
    mapping: dict[str, int] = {}
    for index, name in id2label.items():
        key = str(name).lower()
        if "entail" in key:
            mapping["entailment"] = int(index)
        elif "contra" in key:
            mapping["contradiction"] = int(index)
        elif "neutral" in key:
            mapping["neutral"] = int(index)
    missing = {"entailment", "contradiction", "neutral"} - set(mapping)
    if missing:
        raise ValueError(f"Model labels {id2label} are missing: {sorted(missing)}")
    return mapping


class NLIModel:
    """Lazy-loaded Hugging Face NLI cross-encoder (premise = evidence, hypothesis = claim)."""

    def __init__(
        self, model_name: str, batch_size: int = 4, max_length: int = 384, cpu_threads: int = 2
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        self.cpu_threads = max(1, int(cpu_threads))
        self._tokenizer = None
        self._model = None
        self._labels: dict[str, int] = {}

    @property
    def description(self) -> str:
        return f"DeBERTa NLI (standalone: {self.model_name})"

    def _load(self) -> None:
        if self._model is not None:
            return

        # The project's default checkpoint is DeBERTa-v3, whose config uses
        # the DeBERTa-v2 model implementation. Loading that class directly
        # avoids relying on AutoModel's lazy architecture lookup, which can
        # fail with a vague "Could not find ..." message after dependency
        # upgrades on hosted Python environments.
        try:
            import torch
            from transformers import AutoConfig, AutoTokenizer
        except Exception as exc:
            raise RuntimeError(
                "The PyTorch/Transformers runtime could not be imported. "
                "Install the pinned project dependencies with "
                "'python -m pip install -r requirements.txt' and restart the app. "
                f"Original import error: {exc}"
            ) from exc

        # Avoid excessive thread creation on entry-level dual-core CPUs.
        torch.set_num_threads(self.cpu_threads)

        try:
            config = AutoConfig.from_pretrained(self.model_name)
            tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        except Exception as exc:
            raise RuntimeError(
                f"Could not download or read the NLI model '{self.model_name}'. "
                "Check that the host can reach Hugging Face and that the model "
                "name is correct. The first run needs an Internet connection. "
                f"Original error: {exc}"
            ) from exc

        model_type = str(getattr(config, "model_type", "")).lower()
        try:
            if model_type in {"deberta-v2", "deberta_v2"}:
                from transformers.models.deberta_v2.modeling_deberta_v2 import (
                    DebertaV2ForSequenceClassification,
                )

                model_class = DebertaV2ForSequenceClassification
            elif model_type == "deberta":
                from transformers.models.deberta.modeling_deberta import (
                    DebertaForSequenceClassification,
                )

                model_class = DebertaForSequenceClassification
            else:
                from transformers import AutoModelForSequenceClassification

                model_class = AutoModelForSequenceClassification

            model = model_class.from_pretrained(self.model_name, config=config).eval()
        except Exception as exc:
            raise RuntimeError(
                f"Could not load the sequence-classification model for "
                f"'{self.model_name}' (model_type={model_type or 'unknown'}). "
                "This usually means the installed Transformers/PyTorch packages "
                "do not match the model architecture. Reinstall the versions in "
                "requirements.txt, then restart or redeploy the app. "
                f"Original model error: {exc}"
            ) from exc

        labels = map_labels(model.config.id2label)
        self._tokenizer = tokenizer
        self._model = model
        self._labels = labels

    def predict(self, pairs: list[tuple[str, str]]) -> list[NLIScores]:
        """pairs are (evidence, claim). Returns one NLIScores per pair, same order."""
        import torch

        if not pairs:
            return []
        if self.batch_size < 1:
            raise ValueError("batch_size must be at least 1.")
        if self.max_length < 16:
            raise ValueError("max_length must be at least 16 tokens.")
        self._load()
        results: list[NLIScores] = []
        for start in range(0, len(pairs), self.batch_size):
            batch = pairs[start : start + self.batch_size]
            inputs = self._tokenizer(
                [evidence for evidence, _ in batch],
                [claim for _, claim in batch],
                return_tensors="pt",
                padding=True,
                truncation="only_first",  # cut the evidence, never the claim
                max_length=self.max_length,
            )
            with torch.no_grad():
                probs = torch.softmax(self._model(**inputs).logits, dim=-1)
            for row in probs:
                results.append(
                    NLIScores(
                        entailment=float(row[self._labels["entailment"]]),
                        contradiction=float(row[self._labels["contradiction"]]),
                        neutral=float(row[self._labels["neutral"]]),
                    )
                )
        return results
