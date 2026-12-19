"""Combine DeBERTa and TextCNN NLI probabilities."""

from __future__ import annotations

import math

from satyameter.verification.nli import NLIScores


class EnsembleNLI:
    def __init__(
        self,
        deberta,
        textcnn,
        *,
        deberta_weight: float = 0.5,
        textcnn_weight: float = 0.5,
    ):
        self.deberta = deberta
        self.textcnn = textcnn

        weights = (float(deberta_weight), float(textcnn_weight))
        if any(not math.isfinite(weight) or weight < 0 for weight in weights):
            raise ValueError("Ensemble weights must be finite, non-negative numbers.")
        scale = max(weights)
        if scale <= 0:
            raise ValueError("At least one ensemble weight must be greater than zero.")

        # Scale first so even very large but finite input values are safe to
        # normalise. The .env values do not need to add up to exactly one.
        scaled = (weights[0] / scale, weights[1] / scale)
        total = sum(scaled)
        self.deberta_weight = scaled[0] / total
        self.textcnn_weight = scaled[1] / total

    @property
    def description(self) -> str:
        return (
            "DeBERTa + TextCNN NLI ensemble "
            f"({self.deberta_weight:.0%}/{self.textcnn_weight:.0%} NLI probability average)"
        )

    def predict_with_components(self, pairs: list[tuple[str, str]]):
        if not pairs:
            return [], []

        deberta_scores = self.deberta.predict(pairs)
        textcnn_scores = self.textcnn.predict(pairs)
        if len(deberta_scores) != len(pairs) or len(textcnn_scores) != len(pairs):
            raise RuntimeError("An NLI model returned an unexpected number of scores.")

        combined = []
        details = []
        for d_score, c_score in zip(deberta_scores, textcnn_scores):
            combined.append(
                NLIScores(
                    entailment=(self.deberta_weight * d_score.entailment
                                + self.textcnn_weight * c_score.entailment),
                    contradiction=(self.deberta_weight * d_score.contradiction
                                   + self.textcnn_weight * c_score.contradiction),
                    neutral=(self.deberta_weight * d_score.neutral
                             + self.textcnn_weight * c_score.neutral),
                )
            )
            details.append({"DeBERTa": d_score, "TextCNN": c_score})

        return combined, details

    def predict(self, pairs: list[tuple[str, str]]) -> list[NLIScores]:
        return self.predict_with_components(pairs)[0]
