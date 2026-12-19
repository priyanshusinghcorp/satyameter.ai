"""The four experiment modes shown in the Satyameter dashboard."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModeConfig:
    label: str
    guarded_generation: bool
    verifier_model: str | None
    verify_claims: bool
    rewrite_allowed: bool


MODE_CONFIGS: dict[str, ModeConfig] = {
    "Guarded RAG": ModeConfig("Guarded RAG", True, "deberta", True, True),
    "CNN Verification": ModeConfig("CNN Verification", False, "textcnn", True, False),
    "Unguarded baseline": ModeConfig("Unguarded baseline", False, None, False, False),
    "Guarded RAG + CNN": ModeConfig("Guarded RAG + CNN", True, "ensemble", True, True),
}

# Starting values only. They need to be checked against human-reviewed claims
# before being described as calibrated thresholds.
SHARED_THRESHOLDS = {
    "entail": 0.55,
    "contradict": 0.90,
    "entail_ceiling": 0.20,
}

CNN_STARTING_THRESHOLDS = SHARED_THRESHOLDS
DEBERTA_STARTING_THRESHOLDS = SHARED_THRESHOLDS
ENSEMBLE_DEBERTA_THRESHOLDS = SHARED_THRESHOLDS
ENSEMBLE_CNN_THRESHOLDS = SHARED_THRESHOLDS


def get_mode_config(label: str) -> ModeConfig:
    try:
        return MODE_CONFIGS[label]
    except KeyError as exc:
        raise ValueError(f"Unknown Satyameter mode: {label!r}") from exc
