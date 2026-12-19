"""Factories for the two independent claim-verification models."""

from __future__ import annotations


def build_deberta_verifier(settings):
    """Build the DeBERTa NLI verifier (standalone; no CNN combination)."""
    from satyameter.verification.nli import NLIModel

    return NLIModel(
        settings.nli_model,
        max_length=settings.nli_max_length,
        cpu_threads=settings.cpu_threads,
    )


def build_textcnn_verifier(settings, textcnn=None):
    """Return the standalone TextCNN verifier or fail clearly if it is unavailable."""
    from satyameter.verification.textcnn import TextCNN

    verifier = textcnn or TextCNN(
        settings.textcnn_checkpoint,
        settings.textcnn_vocab,
        cpu_threads=settings.cpu_threads,
    )
    if not verifier.available:
        raise RuntimeError(
            "TextCNN is not available: " + verifier.compatibility_message
        )
    return verifier


def build_ensemble_verifier(settings, deberta=None, textcnn=None):
    """Build the configurable DeBERTa + TextCNN ensemble for RAG + CNN."""
    from satyameter.verification.ensemble import EnsembleNLI

    cnn = build_textcnn_verifier(settings, textcnn)
    if deberta is None:
        deberta = build_deberta_verifier(settings)
    if hasattr(settings, "normalized_ensemble_weights"):
        deberta_weight, textcnn_weight = settings.normalized_ensemble_weights
    else:
        deberta_weight = getattr(settings, "ensemble_deberta_weight", 0.5)
        textcnn_weight = getattr(settings, "ensemble_textcnn_weight", 0.5)
    return EnsembleNLI(
        deberta,
        cnn,
        deberta_weight=deberta_weight,
        textcnn_weight=textcnn_weight,
    )


def verifier_description(verifier, model_key: str) -> str:
    """Return an explicit standalone model label for UI and run history."""
    description = getattr(verifier, "description", "")
    if description:
        return description
    if model_key == "textcnn":
        return "TextCNN NLI (standalone)"
    if model_key == "ensemble":
        return "DeBERTa + TextCNN NLI ensemble (weighted NLI probabilities)"
    model_name = getattr(verifier, "model_name", "cross-encoder/nli-deberta-v3-base")
    return f"DeBERTa NLI (standalone: {model_name})"
