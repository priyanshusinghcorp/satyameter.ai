"""Project settings and paths used by the app, CLI and evaluation tools."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    try:
        return max(minimum, int(os.getenv(name, str(default))))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        value = float(os.getenv(name, str(default)))
        return value if math.isfinite(value) and value >= 0 else default
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class Settings:
    # Project folders
    root: Path = ROOT
    raw_dir: Path = ROOT / "data" / "raw"
    index_dir: Path = ROOT / "data" / "index"
    cache_path: Path = ROOT / "data" / "cache.sqlite"
    history_path: Path = ROOT / "data" / "history.sqlite"
    eval_dir: Path = ROOT / "data" / "eval"
    seed_titles: Path = ROOT / "data" / "seed_titles.txt"

    # Retrieval
    embed_model: str = field(
        default_factory=lambda: os.getenv(
            "EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )
    )
    chunk_words: int = 150
    chunk_overlap: int = 25
    top_k: int = field(default_factory=lambda: _env_int("RETRIEVAL_TOP_K", 5))

    # Verification
    nli_model: str = field(
        default_factory=lambda: os.getenv(
            "NLI_MODEL", "cross-encoder/nli-deberta-v3-base"
        )
    )
    claim_k: int = field(default_factory=lambda: _env_int("CLAIM_TOP_K", 3))
    max_evidence: int = field(default_factory=lambda: _env_int("MAX_EVIDENCE", 8))
    nli_max_length: int = field(default_factory=lambda: _env_int("NLI_MAX_LENGTH", 384))
    cpu_threads: int = field(default_factory=lambda: _env_int("CPU_THREADS", 2))
    max_question_chars: int = field(
        default_factory=lambda: _env_int("MAX_QUESTION_CHARS", 1200)
    )
    textcnn_checkpoint: Path = ROOT / "models" / "textcnn_nli.pt"
    textcnn_vocab: Path = ROOT / "models" / "textcnn_vocab.json"

    # The current combined mode starts at 50/50. These values can be changed
    # after testing on a labelled Satyameter set; they are not tuned defaults.
    ensemble_deberta_weight: float = field(
        default_factory=lambda: _env_float("ENSEMBLE_DEBERTA_WEIGHT", 0.5)
    )
    ensemble_textcnn_weight: float = field(
        default_factory=lambda: _env_float("ENSEMBLE_TEXTCNN_WEIGHT", 0.5)
    )

    # Groq is the default because the language model runs online and the
    # embedding and NLI models run locally. Ollama is an optional alternative.
    llm_backend: str = field(
        default_factory=lambda: os.getenv("LLM_BACKEND", "groq").strip().lower()
    )
    groq_model: str = field(
        default_factory=lambda: os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
    )
    groq_reasoning_effort: str = field(
        default_factory=lambda: os.getenv("GROQ_REASONING_EFFORT", "low")
    )
    ollama_model: str = field(
        default_factory=lambda: os.getenv("OLLAMA_MODEL", "llama3.2:1b")
    )
    ollama_base_url: str = field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    )
    ollama_timeout_s: int = field(
        default_factory=lambda: _env_int("OLLAMA_TIMEOUT_S", 180)
    )

    @property
    def normalized_ensemble_weights(self) -> tuple[float, float]:
        """Return safe probability weights, or explain an invalid zero/zero pair."""
        weights = (self.ensemble_deberta_weight, self.ensemble_textcnn_weight)
        if any(not math.isfinite(weight) or weight < 0 for weight in weights):
            raise ValueError("Ensemble weights must be finite, non-negative numbers.")
        scale = max(weights)
        if scale <= 0:
            raise ValueError("At least one ensemble weight must be greater than zero.")
        deberta = self.ensemble_deberta_weight / scale
        textcnn = self.ensemble_textcnn_weight / scale
        total = deberta + textcnn
        return deberta / total, textcnn / total


def get_settings() -> Settings:
    return Settings()
