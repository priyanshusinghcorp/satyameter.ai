"""CPU-friendly TextCNN classifier for Natural Language Inference (NLI).

The model consumes an evidence passage (premise) and an answer claim
(hypothesis), and predicts entailment, neutral, or contradiction.
A trained checkpoint is produced by scripts/train_textcnn.py.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from satyameter.verification.nli import NLIScores

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[^\w\s]", re.UNICODE)
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
PREMISE_TOKEN = "<premise>"
HYPOTHESIS_TOKEN = "<hypothesis>"
ENCODING_VERSION = 2


def tokenize_pair(premise: str, hypothesis: str) -> list[str]:
    """Tokenize premise and hypothesis with explicit segment markers."""
    return (
        [PREMISE_TOKEN]
        + _TOKEN_RE.findall(str(premise).lower())
        + [HYPOTHESIS_TOKEN]
        + _TOKEN_RE.findall(str(hypothesis).lower())
    )


def encode_pair(
    premise: str,
    hypothesis: str,
    vocab: dict[str, int],
    max_length: int,
) -> list[int]:
    if max_length < 8:
        raise ValueError("TextCNN max_length must be at least 8 tokens.")
    # Preserve the hypothesis. The legacy encoder placed it after the entire
    # premise and then truncated at max_length, which often removed it entirely.
    # NLI is a premise/hypothesis task: the classifier must always see both sides.
    premise_tokens = _TOKEN_RE.findall(str(premise).lower())
    hypothesis_tokens = _TOKEN_RE.findall(str(hypothesis).lower())
    hypothesis_budget = min(len(hypothesis_tokens), max(8, max_length // 3))
    hypothesis_tokens = hypothesis_tokens[:hypothesis_budget]
    premise_budget = max_length - hypothesis_budget - 2
    premise_tokens = premise_tokens[:premise_budget]

    tokens = [PREMISE_TOKEN, *premise_tokens, HYPOTHESIS_TOKEN, *hypothesis_tokens]
    unk = vocab[UNK_TOKEN]
    ids = [vocab.get(token, unk) for token in tokens]
    return ids + [vocab[PAD_TOKEN]] * (max_length - len(ids))


class TextCNN:
    """Lazy-loaded TextCNN NLI predictor. Checkpoint and vocabulary are separate files."""

    def __init__(
        self,
        checkpoint_path: Path,
        vocab_path: Path,
        *,
        max_length: int = 192,
        cpu_threads: int = 2,
        batch_size: int = 16,
    ):
        self.checkpoint_path = Path(checkpoint_path)
        self.vocab_path = Path(vocab_path)
        self.max_length = max(8, int(max_length))
        self.cpu_threads = max(1, int(cpu_threads))
        self.batch_size = max(1, int(batch_size))
        self._model = None
        self._vocab: dict[str, int] | None = None
        self._torch = None
        self._checkpoint_payload = None
        self._checkpoint_vocab: dict[str, int] | None = None
        self._compatibility_checked = False
        self._compatibility_error = ""

    @property
    def description(self) -> str:
        return "TextCNN NLI (standalone)"

    @property
    def compatibility_message(self) -> str:
        _ = self.available
        return self._compatibility_error or "TextCNN checkpoint is compatible."

    @property
    def available(self) -> bool:
        if self._compatibility_checked:
            return self._checkpoint_payload is not None
        self._compatibility_checked = True
        if not self.checkpoint_path.is_file() or not self.vocab_path.is_file():
            self._compatibility_error = "TextCNN checkpoint or vocabulary is missing."
            return False
        try:
            import torch
            payload = torch.load(
                self.checkpoint_path, map_location="cpu", weights_only=True
            )
            if not isinstance(payload, dict):
                raise ValueError("Checkpoint root must be a dictionary.")
            config = payload.get("config", {})
            if not isinstance(config, dict):
                raise ValueError("Checkpoint configuration is missing or malformed.")
            version = int(config.get("encoding_version", 1))
            if version != ENCODING_VERSION:
                self._compatibility_error = (
                    "The existing TextCNN checkpoint uses an older pair encoder. "
                    "Retrain it with scripts/train_textcnn.py; Satyameter will use DeBERTa only meanwhile."
                )
                return False

            vocab = json.loads(self.vocab_path.read_text(encoding="utf-8"))
            if not isinstance(vocab, dict) or not all(
                isinstance(token, str) and isinstance(index, int) for token, index in vocab.items()
            ):
                raise ValueError("TextCNN vocabulary must map tokens to integer IDs.")
            required = {PAD_TOKEN, UNK_TOKEN, PREMISE_TOKEN, HYPOTHESIS_TOKEN}
            if not required.issubset(vocab) or vocab[PAD_TOKEN] != 0:
                raise ValueError("TextCNN vocabulary is missing required tokens or PAD must be ID 0.")
            if len(set(vocab.values())) != len(vocab) or set(vocab.values()) != set(range(len(vocab))):
                raise ValueError("TextCNN vocabulary IDs must be unique and contiguous from zero.")

            state_dict = payload.get("state_dict")
            if not isinstance(state_dict, dict) or "embedding.weight" not in state_dict:
                raise ValueError("TextCNN checkpoint is missing embedding weights.")
            embedding_shape = tuple(state_dict["embedding.weight"].shape)
            expected_embedding_dim = int(config.get("embedding_dim", 128))
            if embedding_shape != (len(vocab), expected_embedding_dim):
                raise ValueError(
                    "TextCNN checkpoint and vocabulary dimensions do not match; retrain the model."
                )
            label_order = config.get(
                "label_order", ["entailment", "neutral", "contradiction"]
            )
            if label_order != ["entailment", "neutral", "contradiction"]:
                raise ValueError("TextCNN checkpoint has an unsupported NLI class order.")
            max_length = int(config.get("max_length", self.max_length))
            if max_length < 8:
                raise ValueError("TextCNN checkpoint max_length must be at least 8.")

            # Validate all layer names and tensor shapes before advertising the
            # standalone CNN mode as available. This catches mismatched/corrupt artifacts early.
            from satyameter.verification.textcnn_network import TextCNNNetwork

            probe = TextCNNNetwork(
                vocab_size=len(vocab),
                embedding_dim=expected_embedding_dim,
                num_filters=int(config.get("num_filters", 96)),
                kernel_sizes=tuple(config.get("kernel_sizes", [2, 3, 4, 5])),
                num_classes=3,
                dropout=float(config.get("dropout", 0.35)),
            )
            probe.load_state_dict(state_dict, strict=True)
            del probe

            self._checkpoint_payload = payload
            self._checkpoint_vocab = vocab
            return True
        except Exception as exc:
            self._compatibility_error = f"TextCNN checkpoint could not be validated: {exc}"
            return False

    def _load(self) -> None:
        if self._model is not None:
            return
        if not self.available:
            raise FileNotFoundError(
                "TextCNN is not trained yet. Run "
                "python scripts/train_textcnn.py from the project root."
            )
        import torch
        from satyameter.verification.textcnn_network import TextCNNNetwork

        torch.set_num_threads(self.cpu_threads)
        self._vocab = self._checkpoint_vocab
        if self._vocab is None:
            raise RuntimeError("Validated TextCNN vocabulary is unavailable.")

        checkpoint = self._checkpoint_payload
        if checkpoint is None:
            # `available` performs version and file validation before the model
            # is selected by the application.
            _ = self.available
            checkpoint = self._checkpoint_payload
        if checkpoint is None:
            raise RuntimeError(self.compatibility_message)
        config = checkpoint.get("config", {})
        self.max_length = int(config.get("max_length", self.max_length))
        self._model = TextCNNNetwork(
            vocab_size=len(self._vocab),
            embedding_dim=int(config.get("embedding_dim", 128)),
            num_filters=int(config.get("num_filters", 96)),
            kernel_sizes=tuple(config.get("kernel_sizes", [2, 3, 4, 5])),
            num_classes=3,
            dropout=float(config.get("dropout", 0.35)),
        )
        self._model.load_state_dict(checkpoint["state_dict"])
        self._model.eval()
        self._torch = torch

    def predict(self, pairs: list[tuple[str, str]]) -> list[NLIScores]:
        """Return scores in canonical entailment/contradiction/neutral order."""
        if not pairs:
            return []
        self._load()
        assert self._model is not None and self._vocab is not None and self._torch is not None
        torch = self._torch
        all_scores: list[NLIScores] = []
        with torch.inference_mode():
            for start in range(0, len(pairs), self.batch_size):
                batch = pairs[start : start + self.batch_size]
                encoded = [
                    encode_pair(premise, hypothesis, self._vocab, self.max_length)
                    for premise, hypothesis in batch
                ]
                input_ids = torch.tensor(encoded, dtype=torch.long)
                probabilities = torch.softmax(self._model(input_ids), dim=-1)
                for row in probabilities.tolist():
                    # Training label order: 0=entailment, 1=neutral, 2=contradiction.
                    all_scores.append(
                        NLIScores(
                            entailment=float(row[0]),
                            contradiction=float(row[2]),
                            neutral=float(row[1]),
                        )
                    )
        return all_scores
