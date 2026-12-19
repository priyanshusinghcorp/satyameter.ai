"""Claim-level verification: Supported / Contradicted / Not Found, plus answer-level scores."""

from __future__ import annotations

import math
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field, replace
from enum import Enum

from satyameter.ingestion.chunker import Chunk
from satyameter.verification.claims import extract_claims
from satyameter.verification.nli import NLIScores


NEGATION_RE = re.compile(r"\b(never|not|no|none|neither|nor|cannot)\b|n't\b", re.IGNORECASE)
TOKEN_RE = re.compile(r"[a-z]+|\d+", re.IGNORECASE)
STOPWORDS = {
    "a", "an", "the", "on", "at", "to", "by", "of", "and", "in", "was",
    "is", "are", "were", "be", "been", "being", "did", "does", "do", "what",
    "when", "where", "who", "which", "that", "this", "it", "its", "for", "from",
    "with", "as", "how", "much", "many", "about", "into", "after", "before",
}
MONTHS = {
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
}
# Lightweight lexical equivalents help date/event claims retrieve passages whose
# wording differs from the claim (e.g. "returned" vs. "splashdown"). These
# equivalents only affect candidate retrieval; NLI still makes the verdict.
TERM_ALIASES = {
    "return": {"return", "returned", "returning", "splashdown", "splashed", "recovered", "recovery"},
    "returned": {"return", "returned", "returning", "splashdown", "splashed", "recovered", "recovery"},
    "returning": {"return", "returned", "returning", "splashdown", "splashed", "recovered", "recovery"},
    "splashdown": {"return", "returned", "returning", "splashdown", "splashed", "recovered", "recovery"},
    "launched": {"launch", "launched", "launching", "liftoff", "lifted"},
    "launch": {"launch", "launched", "launching", "liftoff", "lifted"},
    "landed": {"land", "landed", "landing", "touchdown"},
    "landing": {"land", "landed", "landing", "touchdown"},
}


def is_negated(claim: str) -> bool:
    """True if the claim asserts an absence ('never', 'did not'...)."""
    return bool(NEGATION_RE.search(claim))


def _tokens(text: str) -> set[str]:
    return {token.lower() for token in TOKEN_RE.findall(text)}


def _query_terms(claim: str) -> list[str]:
    """Keep informative words, dates and numbers; discard grammatical glue."""
    terms = []
    seen = set()
    for token in TOKEN_RE.findall(claim.lower()):
        if token in STOPWORDS or (len(token) == 1 and not token.isdigit()) or token in seen:
            continue
        seen.add(token)
        terms.append(token)
    return terms


def _claim_date(claim: str):
    """Extract a month/day/year constraint without treating unrelated dates as matches."""
    text = claim.lower().replace("–", "-").replace("—", "-")
    month_pattern = "|".join(sorted(MONTHS, key=len, reverse=True))
    match = re.search(
        rf"\b({month_pattern})\s*(?:(\d{{1,2}})\s*-\s*)?(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s*(\d{{4}}))?\b",
        text,
    )
    if match:
        return match.group(1), match.group(3), match.group(4)
    # Also accept day-month-year wording (e.g. 24 July 1969).
    match = re.search(
        rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s*({month_pattern})(?:,?\s*(\d{{4}}))?\b",
        text,
    )
    if match:
        return match.group(2), match.group(1), match.group(3)
    return None


def _date_match_score(claim_date, haystack_text: str) -> float:
    """Return 1.0 for the exact date, 0.75 for month/day without the year."""
    month, day, year = claim_date
    normalized = haystack_text.lower().replace("–", "-").replace("—", "-")
    month_day = re.search(
        rf"\b{re.escape(month)}\s*(?:(?:\d{{1,2}})\s*-\s*)?{re.escape(day)}(?:st|nd|rd|th)?\b",
        normalized,
    )
    if not month_day:
        # Day-month form.
        month_day = re.search(
            rf"\b{re.escape(day)}(?:st|nd|rd|th)?\s*{re.escape(month)}\b",
            normalized,
        )
    if not month_day:
        return 0.0
    if not year:
        return 1.0
    nearby = normalized[month_day.start():month_day.end() + 12]
    return 1.0 if re.search(rf"\b{re.escape(year)}\b", nearby) else 0.75


def _lexical_score(
    terms: list[str], date_constraint, full_text: str, haystack: set[str]
) -> float:
    """Score one passage using cached tokens and the original date rules."""
    if not terms:
        return 0.0

    earned = 0.0
    total = 0.0
    date_terms = set()
    if date_constraint:
        month, day, year = date_constraint
        date_terms.update({month, day})
        if year:
            date_terms.add(year)
        date_weight = 1.5 + 2.0 + (2.0 if year else 0.0)
        total += date_weight
        earned += date_weight * _date_match_score(date_constraint, full_text)

    for term in terms:
        if term in date_terms:
            continue
        weight = 2.0 if term.isdigit() else (1.5 if term in MONTHS else 1.0)
        total += weight
        if term in haystack:
            earned += weight
            continue
        aliases = TERM_ALIASES.get(term, set())
        if aliases and haystack.intersection(aliases):
            earned += weight * 0.75
    return earned / total if total else 0.0


def lexical_relevance(claim: str, chunk: Chunk) -> float:
    """Weighted query-term coverage with month/day/year matching as one fact."""
    terms = _query_terms(claim)
    full_text = f"{chunk.doc_title} {chunk.section} {chunk.text}"
    return _lexical_score(terms, _claim_date(claim), full_text, _tokens(full_text))


class _LexicalCorpusIndex:
    """A small inverted index for fast keyword and date candidate lookup."""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.full_text: list[str] = []
        self.tokens: list[set[str]] = []
        self.text_tokens: list[set[str]] = []
        self.postings: dict[str, list[int]] = defaultdict(list)
        self.by_section: dict[tuple[str, str], list[int]] = defaultdict(list)
        self.position_by_id: dict[str, int] = {}

        for position, chunk in enumerate(chunks):
            full_text = f"{chunk.doc_title} {chunk.section} {chunk.text}"
            tokens = _tokens(full_text)
            self.full_text.append(full_text)
            self.tokens.append(tokens)
            self.text_tokens.append(_tokens(chunk.text))
            self.position_by_id[chunk.chunk_id] = position
            self.by_section[(chunk.doc_title, chunk.section)].append(position)
            for token in tokens:
                self.postings[token].append(position)

    def score(self, claim: str, position: int) -> float:
        return _lexical_score(
            _query_terms(claim), _claim_date(claim),
            self.full_text[position], self.tokens[position],
        )

    def search(self, claim: str, limit: int) -> list[tuple[float, int, Chunk]]:
        terms = _query_terms(claim)
        if not terms:
            return []

        search_terms = set(terms)
        date_constraint = _claim_date(claim)
        if date_constraint:
            search_terms.update(date_constraint)
        for term in tuple(search_terms):
            search_terms.update(TERM_ALIASES.get(term, ()))

        positions: set[int] = set()
        for term in search_terms:
            positions.update(self.postings.get(term, ()))

        ranked = []
        for position in positions:
            score = _lexical_score(
                terms, date_constraint,
                self.full_text[position], self.tokens[position],
            )
            if score > 0:
                ranked.append((score, position, self.chunks[position]))
        ranked.sort(key=lambda item: (-item[0], item[1]))
        return ranked[:limit]

    def nearby(self, primary: Chunk, distance: int = 2) -> list[int]:
        position = self.position_by_id.get(primary.chunk_id)
        if position is None:
            return []
        group = self.by_section.get((primary.doc_title, primary.section), ())
        return [
            other for other in group
            if other != position
            and 0 < abs(self.chunks[other].chunk_index - primary.chunk_index) <= distance
        ]


def _get_lexical_index(index) -> _LexicalCorpusIndex | None:
    """Build the lexical index once for each loaded vector index."""
    chunks = getattr(index, "chunks", None)
    if not chunks:
        return None
    cached = getattr(index, "_satyameter_lexical_index", None)
    if cached is None:
        cached = _LexicalCorpusIndex(chunks)
        try:
            setattr(index, "_satyameter_lexical_index", cached)
        except (AttributeError, TypeError):
            # Some test doubles are immutable; they still get the correct,
            # slightly slower fallback below.
            return cached
    return cached


def _candidate_pool(claim: str, index, answer_hits: list | None, claim_k: int):
    """Merge semantic, keyword and answer-context hits before NLI scoring."""
    pool_size = max(20, claim_k * 5)
    records: dict[str, dict] = {}

    for hit in index.search(claim, k=pool_size):
        records[hit.chunk.chunk_id] = {
            "chunk": hit.chunk, "dense_score": float(hit.score), "source": "claim",
        }

    for hit in answer_hits or []:
        current = records.get(hit.chunk.chunk_id)
        if current is None:
            records[hit.chunk.chunk_id] = {
                "chunk": hit.chunk, "dense_score": float(hit.score), "source": "answer",
            }

    all_chunks = getattr(index, "chunks", None)
    lexical_index = _get_lexical_index(index) if all_chunks else None
    if lexical_index is not None:
        lexical_hits = lexical_index.search(claim, pool_size)
        for lexical_score, _position, chunk in lexical_hits:
            records.setdefault(
                chunk.chunk_id,
                {"chunk": chunk, "dense_score": None, "source": "lexical"},
            )

    ranked = []
    for record in records.values():
        chunk = record["chunk"]
        if lexical_index is not None:
            position = lexical_index.position_by_id.get(chunk.chunk_id)
            lexical_score = lexical_index.score(claim, position) if position is not None else 0.0
        else:
            lexical_score = lexical_relevance(claim, chunk)

        dense_score = record["dense_score"]
        if dense_score is None:
            combined = lexical_score
        else:
            # Cosine scores are mapped to [0, 1] before blending with the
            # keyword score. Exact dates and numbers still get useful weight.
            dense_normalized = max(0.0, min(1.0, (dense_score + 1.0) / 2.0))
            combined = 0.60 * lexical_score + 0.40 * dense_normalized
        ranked.append((combined, lexical_score, record["source"], chunk))

    ranked.sort(key=lambda item: item[0], reverse=True)
    return ranked


def _adjacent_context(index, primary: Chunk, claim: str, max_neighbors: int = 1) -> list[Chunk]:
    """Add a nearby passage from the same section when it helps with context."""
    if max_neighbors <= 0:
        return []

    lexical_index = _get_lexical_index(index)
    if lexical_index is not None:
        positions = lexical_index.nearby(primary)
        neighbors = [
            (lexical_index.score(claim, position), lexical_index.chunks[position])
            for position in positions
        ]
    else:
        all_chunks = getattr(index, "chunks", None)
        if not all_chunks:
            return []
        neighbors = [
            (lexical_relevance(claim, chunk), chunk)
            for chunk in all_chunks
            if chunk.chunk_id != primary.chunk_id
            and chunk.doc_title == primary.doc_title
            and chunk.section == primary.section
            and 0 < abs(chunk.chunk_index - primary.chunk_index) <= 2
        ]

    neighbors.sort(
        key=lambda item: (item[0], -abs(item[1].chunk_index - primary.chunk_index)),
        reverse=True,
    )
    selected = []
    word_count = len(primary.text.split())
    for relevance, neighbor in neighbors:
        if relevance < 0.12:
            continue
        neighbor_words = len(neighbor.text.split())
        if word_count + neighbor_words > 210:
            continue
        selected.append(neighbor)
        word_count += neighbor_words
        if len(selected) >= max_neighbors:
            break
    return sorted(selected, key=lambda chunk: chunk.chunk_index)


class Status(str, Enum):
    SUPPORTED = "SUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    NOT_FOUND = "NOT_FOUND"


@dataclass(frozen=True)
class Thresholds:
    """Shared decision thresholds used by every verifier mode.

    Optional legacy CNN fields remain for compatibility with older callers.
    New runs use the same thresholds for all verifier components.
    """

    entail: float = 0.55
    contradict: float = 0.90
    entail_ceiling: float = 0.20
    cnn_entail: float | None = None
    cnn_contradict: float | None = None
    cnn_entail_ceiling: float | None = None


@dataclass(frozen=True)
class EvidenceScore:
    chunk: Chunk
    scores: NLIScores
    source: str  # "claim", "answer", or "lexical"
    context_chunks: list[Chunk] = field(default_factory=list)
    model_scores: dict[str, NLIScores] = field(default_factory=dict)
    retrieval_score: float | None = None
    lexical_score: float | None = None

    @property
    def premise(self) -> str:
        """NLI premise with nearby same-section context, primary chunk first."""
        chunks = [self.chunk, *self.context_chunks]
        return "\n\n".join(chunk.embed_text for chunk in chunks)


@dataclass(frozen=True)
class ClaimVerdict:
    claim: str
    status: Status
    best: EvidenceScore | None
    evidence: list[EvidenceScore] = field(default_factory=list)


def order_evidence_for_display(verdict: ClaimVerdict) -> list[EvidenceScore]:
    """Put the evidence that determined the verdict first in the UI.

    Retrieval rank and NLI decision strength are different rankings. Showing
    retrieval order first can make a SUPPORTED verdict look inconsistent when
    an early retrieved passage is neutral but a later passage entails the claim.
    """
    if not verdict.evidence:
        return []
    if verdict.status is Status.CONTRADICTED:
        score = lambda item: item.scores.contradiction
    else:
        # For SUPPORTED this is the strongest entailment; for NOT_FOUND it is
        # the best candidate, even though it did not reach the support threshold.
        score = lambda item: item.scores.entailment
    return sorted(
        verdict.evidence,
        key=lambda item: (item is verdict.best, score(item)),
        reverse=True,
    )


@dataclass(frozen=True)
class Verification:
    question: str
    answer: str
    verdicts: list[ClaimVerdict]
    faithfulness: float | None
    contradiction_rate: float | None
    coverage: float | None
    latency_s: float
    deberta_support_rate: float | None = None
    textcnn_support_rate: float | None = None
    ensemble_deberta_weight: float = 0.5
    ensemble_textcnn_weight: float = 0.5
    is_ensemble: bool = False


def decide(evidence: list[EvidenceScore], t: Thresholds) -> tuple[Status, EvidenceScore | None]:
    """Use the NLI scores and selected thresholds to label the claim.

    In the combined mode, the scores are the configured weighted average of
    DeBERTa and TextCNN. The separate model scores remain available for review.
    """
    if not evidence:
        return Status.NOT_FOUND, None

    best_entail = max(evidence, key=lambda e: e.scores.entailment)
    if best_entail.scores.entailment >= t.entail:
        return Status.SUPPORTED, best_entail

    best_contra = max(evidence, key=lambda e: e.scores.contradiction)
    if (
        best_contra.scores.contradiction >= t.contradict
        and best_entail.scores.entailment <= t.entail_ceiling
    ):
        return Status.CONTRADICTED, best_contra
    return Status.NOT_FOUND, best_entail


def summarize(verdicts: list[ClaimVerdict]) -> tuple[float | None, float | None, float | None]:
    total = len(verdicts)
    if total == 0:
        return None, None, None
    supported = sum(v.status is Status.SUPPORTED for v in verdicts)
    contradicted = sum(v.status is Status.CONTRADICTED for v in verdicts)
    return supported / total, contradicted / total, (supported + contradicted) / total


def _model_support_rate(
    verdicts: list[ClaimVerdict], model_name: str, thresholds: Thresholds
) -> float | None:
    model_verdicts = []
    for verdict in verdicts:
        model_evidence = [
            replace(item, scores=item.model_scores[model_name], model_scores={})
            for item in verdict.evidence
            if model_name in item.model_scores
        ]
        status, best = decide(model_evidence, thresholds)
        model_verdicts.append(ClaimVerdict(verdict.claim, status, best, model_evidence))
    return summarize(model_verdicts)[0]


def _combined_support_rates(
    verdicts: list[ClaimVerdict], thresholds: Thresholds
) -> tuple[float | None, float | None]:
    has_components = any(
        "DeBERTa" in item.model_scores and "TextCNN" in item.model_scores
        for verdict in verdicts for item in verdict.evidence
    )
    if not has_components:
        return None, None
    return (
        _model_support_rate(verdicts, "DeBERTa", thresholds),
        _model_support_rate(verdicts, "TextCNN", thresholds),
    )


def _weighted_component_support_rate(
    deberta_rate: float | None,
    textcnn_rate: float | None,
    deberta_weight: float,
    textcnn_weight: float,
) -> float | None:
    """Average the standalone model support rates using the configured weights."""
    if deberta_rate is None or textcnn_rate is None:
        return None
    weights = (float(deberta_weight), float(textcnn_weight))
    if any(not math.isfinite(weight) or weight < 0 for weight in weights):
        raise ValueError("Ensemble weights must be finite, non-negative numbers.")
    scale = max(weights)
    if scale <= 0:
        raise ValueError("At least one ensemble weight must be greater than zero.")
    scaled_deberta, scaled_textcnn = weights[0] / scale, weights[1] / scale
    total = scaled_deberta + scaled_textcnn
    return (deberta_rate * scaled_deberta + textcnn_rate * scaled_textcnn) / total



def rethreshold(result: Verification, thresholds: Thresholds) -> Verification:
    """Update the claim labels using the scores already saved in the result."""
    verdicts = []
    for verdict in result.verdicts:
        status, best = decide(verdict.evidence, thresholds)
        verdicts.append(ClaimVerdict(verdict.claim, status, best, verdict.evidence))

    # The combined headline score is the weighted average of the two standalone
    # support rates. Per-claim labels still come from the blended NLI probabilities.
    faithfulness, contradiction_rate, coverage = summarize(verdicts)
    deberta_rate, textcnn_rate = _combined_support_rates(verdicts, thresholds)
    if result.is_ensemble:
        if deberta_rate is not None and textcnn_rate is not None:
            faithfulness = _weighted_component_support_rate(
                deberta_rate, textcnn_rate,
                result.ensemble_deberta_weight, result.ensemble_textcnn_weight,
            )
        else:
            faithfulness = 0.0 if verdicts else None

    return replace(
        result,
        verdicts=verdicts,
        faithfulness=faithfulness,
        contradiction_rate=contradiction_rate,
        coverage=coverage,
        deberta_support_rate=deberta_rate,
        textcnn_support_rate=textcnn_rate,
    )


def verify_claim(
    claim: str,
    index,
    nli,
    thresholds: Thresholds = Thresholds(),
    answer_hits: list | None = None,
    claim_k: int = 3,
    max_evidence: int = 8,
) -> ClaimVerdict:
    """Verify one claim with hybrid retrieval and adjacent context windows.

    Semantic retrieval handles paraphrases; a corpus-wide lexical pass protects
    exact names, dates and numbers; nearby same-section chunks preserve context
    that was separated by chunking. NLI still makes the final status decision.
    """
    ranked = _candidate_pool(claim, index, answer_hits, claim_k)

    # Chunks up to two indexes apart are not necessarily overlapping: the
    # sentence-aware chunker can emit several distinct facts in that window.
    # Only suppress near-identical text; keep adjacent chunks as independent
    # NLI candidates so a precise fact cannot be hidden inside a long premise.
    selected = []
    lexical_index = _get_lexical_index(index)
    for combined_score, lexical_score, source, chunk in ranked:
        position = (
            lexical_index.position_by_id.get(chunk.chunk_id)
            if lexical_index is not None else None
        )
        tokens = (
            lexical_index.text_tokens[position]
            if position is not None else _tokens(chunk.text)
        )
        is_duplicate = False
        for prior_chunk, *_ in selected:
            if prior_chunk.doc_title != chunk.doc_title or prior_chunk.section != chunk.section:
                continue
            prior_position = (
                lexical_index.position_by_id.get(prior_chunk.chunk_id)
                if lexical_index is not None else None
            )
            prior_tokens = (
                lexical_index.text_tokens[prior_position]
                if prior_position is not None else _tokens(prior_chunk.text)
            )
            overlap = len(tokens & prior_tokens) / max(1, min(len(tokens), len(prior_tokens)))
            if overlap >= 0.82:
                is_duplicate = True
                break
        if is_duplicate:
            continue
        selected.append((chunk, source, combined_score, lexical_score))
        if len(selected) >= max_evidence:
            break

    evidence_inputs = []
    for chunk, source, combined_score, lexical_score in selected:
        # Score this chunk on its own plus one compact neighbouring context when
        # useful. Nearby chunks are also scored independently, so a precise fact
        # cannot disappear inside the combined context window.
        context_chunks = _adjacent_context(index, chunk, claim)
        evidence_inputs.append((chunk, context_chunks, source, combined_score, lexical_score))

    pairs = [
        ("\n\n".join(part.embed_text for part in [chunk, *context]), claim)
        for chunk, context, _source, _combined, _lexical in evidence_inputs
    ]
    if hasattr(nli, "predict_with_components"):
        scores, component_details = nli.predict_with_components(pairs)
    else:
        scores = nli.predict(pairs)
        component_details = [{} for _ in scores]
    evidence = [
        EvidenceScore(
            chunk=chunk, scores=score, source=source, context_chunks=context,
            model_scores=details, retrieval_score=combined_score, lexical_score=lexical_score,
        )
        for (chunk, context, source, combined_score, lexical_score), score, details
        in zip(evidence_inputs, scores, component_details)
    ]
    status, best = decide(evidence, thresholds)
    return ClaimVerdict(claim=claim, status=status, best=best, evidence=evidence)


def verify_answer(
    rag_answer,
    index,
    llm,
    nli,
    thresholds: Thresholds = Thresholds(),
    claim_k: int = 3,
    max_evidence: int = 8,
) -> Verification:
    start = time.perf_counter()
    claims = extract_claims(rag_answer.question, rag_answer.answer, llm)
    verdicts = [
        verify_claim(
            claim, index, nli, thresholds,
            answer_hits=rag_answer.hits, claim_k=claim_k, max_evidence=max_evidence,
        )
        for claim in claims
    ]
    faithfulness, contradiction_rate, coverage = summarize(verdicts)
    deberta_rate, textcnn_rate = _combined_support_rates(verdicts, thresholds)
    deberta_weight = float(getattr(nli, "deberta_weight", 0.5))
    textcnn_weight = float(getattr(nli, "textcnn_weight", 0.5))
    is_ensemble = hasattr(nli, "deberta_weight") and hasattr(nli, "textcnn_weight")
    if is_ensemble:
        if deberta_rate is not None and textcnn_rate is not None:
            faithfulness = _weighted_component_support_rate(
                deberta_rate, textcnn_rate, deberta_weight, textcnn_weight
            )
        else:
            faithfulness = 0.0 if verdicts else None
    return Verification(
        question=rag_answer.question,
        answer=rag_answer.answer,
        verdicts=verdicts,
        faithfulness=faithfulness,
        contradiction_rate=contradiction_rate,
        coverage=coverage,
        latency_s=time.perf_counter() - start,
        deberta_support_rate=deberta_rate,
        textcnn_support_rate=textcnn_rate,
        ensemble_deberta_weight=deberta_weight,
        ensemble_textcnn_weight=textcnn_weight,
        is_ensemble=is_ensemble,
    )
