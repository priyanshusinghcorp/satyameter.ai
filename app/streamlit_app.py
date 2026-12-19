"""Satyameter web dashboard. Run with: streamlit run app/streamlit_app.py"""

from __future__ import annotations

from dataclasses import replace
import html
import json
import logging
import os
import sys
import time
from pathlib import Path
from urllib.parse import quote, urlsplit, urlunsplit

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import streamlit as st

st.set_page_config(
    page_title="Satyameter · Evidence-First AI",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Forward Streamlit Cloud secrets into environment variables BEFORE loading settings.
_SECRET_KEYS = (
    "GROQ_API_KEY",
    "GROQ_MODEL",
    "GROQ_REASONING_EFFORT",
    "LLM_BACKEND",
    "EMBED_MODEL",
    "NLI_MODEL",
    "ENSEMBLE_DEBERTA_WEIGHT",
    "ENSEMBLE_TEXTCNN_WEIGHT",
    "RETRIEVAL_TOP_K",
    "CLAIM_TOP_K",
    "MAX_EVIDENCE",
    "NLI_MAX_LENGTH",
    "CPU_THREADS",
    "MAX_QUESTION_CHARS",
    "MAX_SESSION_RUNS_PER_HOUR",
    "OLLAMA_MODEL",
    "OLLAMA_BASE_URL",
)
try:
    for _key in _SECRET_KEYS:
        if _key in st.secrets and st.secrets[_key] is not None:
            os.environ.setdefault(_key, str(st.secrets[_key]))
except Exception:
    pass

from satyameter.config import get_settings
from satyameter.modes import MODE_CONFIGS, SHARED_THRESHOLDS, get_mode_config
from satyameter.storage import SQLiteStore, format_ist_timestamp
from satyameter.verification.textcnn import TextCNN
from satyameter.verification.verifier import (
    Status,
    Thresholds,
    is_negated,
    order_evidence_for_display,
    rethreshold,
)

settings = get_settings()
logger = logging.getLogger(__name__)
try:
    MAX_SESSION_RUNS_PER_HOUR = max(0, int(os.getenv("MAX_SESSION_RUNS_PER_HOUR", "60")))
except (TypeError, ValueError):
    MAX_SESSION_RUNS_PER_HOUR = 60
SESSION_WINDOW_SECONDS = 60 * 60

# Cohesive Midnight Indigo & Cool Slate palette — zero green, minimal colors.
ACCENT = "#3B52C4"          # Primary indigo
CONTRADICT_COLOR = "#8B3A3A" # Muted burgundy-slate (distinct, restrained)
NEUTRAL_COLOR = "#64748B"    # Cool slate

STATUS_META = {
    Status.SUPPORTED: {
        "label": "SUPPORTED",
        "color": ACCENT,
        "bg": "rgba(59, 82, 196, 0.13)",
        "border": "rgba(59, 82, 196, 0.38)",
        "icon": "●",
        "filter_key": "Supported",
    },
    Status.CONTRADICTED: {
        "label": "CONTRADICTED",
        "color": CONTRADICT_COLOR,
        "bg": "rgba(139, 58, 58, 0.12)",
        "border": "rgba(139, 58, 58, 0.36)",
        "icon": "×",
        "filter_key": "Contradicted",
    },
    Status.NOT_FOUND: {
        "label": "NOT FOUND",
        "color": NEUTRAL_COLOR,
        "bg": "rgba(100, 116, 139, 0.13)",
        "border": "rgba(100, 116, 139, 0.35)",
        "icon": "?",
        "filter_key": "Not Found",
    },
}

MODE_SUMMARIES = {
    "Guarded RAG": "Wikipedia-grounded answer checked with DeBERTa NLI.",
    "CNN Verification": "Direct answer checked with lightweight TextCNN.",
    "Unguarded baseline": "Direct LLM answer with no retrieval or checks.",
    "Guarded RAG + CNN": "Runs solo Guarded RAG + solo CNN Verification and averages their scores 50/50.",
}

MODE_PIPELINES = {
    "Unguarded baseline": [
        ("01", "Direct LLM answer", "No retrieval or verification"),
    ],
    "CNN Verification": [
        ("01", "Direct LLM answer", "Generated without RAG context"),
        ("02", "Claim extraction", "Splits reply into atomic facts"),
        ("03", "Hybrid retrieval", "Semantic + exact keyword lookup"),
        ("04", "TextCNN check", "Standalone CNN NLI verification"),
    ],
    "Guarded RAG + CNN": [
        ("01", "Solo Guarded RAG", "Wikipedia RAG + DeBERTa NLI score"),
        ("02", "Solo CNN Verification", "Direct LLM + TextCNN NLI score"),
        ("03", "50/50 weighted average", "Half of RAG score + half of CNN score"),
        ("04", "Live threshold tuning", "Re-scores both pipelines instantly"),
    ],
    "Guarded RAG": [
        ("01", "Query rewrite", "Sharpens retrieval query"),
        ("02", "Evidence retrieval", "Top-k Wikipedia passages"),
        ("03", "RAG generation", "Answer grounded in sources"),
        ("04", "Claim extraction", "Splits reply into atomic facts"),
        ("05", "Hybrid claim search", "Finds best passage per claim"),
        ("06", "DeBERTa NLI check", "Standalone transformer verdict"),
    ],
}

EXAMPLES = [
    "Who discovered penicillin and when?",
    "Who created the Python programming language?",
    "What did Marie Curie win Nobel Prizes for?",
    "What is the highest mountain on Earth and how tall is it?",
    "What was the Apollo 11 mission?",
    "When did Albert Einstein win the Nobel Prize in Chemistry?",
    "What is the capital of Atlantis?",
]

st.markdown(
    f"""
    <style>
    .block-container {{
        padding-top: 4rem;
        padding-bottom: 3rem;
        max-width: 1320px;
    }}
    [data-testid="stSidebar"] {{
        border-right: 1px solid rgba(100, 116, 139, 0.2);
    }}
    [data-testid="stMetric"] {{
        background: var(--secondary-background-color);
        border: 1px solid rgba(100, 116, 139, 0.2);
        border-radius: 14px;
        padding: 14px 16px;
        transition: border-color 0.2s ease, transform 0.2s ease;
    }}
    [data-testid="stMetric"]:hover {{
        border-color: rgba(59, 82, 196, 0.45);
        transform: translateY(-1px);
    }}
    [data-testid="stMetricLabel"] p {{
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        opacity: 0.72;
    }}
    [data-testid="stMetricValue"] {{
        font-size: 1.7rem;
        font-weight: 700;
    }}
    div.stButton > button[kind="primary"] {{
        border-radius: 10px;
        min-height: 2.85rem;
        font-weight: 600;
        letter-spacing: 0.01em;
    }}
    div.stButton > button {{
        border-radius: 9px;
        font-weight: 500;
        transition: all 0.15s ease;
    }}
    [data-testid="stExpander"] {{
        border-radius: 12px;
        border: 1px solid rgba(100, 116, 139, 0.2);
    }}
    .sm-hero {{
        padding: 6px 0 12px;
        border-bottom: 1px solid rgba(100, 116, 139, 0.2);
        margin-bottom: 1.25rem;
    }}
    .sm-eyebrow {{
        color: var(--primary-color, {ACCENT});
        font-size: 0.72rem;
        font-weight: 750;
        letter-spacing: 0.16em;
        text-transform: uppercase;
        margin-bottom: 0.3rem;
    }}
    .sm-title {{
        margin: 0;
        font-size: 2.35rem;
        font-weight: 800;
        letter-spacing: -0.035em;
        line-height: 1.1;
    }}
    .sm-subtitle {{
        color: var(--text-color);
        opacity: 0.72;
        font-size: 0.98rem;
        margin-top: 0.45rem;
    }}
    .sm-pill-row {{
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-top: 0.85rem;
    }}
    .sm-pill {{
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 10px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        background: var(--secondary-background-color);
        border: 1px solid rgba(100, 116, 139, 0.25);
        color: var(--text-color);
        opacity: 0.88;
    }}
    .sm-pill-accent {{
        border-color: rgba(129, 140, 248, 0.45);
        color: var(--primary-color, {ACCENT});
        background: rgba(99, 102, 241, 0.14);
    }}
    .sm-card {{
        background: var(--secondary-background-color);
        border: 1px solid rgba(100, 116, 139, 0.2);
        border-radius: 14px;
        padding: 16px 18px;
        margin-bottom: 12px;
    }}
    .sm-callout {{
        border-left: 3px solid {ACCENT};
        background: rgba(59, 82, 196, 0.07);
        border-radius: 0 10px 10px 0;
        padding: 10px 14px;
        margin: 8px 0 12px;
        font-size: 0.88rem;
        line-height: 1.5;
        color: var(--text-color);
    }}
    .sm-callout-warn {{
        border-left-color: {CONTRADICT_COLOR};
        background: rgba(139, 58, 58, 0.08);
    }}
    .sm-callout-neutral {{
        border-left-color: {NEUTRAL_COLOR};
        background: rgba(100, 116, 139, 0.08);
    }}
    .sm-badge {{
        display: inline-flex;
        align-items: center;
        gap: 5px;
        padding: 3px 9px;
        border-radius: 6px;
        font-size: 0.7rem;
        font-weight: 750;
        letter-spacing: 0.06em;
        white-space: nowrap;
        flex-shrink: 0;
    }}
    .sm-step {{
        display: flex;
        align-items: flex-start;
        gap: 10px;
        padding: 7px 0;
        border-bottom: 1px solid rgba(100, 116, 139, 0.14);
    }}
    .sm-step:last-child {{
        border-bottom: none;
    }}
    .sm-step-num {{
        font-size: 0.7rem;
        font-weight: 750;
        color: var(--primary-color, {ACCENT});
        background: rgba(59, 82, 196, 0.12);
        border: 1px solid rgba(59, 82, 196, 0.25);
        border-radius: 6px;
        padding: 2px 6px;
        flex-shrink: 0;
        margin-top: 2px;
    }}
    .sm-step-title {{
        font-size: 0.84rem;
        font-weight: 650;
        color: var(--text-color);
        line-height: 1.25;
    }}
    .sm-step-desc {{
        font-size: 0.74rem;
        color: var(--text-color);
        opacity: 0.65;
        line-height: 1.3;
    }}
    .sm-bar-track {{
        display: flex;
        height: 12px;
        width: 100%;
        border-radius: 999px;
        overflow: hidden;
        background: rgba(100, 116, 139, 0.15);
        margin: 8px 0 6px;
    }}
    .sm-bar-seg {{
        height: 100%;
        transition: width 0.25s ease;
    }}
    .sm-sim-track {{
        height: 6px;
        width: 120px;
        border-radius: 999px;
        overflow: hidden;
        background: rgba(100, 116, 139, 0.18);
        display: inline-block;
        vertical-align: middle;
        margin-left: 8px;
    }}
    .sm-sim-fill {{
        height: 100%;
        background: {ACCENT};
        border-radius: 999px;
    }}
    .sm-legend {{
        display: flex;
        flex-wrap: wrap;
        gap: 14px;
        font-size: 0.78rem;
        opacity: 0.82;
        margin-bottom: 12px;
    }}
    .sm-dot {{
        display: inline-block;
        width: 9px;
        height: 9px;
        border-radius: 50%;
        margin-right: 5px;
    }}
    .sm-sidebar-brand {{
        font-size: 1.15rem;
        font-weight: 800;
        letter-spacing: 0.08em;
        color: var(--text-color);
        margin-bottom: 2px;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


def callout(text: str, kind: str = "accent") -> None:
    css_class = {
        "warn": "sm-callout sm-callout-warn",
        "neutral": "sm-callout sm-callout-neutral",
    }.get(kind, "sm-callout")
    st.markdown(f"<div class='{css_class}'>{html.escape(text)}</div>", unsafe_allow_html=True)


def clear_verification_state() -> None:
    for key in (
        "answer",
        "verification",
        "mode",
        "total_elapsed",
        "run_id",
        "verifier_description",
        "verifier_key",
        "save_warning",
        "solo_cnn_answer",
        "solo_cnn_verification",
        "ensemble_weights",
    ):
        st.session_state.pop(key, None)


def apply_question(text: str) -> None:
    st.session_state["question_input"] = text
    clear_verification_state()


def reset_thresholds() -> None:
    st.session_state["shared_support_threshold"] = SHARED_THRESHOLDS["entail"]
    st.session_state["shared_contradiction_threshold"] = SHARED_THRESHOLDS["contradict"]
    st.session_state["shared_entailment_ceiling"] = SHARED_THRESHOLDS["entail_ceiling"]


def safe_source_url(value: str | None) -> str | None:
    """Only allow HTTPS Wikipedia links from the bundled corpus."""
    if not value:
        return None
    try:
        parsed = urlsplit(value)
        port = parsed.port
    except ValueError:
        return None
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or not (host == "wikipedia.org" or host.endswith(".wikipedia.org")):
        return None
    if parsed.username or parsed.password or port not in (None, 443):
        return None
    safe_path = quote(parsed.path, safe="/%:@-._~!$&'*+,;=%")
    return urlunsplit(("https", host, safe_path, "", ""))


def recent_session_requests() -> list[float]:
    now = time.time()
    history = st.session_state.get("request_history", [])
    history = [stamp for stamp in history if now - stamp < SESSION_WINDOW_SECONDS]
    st.session_state["request_history"] = history
    return history


def record_session_request() -> None:
    history = recent_session_requests()
    history.append(time.time())
    st.session_state["request_history"] = history


def percent(value: float | None) -> str:
    return "—" if value is None else f"{value:.1%}"


def clamp_unit(value: float | None) -> float:
    if value is None:
        return 0.0
    return max(0.0, min(1.0, float(value)))


def load_saved_nli_benchmark() -> dict:
    benchmark_path = settings.root / "models" / "nli_comparison.json"
    if not benchmark_path.is_file():
        return {}
    try:
        payload = json.loads(benchmark_path.read_text(encoding="utf-8"))
        metrics = payload.get("metrics", {})
        return metrics if isinstance(metrics, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


@st.cache_resource
def get_textcnn_probe() -> TextCNN:
    return TextCNN(settings.textcnn_checkpoint, settings.textcnn_vocab, cpu_threads=settings.cpu_threads)


@st.cache_resource(show_spinner="Loading retrieval, language, and verification models…")
def load_pipeline():
    from satyameter.pipeline import Satyameter

    return Satyameter(textcnn=get_textcnn_probe())


def render_badge(status: Status) -> str:
    meta = STATUS_META[status]
    return (
        f"<span class='sm-badge' style='background:{meta['bg']};color:{meta['color']};"
        f"border:1px solid {meta['border']}'>{meta['icon']} {meta['label']}</span>"
    )


def render_score_bar(entail_p: float, contra_p: float, neutral_p: float) -> str:
    total = max(entail_p + contra_p + neutral_p, 1e-9)
    e_pct = 100.0 * clamp_unit(entail_p / total)
    c_pct = 100.0 * clamp_unit(contra_p / total)
    n_pct = max(0.0, 100.0 - e_pct - c_pct)
    return (
        "<div class='sm-bar-track' title='Entailment / Contradiction / Neutral'>"
        f"<div class='sm-bar-seg' style='width:{e_pct:.1f}%;background:{ACCENT}'></div>"
        f"<div class='sm-bar-seg' style='width:{c_pct:.1f}%;background:{CONTRADICT_COLOR}'></div>"
        f"<div class='sm-bar-seg' style='width:{n_pct:.1f}%;background:{NEUTRAL_COLOR};opacity:0.55'></div>"
        "</div>"
    )


def render_verdict(verdict, verifier_label: str) -> None:
    st.markdown(
        f"<div style='display:flex;align-items:flex-start;gap:10px;margin:2px 0 6px'>"
        f"{render_badge(verdict.status)}"
        f"<span style='font-weight:600;font-size:0.96rem;line-height:1.45'>"
        f"{html.escape(verdict.claim)}</span></div>",
        unsafe_allow_html=True,
    )

    if verdict.best is not None:
        s = verdict.best.scores
        st.markdown(render_score_bar(s.entailment, s.contradiction, s.neutral), unsafe_allow_html=True)
        st.caption(
            f"Best score — Entailment {s.entailment:.3f} · "
            f"Contradiction {s.contradiction:.3f} · Neutral {s.neutral:.3f}"
        )

    if verdict.status is Status.CONTRADICTED and is_negated(verdict.claim):
        callout(
            "This claim uses negation. NLI models can occasionally misread negative wording — "
            "review the cited passage before treating it as false.",
            kind="warn",
        )

    if verdict.status is Status.NOT_FOUND:
        st.caption(
            "No passage in the bundled Wikipedia corpus gave enough evidence for this claim. "
            "Not Found does not mean the claim is false."
        )

    if verdict.evidence:
        with st.expander(f"Inspect {len(verdict.evidence)} evidence passage(s)"):
            for number, evidence in enumerate(order_evidence_for_display(verdict), start=1):
                chunk, scores = evidence.chunk, evidence.scores
                if evidence is verdict.best:
                    if verdict.status is Status.SUPPORTED:
                        callout("Decision evidence: produced the strongest entailment score.", kind="accent")
                    elif verdict.status is Status.CONTRADICTED:
                        callout("Decision evidence: produced the strongest contradiction score.", kind="warn")
                    else:
                        callout("Best available candidate: still below the support threshold.", kind="neutral")

                source_url = safe_source_url(chunk.url)
                heading = f"**Passage {number}: {html.escape(chunk.doc_title)} — {html.escape(chunk.section)}**"
                st.markdown(heading + (f" · [Wikipedia ↗]({source_url})" if source_url else ""))

                retrieval_label = {
                    "claim": "Claim-level semantic retrieval (hybrid reranking)",
                    "answer": "Question-level retrieved passage",
                    "lexical": "Exact keyword / date retrieval",
                }.get(evidence.source, "Hybrid evidence retrieval")
                st.caption(retrieval_label)
                st.markdown(render_score_bar(scores.entailment, scores.contradiction, scores.neutral), unsafe_allow_html=True)
                st.caption(
                    f"{html.escape(verifier_label)} — E {scores.entailment:.3f} · "
                    f"C {scores.contradiction:.3f} · N {scores.neutral:.3f}"
                )
                if evidence.model_scores:
                    parts = [
                        f"{name}: E {ms.entailment:.3f} / C {ms.contradiction:.3f} / N {ms.neutral:.3f}"
                        for name, ms in evidence.model_scores.items()
                    ]
                    st.caption("Model breakdown — " + " · ".join(parts))
                if evidence.retrieval_score is not None:
                    ret_text = f"Retrieval {evidence.retrieval_score:.3f}"
                    if evidence.lexical_score is not None:
                        ret_text += f" · Lexical {evidence.lexical_score:.3f}"
                    st.caption(ret_text)
                st.write(chunk.text)
                if evidence.context_chunks:
                    st.caption("Adjacent same-section context:")
                    for ctx in evidence.context_chunks:
                        st.markdown(f"**{html.escape(ctx.doc_title)} — {html.escape(ctx.section)}**")
                        st.write(ctx.text)
                if number != len(verdict.evidence):
                    st.divider()
    elif verdict.best is None:
        st.caption("No evidence passage was retrieved for this claim.")


# ---------------------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("<div class='sm-sidebar-brand'>SATYAMETER</div>", unsafe_allow_html=True)
    st.caption("Evidence-first fact verification")
    st.divider()

    answer_mode = st.radio(
        "Verification mode",
        list(MODE_CONFIGS),
        on_change=clear_verification_state,
    )
    mode_config = get_mode_config(answer_mode)
    rag_generation_mode = mode_config.guarded_generation
    run_verification = mode_config.verify_claims
    verifier_key = mode_config.verifier_model
    st.caption(MODE_SUMMARIES[answer_mode])

    rewrite_enabled = st.toggle(
        "Prompt rewriting",
        value=True,
        disabled=not rag_generation_mode,
        help="Rewrites the retrieval query while preserving names, dates, and constraints.",
        on_change=clear_verification_state,
    )

    st.divider()
    st.markdown("**Live decision thresholds**")
    entail = st.slider(
        "Support threshold",
        0.30,
        0.99,
        SHARED_THRESHOLDS["entail"],
        0.01,
        disabled=not run_verification,
        key="shared_support_threshold",
    )
    contradict = st.slider(
        "Contradiction threshold",
        0.30,
        0.999,
        SHARED_THRESHOLDS["contradict"],
        0.01,
        format="%.3f",
        disabled=not run_verification,
        key="shared_contradiction_threshold",
    )
    ceiling = st.slider(
        "Max entailment for contradiction",
        0.05,
        0.50,
        SHARED_THRESHOLDS["entail_ceiling"],
        0.05,
        disabled=not run_verification,
        key="shared_entailment_ceiling",
    )
    thresholds = Thresholds(entail=entail, contradict=contradict, entail_ceiling=ceiling)

    if run_verification:
        st.button("Reset defaults", on_click=reset_thresholds, use_container_width=True)
        st.caption("Moving sliders re-scores current claims instantly without another model call.")
    else:
        st.caption("Inactive in the unguarded baseline.")

    cnn_probe = get_textcnn_probe()
    cnn_ready = cnn_probe.available
    ensemble_weights_valid = True
    verifier_status_text = ""
    if verifier_key in {"textcnn", "ensemble"}:
        if cnn_ready and verifier_key == "textcnn":
            verifier_status_text = "TextCNN standalone ready"
        elif cnn_ready and verifier_key == "ensemble":
            try:
                d_w, c_w = settings.normalized_ensemble_weights
                verifier_status_text = f"Ensemble ready ({d_w:.0%} DeBERTa + {c_w:.0%} TextCNN)"
            except ValueError:
                ensemble_weights_valid = False
                verifier_status_text = "Invalid ensemble weights — check .env or Secrets"
        else:
            verifier_status_text = "TextCNN checkpoint unavailable"
    elif verifier_key == "deberta":
        verifier_status_text = "DeBERTa NLI standalone ready"
    else:
        verifier_status_text = "Verification disabled (baseline)"

    st.divider()
    used_requests = len(recent_session_requests())
    if MAX_SESSION_RUNS_PER_HOUR > 0:
        st.caption(f"Session quota: {used_requests} / {MAX_SESSION_RUNS_PER_HOUR} runs this hour")
        st.progress(clamp_unit(used_requests / MAX_SESSION_RUNS_PER_HOUR))
    else:
        st.caption(f"Runs this session: {used_requests} (no hourly limit)")

    with st.expander("Runtime details"):
        st.caption(f"Status: {verifier_status_text}")
        st.caption(f"LLM backend: `{settings.llm_backend}`")
        st.caption(f"LLM model: `{settings.groq_model if settings.llm_backend == 'groq' else settings.ollama_model}`")
        st.caption(f"Embeddings: `{settings.embed_model}`")
        st.caption(f"DeBERTa NLI: `{settings.nli_model}`")
        if not cnn_ready:
            st.caption(f"TextCNN issue: {cnn_probe.compatibility_message}")
        saved_metrics = load_saved_nli_benchmark()
        cnn_metric = saved_metrics.get("TextCNN (standalone)", {})
        if cnn_metric.get("accuracy") is not None:
            st.caption(
                f"TextCNN MNLI ref: {cnn_metric['accuracy']:.1%} acc / "
                f"{cnn_metric.get('macro_f1', 0.0):.1%} F1 (not domain accuracy)"
            )
        st.caption("Designed for CPU inference · 59 curated Wikipedia articles")

# ---------------------------------------------------------------------------
# Hero header
# ---------------------------------------------------------------------------
if "question_input" not in st.session_state:
    st.session_state["question_input"] = ""

st.markdown(
    f"""
    <div class='sm-hero'>
        <div class='sm-eyebrow'>Trust &amp; Verification Layer</div>
        <h1 class='sm-title'>Satyameter</h1>
        <div class='sm-subtitle'>Inspect every factual claim an AI makes, trace it back to retrieved Wikipedia evidence, and tune thresholds live.</div>
        <div class='sm-pill-row'>
            <span class='sm-pill sm-pill-accent'>Mode: {html.escape(answer_mode)}</span>
            <span class='sm-pill'>{html.escape(verifier_status_text)}</span>
            <span class='sm-pill'>59 Wikipedia articles indexed</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Question composer + Pipeline visualizer
# ---------------------------------------------------------------------------
left, right = st.columns([2.25, 1], gap="large")

with left:
    st.markdown("#### Ask a factual question")
    chosen = st.selectbox(
        "Try a sample question",
        ["Choose an example…"] + EXAMPLES,
        label_visibility="collapsed",
        key="example_choice",
    )
    if chosen != "Choose an example…" and chosen != st.session_state.get("_last_pill"):
        st.session_state["_last_pill"] = chosen
        apply_question(chosen)
        st.rerun()
    elif chosen == "Choose an example…":
        st.session_state.pop("_last_pill", None)

    question = st.text_area(
        "Your question",
        key="question_input",
        placeholder="Ask something verifiable — e.g. Who discovered penicillin and when?",
        height=104,
        max_chars=settings.max_question_chars,
        label_visibility="collapsed",
        on_change=clear_verification_state,
    )

    btn_col, clear_col, count_col = st.columns([2.4, 0.9, 1.2], vertical_alignment="center")
    session_requests = recent_session_requests()
    limit_reached = MAX_SESSION_RUNS_PER_HOUR > 0 and len(session_requests) >= MAX_SESSION_RUNS_PER_HOUR
    question_too_long = len(question.strip()) > settings.max_question_chars
    run_disabled = (
        not question.strip()
        or question_too_long
        or limit_reached
        or (verifier_key in {"textcnn", "ensemble"} and not cnn_ready)
        or (verifier_key == "ensemble" and not ensemble_weights_valid)
    )
    with btn_col:
        run_clicked = st.button("Run verification", type="primary", disabled=run_disabled, use_container_width=True)
    with clear_col:
        if st.button("Clear", use_container_width=True, disabled=not question and "answer" not in st.session_state):
            apply_question("")
            st.session_state.pop("_last_pill", None)
            st.rerun()
    with count_col:
        st.caption(f"{len(question)} / {settings.max_question_chars} chars")

    if limit_reached:
        callout("This session has reached its hourly limit. Please try again shortly.", kind="warn")
    if verifier_key in {"textcnn", "ensemble"} and not cnn_ready:
        callout("CNN modes require a compatible TextCNN checkpoint in models/.", kind="warn")
    if verifier_key == "ensemble" and not ensemble_weights_valid:
        callout("At least one ensemble weight must be greater than zero.", kind="warn")

with right:
    st.markdown("#### Active pipeline")
    steps_html = "".join(
        f"<div class='sm-step'>"
        f"<span class='sm-step-num'>{num}</span>"
        f"<div><div class='sm-step-title'>{html.escape(title)}</div>"
        f"<div class='sm-step-desc'>{html.escape(desc)}</div></div></div>"
        for num, title, desc in MODE_PIPELINES[answer_mode]
    )
    st.markdown(f"<div class='sm-card'>{steps_html}</div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Run execution
# ---------------------------------------------------------------------------
if run_clicked:
    record_session_request()
    try:
        with st.spinner(f"Running {answer_mode}…"):
            started = time.perf_counter()
            pipe = load_pipeline()
            solo_cnn_answer = None
            solo_cnn_verification = None
            ensemble_weights = None
            if answer_mode == "Guarded RAG + CNN":
                d_w, c_w = settings.normalized_ensemble_weights
                ensemble_weights = (d_w, c_w)
                answer, rag_verification = pipe.ask(
                    question.strip(),
                    guarded=True,
                    rewrite=rewrite_enabled,
                    verifier_model="deberta",
                    run_verification=True,
                    thresholds=thresholds,
                )
                solo_cnn_answer, solo_cnn_verification = pipe.ask(
                    question.strip(),
                    guarded=False,
                    rewrite=False,
                    verifier_model="textcnn",
                    run_verification=True,
                    thresholds=thresholds,
                )
                rag_rate = rag_verification.faithfulness
                cnn_rate = solo_cnn_verification.faithfulness
                if rag_rate is not None and cnn_rate is not None:
                    combined_score = rag_rate * d_w + cnn_rate * c_w
                elif rag_rate is not None:
                    combined_score = rag_rate
                else:
                    combined_score = cnn_rate
                verification = replace(
                    rag_verification,
                    faithfulness=combined_score,
                    latency_s=rag_verification.latency_s + solo_cnn_verification.latency_s,
                    is_ensemble=True,
                    ensemble_deberta_weight=d_w,
                    ensemble_textcnn_weight=c_w,
                    deberta_support_rate=rag_rate,
                    textcnn_support_rate=cnn_rate,
                )
                verifier_label = (
                    f"Solo Guarded RAG ({d_w:.0%}) + Solo CNN Verification ({c_w:.0%})"
                )
            else:
                answer, verification = pipe.ask(
                    question.strip(),
                    guarded=rag_generation_mode,
                    rewrite=rewrite_enabled,
                    verifier_model=verifier_key or "deberta",
                    run_verification=run_verification,
                    thresholds=thresholds,
                )
                verifier_label = pipe.get_verifier_description(verifier_key) if verifier_key is not None else None
            total_elapsed = time.perf_counter() - started

            run_id = None
            save_warning = None
            try:
                run_id = SQLiteStore(settings.history_path).save_run(
                    answer,
                    verification,
                    answer_mode,
                    verifier_model=verifier_label,
                    thresholds=thresholds if run_verification else None,
                    total_elapsed_s=total_elapsed,
                )
            except Exception as db_exc:
                logger.warning("Could not persist run to SQLite: %s", db_exc)
                save_warning = "Verification completed, but local history could not be saved in this environment."

        st.session_state["answer"] = answer
        st.session_state["verification"] = verification
        st.session_state["mode"] = answer_mode
        st.session_state["total_elapsed"] = total_elapsed
        st.session_state["run_id"] = run_id
        st.session_state["verifier_description"] = verifier_label
        st.session_state["verifier_key"] = verifier_key
        st.session_state["save_warning"] = save_warning
        st.session_state["solo_cnn_answer"] = solo_cnn_answer
        st.session_state["solo_cnn_verification"] = solo_cnn_verification
        st.session_state["ensemble_weights"] = ensemble_weights
    except FileNotFoundError as exc:
        logger.exception("Required Satyameter file is missing.")
        callout("A required file is missing. Verify that data/index/ and models/ are included in the repository.", kind="warn")
        with st.expander("Technical details"):
            st.code(str(exc))
    except Exception as exc:
        logger.exception("Satyameter could not complete the request.")
        message = str(exc).lower()
        if "rate limit" in message or "ratelimit" in message:
            callout("The LLM service hit its rate limit. Wait briefly and try again.", kind="warn")
        elif "groq" in message and ("api key" in message or "authentication" in message or "not set" in message):
            callout("Missing or invalid GROQ_API_KEY. Add it to Streamlit Secrets or your local .env file.", kind="warn")
        else:
            callout("Could not complete this request. Check the configuration and try again.", kind="warn")
        with st.expander("Technical details"):
            st.code(str(exc)[:1200])

# ---------------------------------------------------------------------------
# Tabbed workspace: Assessment | Score Breakdown | Sources | Run History
# ---------------------------------------------------------------------------
st.divider()
tab_assess, tab_chart, tab_sources, tab_history = st.tabs(
    ["Assessment", "Score Breakdown", "Sources", "Run History"]
)

has_result = "answer" in st.session_state
if has_result:
    answer = st.session_state["answer"]
    original = st.session_state.get("verification")
    active_verifier_key = st.session_state.get("verifier_key", verifier_key)
    active_verifier_label = st.session_state.get("verifier_description") or "Not run"
    active_mode = st.session_state.get("mode", answer_mode)
    solo_cnn_original = st.session_state.get("solo_cnn_verification")
    solo_cnn_answer = st.session_state.get("solo_cnn_answer")
    if original is not None:
        result = rethreshold(replace(original, is_ensemble=False), thresholds)
        if active_verifier_key == "ensemble" and solo_cnn_original is not None:
            solo_cnn_result = rethreshold(solo_cnn_original, thresholds)
            d_w, c_w = st.session_state.get("ensemble_weights") or (
                result.ensemble_deberta_weight,
                result.ensemble_textcnn_weight,
            )
            rag_rate = result.faithfulness
            cnn_rate = solo_cnn_result.faithfulness
            if rag_rate is not None and cnn_rate is not None:
                combined_score = rag_rate * d_w + cnn_rate * c_w
            elif rag_rate is not None:
                combined_score = rag_rate
            else:
                combined_score = cnn_rate
            result = replace(
                result,
                faithfulness=combined_score,
                is_ensemble=True,
                ensemble_deberta_weight=d_w,
                ensemble_textcnn_weight=c_w,
                deberta_support_rate=rag_rate,
                textcnn_support_rate=cnn_rate,
            )
        else:
            solo_cnn_result = None
    else:
        result = None
        solo_cnn_result = None
else:
    answer = original = result = None
    active_verifier_key = verifier_key
    active_verifier_label = "Not run"
    active_mode = answer_mode

with tab_assess:
    if not has_result:
        callout(
            "Ask a question above or click a quick example to see the generated answer, "
            "claim-by-claim verdicts, and supporting Wikipedia passages.",
            kind="neutral",
        )
    else:
        if st.session_state.get("save_warning"):
            callout(st.session_state["save_warning"], kind="neutral")

        st.markdown("#### Generated answer")
        with st.container(border=True):
            st.markdown(answer.answer or "(The language model returned an empty answer.)")
        if answer.rewritten_query:
            with st.expander("Inspect rewritten retrieval query"):
                st.caption("Original")
                st.write(answer.question)
                st.caption("Rewritten")
                callout(answer.rewritten_query, kind="accent")

        if result is None:
            callout(
                "Unguarded baseline: no claim extraction, retrieval, or NLI verification was run.",
                kind="neutral",
            )
        else:
            st.markdown("#### Verification summary")
            m1, m2, m3, m4 = st.columns(4)
            score_label = (
                f"{result.ensemble_deberta_weight:.0%}/{result.ensemble_textcnn_weight:.0%} score"
                if active_verifier_key == "ensemble"
                else "Grounded score"
            )
            m1.metric(score_label, percent(result.faithfulness))
            m2.metric("Contradicted", percent(result.contradiction_rate))
            m3.metric("Decidable", percent(result.coverage))
            m4.metric("Claims", len(result.verdicts))

            if result.faithfulness is not None:
                score_text = (
                    f"{result.ensemble_deberta_weight:.0%} DeBERTa + "
                    f"{result.ensemble_textcnn_weight:.0%} TextCNN support rate"
                    if active_verifier_key == "ensemble"
                    else "Share of claims supported by retrieved evidence"
                )
                st.progress(clamp_unit(result.faithfulness), text=score_text)
                if (
                    active_verifier_key == "ensemble"
                    and result.deberta_support_rate is not None
                    and result.textcnn_support_rate is not None
                ):
                    d_part = result.deberta_support_rate * result.ensemble_deberta_weight
                    c_part = result.textcnn_support_rate * result.ensemble_textcnn_weight
                    st.caption(
                        f"Solo Guarded RAG ({result.deberta_support_rate:.1%} × {result.ensemble_deberta_weight:.0%} = {d_part:.1%}) "
                        f"+ Solo CNN ({result.textcnn_support_rate:.1%} × {result.ensemble_textcnn_weight:.0%} = {c_part:.1%}) "
                        f"= {result.faithfulness:.1%}"
                    )
                    if solo_cnn_answer is not None and solo_cnn_result is not None:
                        with st.expander(f"Inspect Solo CNN Verification ({len(solo_cnn_result.verdicts)} claim(s))"):
                            st.markdown(solo_cnn_answer.answer or "(Empty answer)")
                            for cv in solo_cnn_result.verdicts:
                                render_verdict(cv, "TextCNN NLI (standalone)")

            st.markdown("#### Claim-level verdicts")
            if not result.verdicts:
                callout("No assessable factual claims were extracted from this answer.", kind="neutral")
            else:
                counts = {
                    "Supported": sum(1 for v in result.verdicts if v.status is Status.SUPPORTED),
                    "Contradicted": sum(1 for v in result.verdicts if v.status is Status.CONTRADICTED),
                    "Not Found": sum(1 for v in result.verdicts if v.status is Status.NOT_FOUND),
                }
                filter_options = [
                    f"All ({len(result.verdicts)})",
                    f"Supported ({counts['Supported']})",
                    f"Contradicted ({counts['Contradicted']})",
                    f"Not Found ({counts['Not Found']})",
                ]
                selected_filter = (
                    st.pills(
                        "Filter claims",
                        filter_options,
                        default=filter_options[0],
                        selection_mode="single",
                        label_visibility="collapsed",
                        key="claim_status_filter",
                    )
                    if hasattr(st, "pills")
                    else st.radio(
                        "Filter claims",
                        filter_options,
                        horizontal=True,
                        label_visibility="collapsed",
                    )
                )
                selected_filter = selected_filter or filter_options[0]

                filtered = []
                for v in result.verdicts:
                    if selected_filter.startswith("All"):
                        filtered.append(v)
                    elif selected_filter.startswith("Supported") and v.status is Status.SUPPORTED:
                        filtered.append(v)
                    elif selected_filter.startswith("Contradicted") and v.status is Status.CONTRADICTED:
                        filtered.append(v)
                    elif selected_filter.startswith("Not Found") and v.status is Status.NOT_FOUND:
                        filtered.append(v)

                if not filtered:
                    callout("No claims match this filter.", kind="neutral")
                else:
                    for verdict in filtered:
                        with st.container(border=True):
                            render_verdict(verdict, active_verifier_label)

            callout(
                "Interpretation: Supported means a retrieved passage entails the claim. "
                "Contradicted means conflicting evidence was detected. Not Found means adequate "
                "support was absent in the 59-article corpus — not proof that a claim is false.",
                kind="neutral",
            )

        run_id_label = st.session_state.get("run_id")
        st.caption(
            f"Mode: {active_mode} · Model: {answer.model} · Verifier: {active_verifier_label} · "
            f"Runtime: {st.session_state.get('total_elapsed', 0):.1f}s · "
            f"Run ID: {run_id_label if run_id_label is not None else 'unsaved'}"
        )

with tab_chart:
    if not has_result or result is None or not result.verdicts:
        callout("Run a verification mode to inspect claim-level probability bars here.", kind="neutral")
    else:
        st.markdown("#### Claim probability distribution")
        st.markdown(
            f"<div class='sm-legend'>"
            f"<span><span class='sm-dot' style='background:{ACCENT}'></span>Entailment (Support)</span>"
            f"<span><span class='sm-dot' style='background:{CONTRADICT_COLOR}'></span>Contradiction</span>"
            f"<span><span class='sm-dot' style='background:{NEUTRAL_COLOR};opacity:0.65'></span>Neutral</span>"
            f"</div>",
            unsafe_allow_html=True,
        )
        for idx, verdict in enumerate(result.verdicts, start=1):
            with st.container(border=True):
                c_left, c_right = st.columns([3.5, 1], vertical_alignment="center")
                with c_left:
                    st.markdown(f"**{idx}.** {html.escape(verdict.claim)}")
                with c_right:
                    st.markdown(render_badge(verdict.status), unsafe_allow_html=True)
                if verdict.best is not None:
                    s = verdict.best.scores
                    st.markdown(render_score_bar(s.entailment, s.contradiction, s.neutral), unsafe_allow_html=True)
                    st.caption(
                        f"Entailment {s.entailment:.1%} · Contradiction {s.contradiction:.1%} · Neutral {s.neutral:.1%}"
                    )
                else:
                    st.caption("No evidence scored.")

with tab_sources:
    if not has_result:
        callout("Retrieved Wikipedia passages will appear here after you run a query.", kind="neutral")
    elif answer.hits:
        st.markdown(f"#### Question-level retrieved sources ({len(answer.hits)})")
        for i, hit in enumerate(answer.hits, start=1):
            chunk = hit.chunk
            sim_pct = int(round(clamp_unit(hit.score) * 100))
            with st.expander(f"[{i}] {chunk.doc_title} — {chunk.section} · similarity {hit.score:.3f}"):
                st.markdown(
                    f"<div style='font-size:0.8rem;opacity:0.8;margin-bottom:8px'>"
                    f"Semantic match: <strong>{hit.score:.3f}</strong>"
                    f"<span class='sm-sim-track'><span class='sm-sim-fill' style='width:{sim_pct}%'></span></span>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                st.write(chunk.text)
                source_url = safe_source_url(chunk.url)
                if source_url:
                    st.markdown(f"[Open Wikipedia article ↗]({source_url})")
    elif original is not None and active_mode == "CNN Verification":
        callout(
            "CNN Verification answers without question-level RAG context. "
            "Evidence retrieved per claim is shown inside the Assessment tab.",
            kind="neutral",
        )
    else:
        callout("No question-level retrieval was performed in this mode.", kind="neutral")

with tab_history:
    st.markdown("#### Recent local run history")
    try:
        store = SQLiteStore(settings.history_path)
        history = store.recent_runs(25)
        if not history:
            callout(
                "Completed runs appear here. On Streamlit Community Cloud, local SQLite history "
                "may reset when the container restarts or redeploys.",
                kind="neutral",
            )
        else:
            search_q = st.text_input(
                "Search history",
                placeholder="Filter by question or mode…",
                label_visibility="collapsed",
            ).strip().lower()
            shown = [
                row
                for row in history
                if not search_q
                or search_q in (row.get("question") or "").lower()
                or search_q in (row.get("mode") or "").lower()
            ]
            if not shown:
                callout("No saved runs match your search.", kind="neutral")
            for row in shown:
                with st.container(border=True):
                    r_left, r_mid, r_right = st.columns([1.1, 3.4, 1.3], vertical_alignment="center")
                    with r_left:
                        st.markdown(f"**Run #{row['run_id']}**")
                        st.caption(format_ist_timestamp(row["created_at"]))
                    with r_mid:
                        st.markdown(f"**{html.escape(row['question'])}**")
                        verifier = row.get("verifier_model") or (
                            "No verification (baseline)"
                            if row.get("mode") == "Unguarded baseline"
                            else "Not recorded"
                        )
                        elapsed = row.get("total_elapsed_s")
                        elapsed_txt = f" · {elapsed:.1f}s" if elapsed is not None else ""
                        st.caption(f"{row['mode']} · {verifier}{elapsed_txt}")
                        if (
                            row.get("mode") == "Guarded RAG + CNN"
                            and row.get("deberta_support_rate") is not None
                            and row.get("textcnn_support_rate") is not None
                        ):
                            d_w = row.get("ensemble_deberta_weight")
                            c_w = row.get("ensemble_textcnn_weight")
                            w_d = f"{d_w:.0%}" if d_w is not None else "50%"
                            w_c = f"{c_w:.0%}" if c_w is not None else "50%"
                            st.caption(
                                f"DeBERTa {percent(row['deberta_support_rate'])} × {w_d} + "
                                f"TextCNN {percent(row['textcnn_support_rate'])} × {w_c} = "
                                f"{percent(row.get('faithfulness'))}"
                            )
                    with r_right:
                        score_title = (
                            "Weighted score"
                            if row.get("mode") == "Guarded RAG + CNN"
                            and row.get("support_score_method") == "weighted_component_support_rate"
                            else "Evidence score"
                        )
                        st.metric(score_title, percent(row.get("faithfulness")))
                        if st.button("Load question", key=f"reload_{row['run_id']}", use_container_width=True):
                            apply_question(row["question"])
                            st.rerun()

                    if row.get("claim_count", 0):
                        with st.expander(f"View {row['claim_count']} saved claim(s)"):
                            for c in store.claims_for_run(row["run_id"]):
                                score_parts = []
                                if c.get("entailment") is not None and c.get("contradiction") is not None:
                                    score_parts.append(f"E {c['entailment']:.2f} / C {c['contradiction']:.2f}")
                                if c.get("deberta_entailment") is not None and c.get("textcnn_entailment") is not None:
                                    score_parts.append(
                                        f"DeBERTa E {c['deberta_entailment']:.2f} · "
                                        f"TextCNN E {c['textcnn_entailment']:.2f}"
                                    )
                                suffix = f" _({' | '.join(score_parts)})_" if score_parts else ""
                                st.markdown(f"- **{c['status']}** — {html.escape(c['claim'])}{suffix}")
    except Exception as exc:
        logger.exception("Could not read local run history.")
        callout("Recent run history could not be loaded. Saved SQLite data was not removed.", kind="warn")
        with st.expander("History error details"):
            st.code(str(exc)[:800])

st.divider()
st.caption(
    "Satyameter is an academic project over 59 English Wikipedia articles. "
    "Always inspect cited passages before relying on an important claim. "
    "Local SQLite history may reset on Streamlit Cloud restarts."
)
