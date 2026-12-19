"""Small SQLite history store for completed Satyameter runs."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from pathlib import Path


IST = ZoneInfo("Asia/Kolkata")


def format_ist_timestamp(value: str | None) -> str:
    """Format a stored UTC ISO timestamp for display in India Standard Time.

    Naive legacy timestamps are interpreted as UTC, matching the historical
    storage convention. The original database value is never modified.
    """
    if not value:
        return "—"
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(IST).strftime("%d-%b-%Y %I:%M:%S %p IST")


class SQLiteStore:
    """Persist run summaries and claim-level evidence locally."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(str(self.path), timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        return db

    def _initialize(self) -> None:
        with self._connect() as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    question TEXT NOT NULL,
                    rewritten_query TEXT,
                    mode TEXT NOT NULL,
                    model TEXT NOT NULL,
                    verifier_model TEXT,
                    answer TEXT NOT NULL,
                    faithfulness REAL,
                    contradiction_rate REAL,
                    coverage REAL,
                    support_threshold REAL,
                    contradiction_threshold REAL,
                    entail_ceiling REAL,
                    cnn_support_threshold REAL,
                    cnn_contradiction_threshold REAL,
                    cnn_entail_ceiling REAL,
                    latency_s REAL NOT NULL,
                    total_elapsed_s REAL,
                    ensemble_deberta_weight REAL,
                    ensemble_textcnn_weight REAL,
                    deberta_support_rate REAL,
                    textcnn_support_rate REAL,
                    support_score_method TEXT
                );
                CREATE TABLE IF NOT EXISTS claims (
                    claim_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id INTEGER NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                    claim TEXT NOT NULL,
                    status TEXT NOT NULL,
                    entailment REAL,
                    contradiction REAL,
                    neutral REAL,
                    evidence_title TEXT,
                    evidence_url TEXT,
                    evidence_text TEXT,
                    deberta_entailment REAL,
                    deberta_contradiction REAL,
                    deberta_neutral REAL,
                    textcnn_entailment REAL,
                    textcnn_contradiction REAL,
                    textcnn_neutral REAL
                );
                CREATE INDEX IF NOT EXISTS idx_runs_created_at ON runs(created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_claims_run_id ON claims(run_id);
                """
            )
            # Migrate databases created before separate verifier tracking was added.
            columns = {row[1] for row in db.execute("PRAGMA table_info(runs)").fetchall()}
            claim_columns = {row[1] for row in db.execute("PRAGMA table_info(claims)").fetchall()}
            claim_migrations = {
                "deberta_entailment": "REAL",
                "deberta_contradiction": "REAL",
                "deberta_neutral": "REAL",
                "textcnn_entailment": "REAL",
                "textcnn_contradiction": "REAL",
                "textcnn_neutral": "REAL",
            }
            for name, sql_type in claim_migrations.items():
                if name not in claim_columns:
                    db.execute(f"ALTER TABLE claims ADD COLUMN {name} {sql_type}")

            migrations = {
                "verifier_model": "TEXT",
                "support_threshold": "REAL",
                "contradiction_threshold": "REAL",
                "entail_ceiling": "REAL",
                "cnn_support_threshold": "REAL",
                "cnn_contradiction_threshold": "REAL",
                "cnn_entail_ceiling": "REAL",
                "total_elapsed_s": "REAL",
                "ensemble_deberta_weight": "REAL",
                "ensemble_textcnn_weight": "REAL",
                "deberta_support_rate": "REAL",
                "textcnn_support_rate": "REAL",
                "support_score_method": "TEXT",
            }
            for name, sql_type in migrations.items():
                if name not in columns:
                    db.execute(f"ALTER TABLE runs ADD COLUMN {name} {sql_type}")

    def save_run(
        self, answer, verification, mode: str, verifier_model: str | None = None,
        thresholds=None, total_elapsed_s: float | None = None,
    ) -> int:
        """Save a completed run and return its generated run ID."""
        created_at = datetime.now(timezone.utc).isoformat()
        has_ensemble = bool(
            verification is not None
            and (
                getattr(verification, "is_ensemble", False)
                or "ensemble" in (verifier_model or "").lower()
                or any(
                    "DeBERTa" in getattr(item, "model_scores", {})
                    and "TextCNN" in getattr(item, "model_scores", {})
                    for verdict in verification.verdicts for item in verdict.evidence
                )
            )
        )
        with self._connect() as db:
            cursor = db.execute(
                """INSERT INTO runs (
                    created_at, question, rewritten_query, mode, model, verifier_model, answer,
                    faithfulness, contradiction_rate, coverage, support_threshold,
                    contradiction_threshold, entail_ceiling, cnn_support_threshold,
                    cnn_contradiction_threshold, cnn_entail_ceiling, latency_s, total_elapsed_s,
                    ensemble_deberta_weight, ensemble_textcnn_weight,
                    deberta_support_rate, textcnn_support_rate, support_score_method
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    created_at,
                    answer.question,
                    getattr(answer, "rewritten_query", None),
                    mode,
                    answer.model,
                    verifier_model,
                    answer.answer,
                    verification.faithfulness if verification is not None else None,
                    verification.contradiction_rate if verification is not None else None,
                    verification.coverage if verification is not None else None,
                    getattr(thresholds, "entail", None) if verification is not None else None,
                    getattr(thresholds, "contradict", None) if verification is not None else None,
                    getattr(thresholds, "entail_ceiling", None) if verification is not None else None,
                    getattr(thresholds, "cnn_entail", None) if verification is not None else None,
                    getattr(thresholds, "cnn_contradict", None) if verification is not None else None,
                    getattr(thresholds, "cnn_entail_ceiling", None) if verification is not None else None,
                    verification.latency_s if verification is not None else 0.0,
                    total_elapsed_s,
                    getattr(verification, "ensemble_deberta_weight", None) if has_ensemble else None,
                    getattr(verification, "ensemble_textcnn_weight", None) if has_ensemble else None,
                    getattr(verification, "deberta_support_rate", None) if has_ensemble else None,
                    getattr(verification, "textcnn_support_rate", None) if has_ensemble else None,
                    (
                        "weighted_component_support_rate" if has_ensemble
                        else "single_model_support_rate" if verification is not None
                        else "not_run"
                    ),
                ),
            )
            run_id = int(cursor.lastrowid)
            for verdict in (verification.verdicts if verification is not None else []):
                best = verdict.best
                scores = best.scores if best else None
                chunk = best.chunk if best else None
                db.execute(
                    """INSERT INTO claims (
                        run_id, claim, status, entailment, contradiction, neutral,
                        evidence_title, evidence_url, evidence_text,
                        deberta_entailment, deberta_contradiction, deberta_neutral,
                        textcnn_entailment, textcnn_contradiction, textcnn_neutral
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        run_id,
                        verdict.claim,
                        verdict.status.value,
                        scores.entailment if scores else None,
                        scores.contradiction if scores else None,
                        scores.neutral if scores else None,
                        f"{chunk.doc_title} — {chunk.section}" if chunk else None,
                        chunk.url if chunk else None,
                        ("\n\n".join([chunk.text, *[c.text for c in getattr(best, "context_chunks", [])]]) if chunk else None),
                        getattr(getattr(best, "model_scores", {}).get("DeBERTa"), "entailment", None) if best else None,
                        getattr(getattr(best, "model_scores", {}).get("DeBERTa"), "contradiction", None) if best else None,
                        getattr(getattr(best, "model_scores", {}).get("DeBERTa"), "neutral", None) if best else None,
                        getattr(getattr(best, "model_scores", {}).get("TextCNN"), "entailment", None) if best else None,
                        getattr(getattr(best, "model_scores", {}).get("TextCNN"), "contradiction", None) if best else None,
                        getattr(getattr(best, "model_scores", {}).get("TextCNN"), "neutral", None) if best else None,
                    ),
                )
        return run_id

    def recent_runs(self, limit: int = 10) -> list[dict]:
        limit = max(1, min(int(limit), 100))
        with self._connect() as db:
            rows = db.execute(
                """SELECT runs.*,
                          (SELECT COUNT(*) FROM claims WHERE claims.run_id = runs.run_id) AS claim_count
                   FROM runs
                   ORDER BY run_id DESC
                   LIMIT ?""",
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def claims_for_run(self, run_id: int) -> list[dict]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT * FROM claims WHERE run_id = ? ORDER BY claim_id", (int(run_id),)
            ).fetchall()
        return [dict(row) for row in rows]
