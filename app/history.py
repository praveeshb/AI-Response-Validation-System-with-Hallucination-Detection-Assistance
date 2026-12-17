import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


class EvaluationHistory:
    """Persist evaluation records in a SQLite database."""

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path or os.getenv(
            "EVALUATION_DB_PATH", "./data/evaluations.db"
        )
        parent = os.path.dirname(os.path.abspath(self.db_path))
        os.makedirs(parent, exist_ok=True)
        self._initialize_database()

    @contextmanager
    def _connect(self):
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize_database(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS evaluations (
                    evaluation_id TEXT PRIMARY KEY,
                    batch_id TEXT,
                    created_at TEXT NOT NULL,
                    question TEXT NOT NULL,
                    ai_response TEXT NOT NULL,
                    reference_answer TEXT,
                    source_document TEXT,
                    ai_system TEXT,
                    scores TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    average_score REAL NOT NULL,
                    weighted_score REAL NOT NULL,
                    weights TEXT NOT NULL,
                    reasoning_summary TEXT,
                    details TEXT NOT NULL,
                    agent_results TEXT NOT NULL,
                    retrieved_context TEXT
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_evaluations_batch "
                "ON evaluations(batch_id)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_evaluations_created "
                "ON evaluations(created_at)"
            )

    def save_evaluation(
        self,
        evaluation: Dict[str, Any],
        batch_id: Optional[str] = None,
        ai_system: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Store one formatted evaluation and return the stored record."""
        record = self._record_from_evaluation(evaluation, batch_id, ai_system)
        with self._connect() as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO evaluations (
                    evaluation_id, batch_id, created_at, question, ai_response,
                    reference_answer, source_document, ai_system, scores, verdict,
                    average_score, weighted_score, weights, reasoning_summary,
                    details, agent_results, retrieved_context
                ) VALUES (
                    :evaluation_id, :batch_id, :created_at, :question,
                    :ai_response, :reference_answer, :source_document, :ai_system,
                    :scores, :verdict, :average_score, :weighted_score, :weights,
                    :reasoning_summary, :details, :agent_results,
                    :retrieved_context
                )
                """,
                record,
            )
        return self._deserialize_record(record)

    def get_evaluations(self, batch_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return stored evaluations, optionally restricted to one batch."""
        query = "SELECT * FROM evaluations"
        parameters: List[Any] = []
        if batch_id:
            query += " WHERE batch_id = ?"
            parameters.append(batch_id)
        query += " ORDER BY created_at DESC, evaluation_id DESC"

        with self._connect() as connection:
            rows = connection.execute(query, parameters).fetchall()
        return [self._deserialize_record(dict(row)) for row in rows]

    def _record_from_evaluation(
        self,
        evaluation: Dict[str, Any],
        batch_id: Optional[str],
        ai_system: Optional[str],
    ) -> Dict[str, Any]:
        scores = evaluation.get("scores", {})
        return {
            "evaluation_id": evaluation["evaluation_id"],
            "batch_id": batch_id,
            "created_at": evaluation.get("created_at")
            or datetime.now(timezone.utc).isoformat(),
            "question": evaluation["question"],
            "ai_response": evaluation["ai_response"],
            "reference_answer": evaluation.get("reference_answer"),
            "source_document": evaluation.get("source_document"),
            "ai_system": ai_system or evaluation.get("ai_system"),
            "scores": json.dumps(scores),
            "verdict": evaluation.get("verdict", "Unknown"),
            "average_score": float(
                evaluation.get("average_score", evaluation.get("weighted_score", 0))
            ),
            "weighted_score": float(evaluation.get("weighted_score", 0)),
            "weights": json.dumps(evaluation.get("weights", {})),
            "reasoning_summary": evaluation.get("reasoning_summary", ""),
            "details": json.dumps(evaluation.get("details", {})),
            "agent_results": json.dumps(evaluation.get("agent_results", {})),
            "retrieved_context": evaluation.get("retrieved_context", ""),
        }

    @staticmethod
    def _deserialize_record(record: Dict[str, Any]) -> Dict[str, Any]:
        deserialized = dict(record)
        for field in ("scores", "weights", "details", "agent_results"):
            value = deserialized.get(field)
            if isinstance(value, str):
                deserialized[field] = json.loads(value)
        return deserialized
