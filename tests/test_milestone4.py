import asyncio
import os
import tempfile
import unittest

from app.api import evaluation as evaluation_api
from app.history import EvaluationHistory
from app.reporting import build_evaluation_pdf
from ui.dashboard_utils import (
    compare_ai_systems,
    dashboard_metrics,
    filter_evaluations,
)
from ui.batch_utils import parse_evaluation_csv


def evaluation_record(evaluation_id, system, score, verdict="Pass"):
    return {
        "evaluation_id": evaluation_id,
        "question": "What is the capital of France?",
        "ai_response": "Paris is the capital of France.",
        "ai_system": system,
        "batch_id": "batch-1",
        "scores": {
            "relevance": score,
            "accuracy": score,
            "hallucination": score,
            "completeness": score,
        },
        "verdict": verdict,
        "average_score": score,
        "weighted_score": score,
        "weights": {},
        "reasoning_summary": "The response is supported.",
        "details": {},
        "agent_results": {
            "hallucination": {
                "flagged_claims": [] if verdict == "Pass" else [{"claim": "Unsupported"}]
            }
        },
        "retrieved_context": "Paris is the capital of France.",
    }


class EvaluationHistoryTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.temp_dir.name, "history.db")
        self.history = EvaluationHistory(self.db_path)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_history_persists_and_filters_by_batch(self):
        record = evaluation_record("evaluation-1", "System A", 9)
        self.history.save_evaluation(record, batch_id="batch-1")
        self.history.save_evaluation(
            evaluation_record("evaluation-2", "System B", 7),
            batch_id="batch-2",
        )

        all_records = self.history.get_evaluations()
        batch_records = self.history.get_evaluations(batch_id="batch-1")

        self.assertEqual(len(all_records), 2)
        self.assertEqual(len(batch_records), 1)
        self.assertEqual(batch_records[0]["evaluation_id"], "evaluation-1")
        self.assertEqual(batch_records[0]["scores"]["relevance"], 9)


class DashboardUtilityTests(unittest.TestCase):
    def test_dashboard_metrics_and_filters(self):
        records = [
            evaluation_record("1", "System A", 9),
            evaluation_record("2", "System B", 6, verdict="Needs Improvement"),
        ]

        metrics = dashboard_metrics(records)
        filtered = filter_evaluations(
            records,
            verdict="Pass",
            ai_system="System A",
            min_score=8,
        )

        self.assertEqual(metrics["total"], 2)
        self.assertEqual(metrics["pass_count"], 1)
        self.assertEqual(metrics["average_score"], 7.5)
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0]["evaluation_id"], "1")

    def test_comparison_matches_questions_for_two_systems(self):
        records = [
            evaluation_record("1", "System A", 9),
            evaluation_record("2", "System B", 7),
        ]

        comparison = compare_ai_systems(records, "System A", "System B")

        self.assertEqual(len(comparison), 1)
        self.assertEqual(comparison[0]["difference"], 2)


class ReportTests(unittest.TestCase):
    def test_pdf_report_starts_with_pdf_header(self):
        pdf = build_evaluation_pdf([
            evaluation_record("1", "System A", 9),
            evaluation_record("2", "System B", 7),
        ])

        self.assertTrue(pdf.startswith(b"%PDF"))
        self.assertGreater(len(pdf), 1000)


class Milestone4ApiTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.history = EvaluationHistory(
            os.path.join(self.temp_dir.name, "api.db")
        )
        self.original_history_store = evaluation_api.history_store
        evaluation_api.history_store = self.history

    def tearDown(self):
        evaluation_api.history_store = self.original_history_store
        self.temp_dir.cleanup()

    def test_history_and_report_endpoints_use_stored_records(self):
        self.history.save_evaluation(
            evaluation_record("1", "System A", 9),
            batch_id="batch-1",
        )

        history_response = asyncio.run(
            evaluation_api.get_evaluation_history(batch_id="batch-1")
        )
        report_response = asyncio.run(
            evaluation_api.get_evaluation_report(batch_id="batch-1")
        )

        self.assertEqual(history_response["total"], 1)
        self.assertEqual(history_response["evaluations"][0]["batch_id"], "batch-1")
        self.assertTrue(report_response.body.startswith(b"%PDF"))


class CsvIdentityTests(unittest.TestCase):
    def test_model_alias_is_included_as_ai_system(self):
        rows = parse_evaluation_csv(
            b"question,answer,model\n"
            b'"What is 2 + 2?","4","Example model"\n'
        )

        self.assertEqual(rows[0]["ai_system"], "Example model")


if __name__ == "__main__":
    unittest.main()
