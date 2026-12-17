# Milestone 4: History, Dashboard, and Reporting

## Deliverables

- SQLite evaluation history at `data/evaluations.db`
- Optional `EVALUATION_DB_PATH` override
- Persisted single and batch evaluations
- `GET /api/evaluation/history` with optional `batch_id`
- `GET /api/evaluation/report` PDF export with optional `batch_id`
- Streamlit dashboard filters and KPI metrics
- AI-system/model comparison on matching questions
- Offline validation for history, dashboard utilities, and PDF generation

## Data identity

Each submission can include `ai_system` (or CSV `model`) so records can be
filtered and compared. Batch requests can include `batch_id`; when omitted,
the API generates one and returns it in the batch response.

## Dashboard workflow

1. Run the FastAPI service.
2. Run the Streamlit UI.
3. Submit single or CSV batch evaluations.
4. Open the Evaluation dashboard tab.
5. Filter by batch, verdict, weighted-score range, AI system, or flagged claims.
6. Compare two identified systems on matching questions.
7. Download the generated PDF report for a batch.

## Validation

Run the offline Milestone 4 suite from the project root:

```bash
python -m unittest tests/test_milestone4.py
```

The suite uses a temporary SQLite database and does not require an LLM API key.

## End-to-end demonstration checklist

1. Start the API with `uvicorn app.main:app --reload`.
2. Start the UI with `streamlit run ui/streamlit_app.py`.
3. Upload a CSV containing `question`, `ai_response`, and `ai_system`.
4. Confirm the batch response includes a `batch_id`.
5. Confirm the dashboard displays the stored records and metrics.
6. Confirm filters reduce the displayed records.
7. Compare two AI systems on a shared question.
8. Download the PDF report and confirm it contains summary, comparison, and
   per-evaluation details.
