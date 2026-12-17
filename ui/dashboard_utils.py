from typing import Any, Dict, Iterable, List, Optional


def dashboard_metrics(records: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Calculate dashboard KPIs from stored evaluation records."""
    items = list(records)
    total = len(items)
    pass_count = sum(record.get("verdict") == "Pass" for record in items)
    weighted_scores = [
        float(record.get("weighted_score", 0)) for record in items
    ]
    flagged_claims = sum(
        len(
            record.get("agent_results", {})
            .get("hallucination", {})
            .get("flagged_claims", [])
        )
        for record in items
    )
    dimensions = ("relevance", "accuracy", "hallucination", "completeness")
    average_dimensions = {}
    for dimension in dimensions:
        values = [
            float(record.get("scores", {}).get(dimension))
            for record in items
            if record.get("scores", {}).get(dimension) is not None
        ]
        average_dimensions[dimension] = (
            sum(values) / len(values) if values else 0.0
        )
    return {
        "total": total,
        "pass_count": pass_count,
        "pass_rate": (pass_count / total * 100) if total else 0.0,
        "average_score": (
            sum(weighted_scores) / len(weighted_scores) if weighted_scores else 0.0
        ),
        "flagged_claims": flagged_claims,
        "average_dimensions": average_dimensions,
    }


def filter_evaluations(
    records: Iterable[Dict[str, Any]],
    *,
    batch_id: Optional[str] = None,
    verdict: Optional[str] = None,
    min_score: Optional[float] = None,
    max_score: Optional[float] = None,
    ai_system: Optional[str] = None,
    flagged_only: bool = False,
) -> List[Dict[str, Any]]:
    """Apply dashboard filters to evaluation records."""
    filtered = []
    for record in records:
        if batch_id and record.get("batch_id") != batch_id:
            continue
        if verdict and verdict != "All" and record.get("verdict") != verdict:
            continue
        score = float(record.get("weighted_score", 0))
        if min_score is not None and score < min_score:
            continue
        if max_score is not None and score > max_score:
            continue
        if ai_system and ai_system != "All" and record.get("ai_system") != ai_system:
            continue
        if flagged_only:
            flagged = (
                record.get("agent_results", {})
                .get("hallucination", {})
                .get("flagged_claims", [])
            )
            if not flagged:
                continue
        filtered.append(record)
    return filtered


def compare_ai_systems(
    records: Iterable[Dict[str, Any]],
    system_a: str,
    system_b: str,
) -> List[Dict[str, Any]]:
    """Compare responses for questions evaluated by two identified systems."""
    grouped = {}
    for record in records:
        system = record.get("ai_system")
        if system not in (system_a, system_b):
            continue
        grouped.setdefault(record.get("question"), {})[system] = record

    comparison = []
    for question, responses in grouped.items():
        if system_a not in responses or system_b not in responses:
            continue
        a_score = float(responses[system_a].get("weighted_score", 0))
        b_score = float(responses[system_b].get("weighted_score", 0))
        comparison.append({
            "question": question,
            system_a: a_score,
            system_b: b_score,
            "difference": a_score - b_score,
            f"{system_a}_response": responses[system_a].get("ai_response", ""),
            f"{system_b}_response": responses[system_b].get("ai_response", ""),
        })
    return comparison
