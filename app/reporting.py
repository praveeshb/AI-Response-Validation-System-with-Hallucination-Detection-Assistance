from datetime import datetime, timezone
from io import BytesIO
from typing import Any, Dict, Iterable, List
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def build_evaluation_pdf(evaluations: Iterable[Dict[str, Any]]) -> bytes:
    """Build a structured PDF report for stored evaluations."""
    records = list(evaluations)
    buffer = BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=0.55 * inch,
        leftMargin=0.55 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
        title="AI Response Validation Report",
    )
    styles = getSampleStyleSheet()
    story = [
        Paragraph("AI Response Validation Report", styles["Title"]),
        Paragraph(
            f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
            styles["Normal"],
        ),
        Spacer(1, 0.18 * inch),
    ]

    if not records:
        story.append(Paragraph("No evaluation records were found.", styles["Normal"]))
    else:
        story.extend(_summary_section(records, styles))
        story.extend(_comparison_section(records, styles))
        story.extend(_evaluation_section(records, styles))

    document.build(story)
    return buffer.getvalue()


def _summary_section(records: List[Dict[str, Any]], styles) -> List[Any]:
    pass_count = sum(record.get("verdict") == "Pass" for record in records)
    scores = [
        float(record.get("weighted_score", 0))
        for record in records
    ]
    average = sum(scores) / len(scores) if scores else 0.0
    flagged = sum(
        len(
            record.get("agent_results", {})
            .get("hallucination", {})
            .get("flagged_claims", [])
        )
        for record in records
    )
    table = Table([
        ["Evaluations", "Pass", "Pass rate", "Average score", "Flagged claims"],
        [
            str(len(records)),
            str(pass_count),
            f"{(pass_count / len(records)) * 100:.1f}%",
            f"{average:.2f} / 10",
            str(flagged),
        ],
    ], colWidths=[1.1 * inch] * 5)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dfe8f6")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    return [
        Paragraph("Summary", styles["Heading2"]),
        table,
        Spacer(1, 0.18 * inch),
    ]


def _comparison_section(records: List[Dict[str, Any]], styles) -> List[Any]:
    systems = sorted({
        record.get("ai_system") or "Not identified"
        for record in records
    })
    if len(systems) < 2:
        return []

    rows = [["AI system", "Evaluations", "Average score", "Pass rate"]]
    for system in systems:
        subset = [
            record for record in records
            if (record.get("ai_system") or "Not identified") == system
        ]
        scores = [float(record.get("weighted_score", 0)) for record in subset]
        pass_count = sum(record.get("verdict") == "Pass" for record in subset)
        rows.append([
            system,
            str(len(subset)),
            f"{(sum(scores) / len(scores)):.2f}",
            f"{(pass_count / len(subset)) * 100:.1f}%",
        ])
    table = Table(rows, colWidths=[2.4 * inch, 1.2 * inch, 1.2 * inch, 1.2 * inch])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dfe8f6")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    return [
        Paragraph("AI system comparison", styles["Heading2"]),
        table,
        Spacer(1, 0.18 * inch),
    ]


def _evaluation_section(records: List[Dict[str, Any]], styles) -> List[Any]:
    story = [Paragraph("Evaluation details", styles["Heading2"])]
    for index, record in enumerate(records, start=1):
        scores = record.get("scores", {})
        score_text = ", ".join(
            f"{dimension}: {float(score):.2f}"
            for dimension, score in scores.items()
        )
        flagged = (
            record.get("agent_results", {})
            .get("hallucination", {})
            .get("flagged_claims", [])
        )
        story.extend([
            Paragraph(
                f"{index}. {escape(str(record.get('question', '')))}",
                styles["Heading3"],
            ),
            Paragraph(
                "<b>AI system:</b> "
                f"{escape(str(record.get('ai_system') or 'Not identified'))}",
                styles["Normal"],
            ),
            Paragraph(
                f"<b>Verdict:</b> {record.get('verdict', 'Unknown')} | "
                f"<b>Weighted score:</b> "
                f"{float(record.get('weighted_score', 0)):.2f} / 10",
                styles["Normal"],
            ),
            Paragraph(
                f"<b>Scores:</b> {escape(score_text)}",
                styles["Normal"],
            ),
            Paragraph(
                "<b>AI response:</b> "
                f"{escape(str(record.get('ai_response', '')))}",
                styles["Normal"],
            ),
            Paragraph(
                "<b>Reasoning:</b> "
                f"{escape(str(record.get('reasoning_summary', '')))}",
                styles["Normal"],
            ),
            Paragraph(
                f"<b>Flagged claims:</b> "
                f"{len(flagged)}",
                styles["Normal"],
            ),
            Spacer(1, 0.12 * inch),
        ])
    return story
