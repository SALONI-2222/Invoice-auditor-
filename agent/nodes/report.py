"""Reporting Agent (LLM_MODEL writes the human-readable summary).

The recommendation itself is rule-based (services/decision.py) so it is
explainable; the LLM only writes the summary paragraph. Writes the outcome to
PostgreSQL (system of record) and JSON + HTML report files to the reports volume.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any

from config.settings import get_settings
from nodes.common import guarded
from database import audit_repo
from services.decision import decide
from services.llm import LLMError, complete
from services.report_writer import write_reports
from config.rules import build_messages, get_rules
from state import InvoiceState

log = logging.getLogger(__name__)


def fallback_summary(recommendation: str, issues: list[dict]) -> str:
    if not issues:
        return f"No discrepancies were found. Recommendation: {recommendation}."
    top = "; ".join(i["message"] for i in issues[:3])
    return f"{len(issues)} discrepancy(ies) found. Recommendation: {recommendation}. Main issues: {top}."


@guarded("report")
def report_node(state: InvoiceState) -> dict[str, Any]:
    rules = get_rules()
    invoice_id, run_id = state["invoice_id"], state["run_id"]
    issues = list(state.get("data_issues", [])) + list(state.get("business_issues", []))
    confidence = state.get("translation_confidence")
    decision = decide(issues, confidence, rules)

    report: dict[str, Any] = {
        "invoice_id": invoice_id,
        "run_id": run_id,
        "trigger": state.get("trigger", "initial"),
        "file_name": state.get("file_name"),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "invoice": state.get("invoice", {}),
        "line_items": state.get("line_items", []),
        "source_language": state.get("source_language"),
        "translation_confidence": confidence if rules.get("reporting", {}).get(
            "include_translation_confidence", True) else None,
        "discrepancies": issues,
        "missing_fields": sorted({i["field_name"] for i in issues if i["code"] == "missing_field"}),
        "recommendation": decision["recommendation"],
        "validation_status": decision["validation_status"],
        "reasons": decision["reasons"],
        "warnings": state.get("warnings", []),
        "erp_snapshot": state.get("erp"),  # the exact ERP records this decision was based on
    }

    try:
        audit_json = json.dumps(
            {k: report[k] for k in ("invoice", "discrepancies", "recommendation", "reasons", "translation_confidence")},
            ensure_ascii=False,
        )
        summary = complete(get_settings().reasoning_model, build_messages("report_summary", audit_json=audit_json),
                           max_tokens=400)
    except LLMError as exc:
        log.warning("summary LLM failed, using template: %s", exc)
        summary = ""
    report["summary"] = summary or fallback_summary(decision["recommendation"], issues)

    paths = write_reports(report)
    audit_repo.complete_run(invoice_id, run_id, decision["validation_status"], decision["recommendation"],
                            report["summary"], report, paths["json"], paths["html"])
    if state.get("trigger") == "revalidation":
        audit_repo.mark_feedback_revalidated(invoice_id)
    return {
        "validation_status": decision["validation_status"],
        "recommendation": decision["recommendation"],
        "reasons": decision["reasons"],
        "summary": report["summary"],
        "report_paths": paths,
    }
