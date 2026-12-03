"""Invoice Data Validation Agent.

Opens a validation run, checks completeness, data types, currency and the
invoice's own arithmetic against config/rules.yaml, and writes one
discrepancy row per problem. Maths is deterministic Decimal arithmetic.
"""
from __future__ import annotations

from typing import Any

from nodes.common import guarded
from database import audit_repo
from services.data_checks import run_data_checks
from config.rules import get_rules
from state import InvoiceState


@guarded("data_validation")
def data_validation_node(state: InvoiceState) -> dict[str, Any]:
    invoice_id = state["invoice_id"]
    run_id = audit_repo.start_run(invoice_id, state.get("trigger", "initial"), state.get("thread_id"))
    issues = run_data_checks(state.get("invoice", {}), state.get("line_items", []), state.get("extras", {}),
                             get_rules())
    audit_repo.save_discrepancies(invoice_id, run_id, issues)
    if state.get("trigger") != "revalidation":
        audit_repo.set_status(invoice_id, "validated")
    return {"run_id": run_id, "data_issues": issues}
