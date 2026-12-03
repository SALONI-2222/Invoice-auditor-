"""Writes the JSON (machines) and HTML (humans) report files.

Files are a convenience copy on the reports volume; PostgreSQL is the system of
record (validation_runs.report_json holds the same JSON).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape

from config.settings import get_settings

_env = Environment(
    loader=FileSystemLoader(Path(__file__).resolve().parent.parent / "templates"),
    autoescape=select_autoescape(["html", "j2"]),
)


def write_reports(report: dict[str, Any]) -> dict[str, str]:
    folder = Path(get_settings().reports_dir) / report["invoice_id"]
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"run-{report['run_id']}"
    json_path = folder / f"{stem}.json"
    html_path = folder / f"{stem}.html"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    html_path.write_text(_env.get_template("report.html.j2").render(r=report), encoding="utf-8")
    return {"json": str(json_path), "html": str(html_path)}
