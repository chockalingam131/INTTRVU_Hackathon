from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_all_outputs(output_dir: str | Path, bundle: Any, market_report: str, company_briefs: list[Any]) -> None:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    bundle_path = output_path / "report_bundle.json"
    bundle_path.write_text(json.dumps(bundle.__dict__, default=str), encoding="utf-8")

    report_path = output_path / "market_research_report.md"
    report_path.write_text(market_report, encoding="utf-8")

    briefs_path = output_path / "company_briefs.json"
    briefs_path.write_text(json.dumps([brief.__dict__ for brief in company_briefs], default=str), encoding="utf-8")

    readme = [
        "# Sales Intelligence Agent Output",
        "",
        "This directory contains generated artifacts from the local sales intelligence workflow.",
        "",
        f"- Report bundle: {bundle_path.name}",
        f"- Market research report: {report_path.name}",
        f"- Company briefs: {briefs_path.name}",
    ]
    (output_path / "README.md").write_text("\n".join(readme), encoding="utf-8")
