from __future__ import annotations

from pathlib import Path

import pandas as pd


def compare_scalar(calculated: float, reference: float | None) -> tuple[float | None, str]:
    if reference is None or pd.isna(reference) or reference == 0:
        return None, "reference missing"
    err = (calculated - reference) / reference * 100.0
    return float(err), "ok" if abs(err) <= 30.0 else "trend check required"


def save_validation_report(summary: pd.DataFrame, output_dir: str | Path) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "validation_summary.csv"
    summary.to_csv(csv_path, index=False)
    lines = ["# Validation Report", ""]
    lines.append(summary.to_markdown(index=False))
    report = out / "validation_report.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    return report

