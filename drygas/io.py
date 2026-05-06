from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CaseConfig


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def resolve_output_dir(case: CaseConfig) -> Path:
    out = Path(case.output.dir)
    if not out.is_absolute():
        out = project_root() / out
    return out


def save_result(result: dict, case: CaseConfig) -> Path:
    out = resolve_output_dir(case)
    out.mkdir(parents=True, exist_ok=True)

    if case.source_path and case.source_path.exists():
        shutil.copy2(case.source_path, out / "input.yaml")
    (out / "performance.json").write_text(
        json.dumps(result["performance"], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    hist = result["history"].get("pressure", [])
    pd.DataFrame({"iter": range(1, len(hist) + 1), "pressure_residual": hist}).to_csv(
        out / "convergence.csv", index=False
    )
    mesh = result["mesh"]
    np.savez(
        out / "fields.npz",
        r=mesh.r,
        theta=mesh.theta,
        h=result["h"],
        p=result["p"],
        T=result["T"],
        ur=result["vel"]["ur"],
        ut=result["vel"]["ut"],
    )
    if case.output.save_fields:
        pd.DataFrame(result["p"], index=mesh.r, columns=mesh.theta).to_csv(out / "pressure.csv")
        pd.DataFrame(result["T"], index=mesh.r, columns=mesh.theta).to_csv(out / "temperature.csv")
        pd.DataFrame(result["h"], index=mesh.r, columns=mesh.theta).to_csv(out / "film_thickness.csv")
    return out

