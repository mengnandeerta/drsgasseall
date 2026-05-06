from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from drygas.config import load_case
from drygas.coupling import solve_case
from drygas.validation import compare_scalar, save_validation_report


VALIDATIONS = {
    "yuan_2024": {
        "config": ROOT / "config" / "literature_yuan_2024.yaml",
        "output": ROOT / "results" / "validation_yuan_2024",
        "reference": {
            "opening_force_N": None,
            "leakage_rate_kg_s": None,
        },
    },
    "jiang_2023": {
        "config": ROOT / "config" / "literature_jiang_2023.yaml",
        "output": ROOT / "results" / "validation_jiang_2023",
        "reference": {
            "opening_force_N": 49.79e3,
            "leakage_rate_kg_s": 7.72e-3,
            "stiffness_N_m": 0.65e9,
            "T_out_K": 323.03,
        },
    },
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation", choices=VALIDATIONS.keys(), default="yuan_2024")
    args = parser.parse_args()

    item = VALIDATIONS[args.validation]
    case = load_case(item["config"])
    result = solve_case(case)
    rows = []
    for metric, ref in item["reference"].items():
        calc = result["performance"][metric]
        err, comment = compare_scalar(calc, ref)
        rows.append(
            {
                "case_id": case.case.name,
                "metric": metric,
                "calculated": calc,
                "reference": ref,
                "error_percent": err,
                "comment": comment,
            }
        )
    summary = pd.DataFrame(rows)
    report = save_validation_report(summary, item["output"])
    print(f"Validation finished: {args.validation}")
    print(f"Report: {report}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
