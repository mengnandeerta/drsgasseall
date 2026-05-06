from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from drygas.config import load_case
from drygas.coupling import solve_case
from drygas.plot import plot_sweep


GEOMETRY_PARAMS = {"h0", "hg", "spiral_angle_deg", "groove_width_ratio", "rg"}
OPERATING_PARAMS = {"p_in", "p_out", "T_in", "speed_rpm"}


def update_case(case, param: str, value: float):
    if param in GEOMETRY_PARAMS:
        return replace(case, geometry=replace(case.geometry, **{param: value}))
    if param in OPERATING_PARAMS:
        return replace(case, operating=replace(case.operating, **{param: value}))
    raise ValueError(f"Unsupported sweep parameter: {param}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "config" / "design_base.yaml"))
    parser.add_argument("--param", required=True)
    parser.add_argument("values", nargs="+", type=float)
    args = parser.parse_args()

    case = load_case(args.config)
    out = ROOT / "results" / f"sweep_{args.param}"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for value in args.values:
        run_case = update_case(case, args.param, value)
        result = solve_case(run_case)
        row = {args.param: value}
        row.update(result["performance"])
        rows.append(row)
        print(f"{args.param}={value}: leakage={row['leakage_rate_kg_s']}, force={row['opening_force_N']}")
    csv_path = out / "sweep_results.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    plot_sweep(csv_path, out, args.param)
    print(f"Sweep results: {csv_path}")


if __name__ == "__main__":
    main()

