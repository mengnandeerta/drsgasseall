from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from drygas.config import load_case
from drygas.coupling import solve_case
from drygas.io import resolve_output_dir, save_result
from drygas.plot import plot_all


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "config" / "literature_yuan_2024.yaml"))
    args = parser.parse_args()

    case = load_case(args.config)
    result = solve_case(case)
    out = save_result(result, case)
    if case.output.save_plots:
        plot_all(result, out)

    print(f"Case finished: {case.case.name}")
    print(f"Output: {resolve_output_dir(case)}")
    for key, value in result["performance"].items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()

