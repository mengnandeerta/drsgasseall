from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from drygas.plot import plot_annulus_from_npz


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot existing dry gas seal fields as physical annulus contours."
    )
    parser.add_argument(
        "result_dir",
        help="Result directory containing fields.npz, or a direct path to fields.npz.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for annulus PNG files. Defaults to the result directory.",
    )
    args = parser.parse_args()

    path = Path(args.result_dir)
    fields_path = path if path.name == "fields.npz" else path / "fields.npz"
    if not fields_path.exists():
        raise FileNotFoundError(f"Cannot find fields file: {fields_path}")
    plot_annulus_from_npz(fields_path, args.output_dir)
    print(f"Annulus plots written to: {Path(args.output_dir) if args.output_dir else fields_path.parent}")


if __name__ == "__main__":
    main()

