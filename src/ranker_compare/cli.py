from __future__ import annotations

import argparse
from pathlib import Path

from ranker_compare.analysis import DEFAULT_KS, run_analysis


def parse_ks(raw: str) -> list[int]:
    values = [int(value.strip()) for value in raw.split(",") if value.strip()]
    if not values:
        raise argparse.ArgumentTypeError("Expected at least one integer for --ks")
    if any(value <= 0 for value in values):
        raise argparse.ArgumentTypeError("All k values must be positive integers")
    return values


def detect_input_path() -> Path:
    tsv_files = sorted(Path.cwd().glob("*.tsv"))
    if len(tsv_files) == 1:
        return tsv_files[0]
    if not tsv_files:
        raise SystemExit("No TSV file found in the current directory. Use --input to specify one.")
    raise SystemExit("Multiple TSV files found in the current directory. Use --input to specify one.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare ARAGORN_RANKER and ARAX_RANKER.")
    parser.add_argument("--input", type=Path, help="Path to the TSV results file.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for CSV tables and PNG plots.",
    )
    parser.add_argument(
        "--ks",
        default=",".join(str(value) for value in DEFAULT_KS),
        help="Comma-separated list of k cutoffs for hits@k and related metrics.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    input_path = args.input or detect_input_path()
    ks = parse_ks(args.ks)

    tables = run_analysis(input_path=input_path, output_dir=args.output_dir, ks=ks)

    print(f"Input: {input_path}")
    print(f"Outputs: {args.output_dir}")
    print()
    print("Dataset summary")
    print(tables["dataset_summary"].to_string(index=False))
    print()
    print("Dataset label counts")
    print(tables["dataset_label_counts"].to_string(index=False))
    print()
    print("Global correlation")
    print(tables["correlation_global"].to_string(index=False))
    print()
    print("Correlation by ARA")
    print(tables["correlation_by_ara"].to_string(index=False))
    print()
    print("Overall ranking metrics")
    print(tables["ranking_metrics_overall"].to_string(index=False))
    print()
    print("Overall head-to-head label comparison")
    print(tables["head_to_head_overall"].to_string(index=False))


if __name__ == "__main__":
    main()
