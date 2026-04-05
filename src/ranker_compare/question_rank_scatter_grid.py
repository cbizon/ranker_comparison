from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.pyplot as plt

from ranker_compare.analysis import load_results
from ranker_compare.cli import detect_input_path


GRID_COLUMNS = 12
GRID_ROWS = 7
GRID_SIZE = GRID_COLUMNS * GRID_ROWS

COLOR_MAP = {
    "TopAnswer": "#2e8b57",
    "NeverShow": "#d73027",
    "other": "#2c7fb8",
}

POINT_SIZES = {
    "other": 6,
    "TopAnswer": 28,
    "NeverShow": 28,
}


def _qid_sort_key(value: str) -> tuple[int, int | str]:
    try:
        return (0, int(value))
    except ValueError:
        return (1, value)


def _slugify(value: str) -> str:
    return "".join(ch.lower() if ch.isalnum() else "_" for ch in value).strip("_")


def _plot_rank_points(ax: plt.Axes, plot_df) -> None:
    other_df = plot_df.loc[~plot_df["expected_output"].isin(["TopAnswer", "NeverShow"])]
    top_df = plot_df.loc[plot_df["expected_output"].eq("TopAnswer")]
    never_df = plot_df.loc[plot_df["expected_output"].eq("NeverShow")]

    if not other_df.empty:
        ax.scatter(
            other_df["aragorn_rank"],
            other_df["arax_rank"],
            c=COLOR_MAP["other"],
            s=POINT_SIZES["other"],
            alpha=0.5,
            linewidths=0,
            zorder=1,
        )

    if not top_df.empty:
        ax.scatter(
            top_df["aragorn_rank"],
            top_df["arax_rank"],
            c=COLOR_MAP["TopAnswer"],
            s=POINT_SIZES["TopAnswer"],
            alpha=0.95,
            linewidths=0.3,
            edgecolors="white",
            zorder=3,
        )

    if not never_df.empty:
        ax.scatter(
            never_df["aragorn_rank"],
            never_df["arax_rank"],
            c=COLOR_MAP["NeverShow"],
            s=POINT_SIZES["NeverShow"],
            alpha=0.95,
            linewidths=0.3,
            edgecolors="white",
            zorder=4,
        )


def render_question_rank_scatter_grid(input_path: Path, output_dir: Path) -> list[Path]:
    df = load_results(input_path)
    qids = sorted(df["qid"].dropna().unique(), key=_qid_sort_key)
    if len(qids) > GRID_SIZE:
        raise ValueError(f"Expected at most {GRID_SIZE} qids for a {GRID_COLUMNS}x{GRID_ROWS} grid, found {len(qids)}")

    output_dir.mkdir(parents=True, exist_ok=True)

    specs = [("total", None), *[(ara, ara) for ara in sorted(df["ara"].dropna().unique())]]
    output_paths: list[Path] = []

    legend_handles = [
        mlines.Line2D([], [], color=COLOR_MAP["TopAnswer"], marker="o", linestyle="", markersize=7, label="TopAnswer"),
        mlines.Line2D([], [], color=COLOR_MAP["NeverShow"], marker="o", linestyle="", markersize=7, label="NeverShow"),
        mlines.Line2D([], [], color=COLOR_MAP["other"], marker="o", linestyle="", markersize=4, label="Other"),
    ]

    for label, ara in specs:
        fig, axes = plt.subplots(GRID_ROWS, GRID_COLUMNS, figsize=(30, 18), constrained_layout=True)
        axes_flat = axes.flatten()

        for index, qid in enumerate(qids):
            ax = axes_flat[index]
            subset = df.loc[df["qid"].eq(qid)].copy()
            if ara is not None:
                subset = subset.loc[subset["ara"].eq(ara)].copy()

            top_count = int(subset["expected_output"].eq("TopAnswer").sum())
            never_count = int(subset["expected_output"].eq("NeverShow").sum())
            ax.set_title(f"Q{qid} ({top_count},{never_count})", fontsize=8)

            if subset.empty:
                ax.text(0.5, 0.5, "no data", ha="center", va="center", fontsize=7, color="#777777", transform=ax.transAxes)
                ax.set_xticks([])
                ax.set_yticks([])
                continue

            x = subset["aragorn_rank"]
            y = subset["arax_rank"]
            plot_df = subset.loc[x.notna() & y.notna()].copy()

            if plot_df.empty:
                ax.text(0.5, 0.5, "no ranks", ha="center", va="center", fontsize=7, color="#777777", transform=ax.transAxes)
                ax.set_xticks([])
                ax.set_yticks([])
                continue

            _plot_rank_points(ax, plot_df)
            limit = max(plot_df["aragorn_rank"].max(), plot_df["arax_rank"].max())
            ax.plot([1, limit], [1, limit], linestyle="--", linewidth=0.8, color="#666666", alpha=0.8)
            ax.set_xlim(0.5, limit + 0.5)
            ax.set_ylim(0.5, limit + 0.5)
            ax.tick_params(axis="both", labelsize=6, length=2)

        for ax in axes_flat[len(qids) :]:
            ax.axis("off")

        title = "All ARAs" if ara is None else ara
        fig.suptitle(f"Question Rank Scatter Grid: {title}", fontsize=18)
        fig.supxlabel("ARAGORN_RANKER rank", fontsize=12)
        fig.supylabel("ARAX_RANKER rank", fontsize=12)
        fig.legend(handles=legend_handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.98))

        filename = "question_rank_scatter_grid_total.png" if ara is None else f"question_rank_scatter_grid_{_slugify(ara)}.png"
        output_path = output_dir / filename
        fig.savefig(output_path, dpi=160)
        plt.close(fig)
        output_paths.append(output_path)

    return output_paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate 12x7 question rank scatter grids.")
    parser.add_argument("--input", type=Path, help="Path to the TSV results file.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for PNG outputs.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    input_path = args.input or detect_input_path()
    output_paths = render_question_rank_scatter_grid(input_path=input_path, output_dir=args.output_dir)
    print(f"Input: {input_path}")
    print(f"Outputs: {args.output_dir}")
    for path in output_paths:
        print(path.name)


if __name__ == "__main__":
    main()
