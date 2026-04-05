from __future__ import annotations

import math
import warnings
from pathlib import Path
from typing import Iterable

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


RANKER_COLUMNS = {
    "ARAGORN_RANKER": {"score": "aragorn_score", "rank": "aragorn_rank"},
    "ARAX_RANKER": {"score": "arax_score", "rank": "arax_rank"},
}

EXPECTED_LABELS = ("TopAnswer", "NeverShow")
DEFAULT_KS = (1, 3, 5, 10, 25, 50, 100)

COLUMN_RENAMES = {
    "ARA": "ara",
    "rank diff (aragorn-arax)": "rank_diff_aragorn_minus_arax",
}

REQUIRED_COLUMNS = {
    "qid",
    "ara",
    "expected_output",
    "aragorn_score",
    "arax_score",
    "aragorn_rank",
    "arax_rank",
}


def load_results(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", keep_default_na=False)
    df = df.rename(columns=COLUMN_RENAMES)

    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        missing_text = ", ".join(sorted(missing))
        raise ValueError(f"Missing required columns: {missing_text}")

    df["qid"] = df["qid"].astype(str).str.strip()
    df["ara"] = df["ara"].astype(str).str.strip()
    df["expected_output"] = df["expected_output"].astype(str).str.strip()

    for column in (
        "aragorn_score",
        "arax_score",
        "aragorn_rank",
        "arax_rank",
        "rank_diff_aragorn_minus_arax",
    ):
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    return df


def summarize_dataset(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "rows": len(df),
                "questions": df["qid"].nunique(),
                "aras": df["ara"].nunique(),
                "qid_ara_groups": df[["qid", "ara"]].drop_duplicates().shape[0],
                "labeled_rows": int(df["expected_output"].ne("").sum()),
            }
        ]
    )


def label_counts_table(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.assign(expected_output=df["expected_output"].replace("", "<blank>"))
        .groupby("expected_output", dropna=False)
        .size()
        .rename("count")
        .reset_index()
        .sort_values(["count", "expected_output"], ascending=[False, True])
        .reset_index(drop=True)
    )


def correlation_metrics(df: pd.DataFrame, x_col: str, y_col: str) -> dict[str, float]:
    pair = df[[x_col, y_col]].dropna()
    n_rows = len(pair)
    values = {
        "n_rows": n_rows,
        "pearson": math.nan,
        "spearman": math.nan,
        "kendall": math.nan,
        "mean_abs_diff": math.nan,
        "median_abs_diff": math.nan,
    }
    if n_rows < 2:
        return values

    x = pair[x_col]
    y = pair[y_col]
    if x.nunique(dropna=True) < 2 or y.nunique(dropna=True) < 2:
        diff = (x - y).abs()
        values["mean_abs_diff"] = diff.mean()
        values["median_abs_diff"] = diff.median()
        return values

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        values["pearson"] = x.corr(y, method="pearson")
        values["spearman"] = x.corr(y, method="spearman")
        values["kendall"] = x.corr(y, method="kendall")
    diff = (x - y).abs()
    values["mean_abs_diff"] = diff.mean()
    values["median_abs_diff"] = diff.median()
    return values


def correlation_table(
    df: pd.DataFrame,
    group_cols: list[str] | None = None,
) -> pd.DataFrame:
    group_cols = group_cols or []
    rows: list[dict[str, object]] = []

    grouped: Iterable[tuple[object, pd.DataFrame]]
    if group_cols:
        grouped = df.groupby(group_cols, dropna=False, sort=True)
    else:
        grouped = [((), df)]

    for key, group in grouped:
        key_tuple = key if isinstance(key, tuple) else (key,)
        base = {column: value for column, value in zip(group_cols, key_tuple)}
        for measure, x_col, y_col in (
            ("score", "aragorn_score", "arax_score"),
            ("rank", "aragorn_rank", "arax_rank"),
        ):
            rows.append(
                {
                    **base,
                    "measure": measure,
                    **correlation_metrics(group, x_col, y_col),
                }
            )

    sort_cols = [*group_cols, "measure"] if group_cols else ["measure"]
    return pd.DataFrame(rows).sort_values(sort_cols).reset_index(drop=True)


def ranker_long_frame(df: pd.DataFrame) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    base_columns = [column for column in df.columns if column not in {"aragorn_score", "arax_score", "aragorn_rank", "arax_rank"}]
    for ranker_name, columns in RANKER_COLUMNS.items():
        frame = df[base_columns].copy()
        frame["ranker"] = ranker_name
        frame["score"] = df[columns["score"]]
        frame["rank"] = df[columns["rank"]]
        frames.append(frame)

    long_df = pd.concat(frames, ignore_index=True)
    long_df["is_top_answer"] = long_df["expected_output"].eq("TopAnswer")
    long_df["is_never_show"] = long_df["expected_output"].eq("NeverShow")
    return long_df


def _label_rank_summary(group: pd.DataFrame) -> dict[str, float]:
    summary: dict[str, float] = {}
    for label, mask_name in (("TopAnswer", "is_top_answer"), ("NeverShow", "is_never_show")):
        mask = group[mask_name]
        label_key = label.lower()
        summary[f"{label_key}_total"] = int(mask.sum())
        summary[f"{label_key}_mean_rank"] = group.loc[mask, "rank"].mean() if mask.any() else math.nan
        summary[f"{label_key}_median_rank"] = group.loc[mask, "rank"].median() if mask.any() else math.nan
    return summary


def _topk_metrics(group: pd.DataFrame, k: int) -> dict[str, float]:
    in_top_k = group["rank"].le(k)
    positives = group["is_top_answer"]
    negatives = group["is_never_show"]

    tp = int((positives & in_top_k).sum())
    fn = int((positives & ~in_top_k).sum())
    fp = int((negatives & in_top_k).sum())
    tn = int((negatives & ~in_top_k).sum())

    positive_total = tp + fn
    negative_total = fp + tn

    return {
        "k": k,
        "hits_at_k": tp,
        "nevershow_at_k": fp,
        "sensitivity_at_k": tp / positive_total if positive_total else math.nan,
        "specificity_at_k": tn / negative_total if negative_total else math.nan,
        "false_positive_rate_at_k": fp / negative_total if negative_total else math.nan,
    }


def ranking_metrics_table(
    long_df: pd.DataFrame,
    ks: Iterable[int],
    group_cols: list[str] | None = None,
) -> pd.DataFrame:
    group_cols = group_cols or []
    rows: list[dict[str, object]] = []
    grouped = long_df.groupby([*group_cols, "ranker"], dropna=False, sort=True)

    for key, group in grouped:
        key_tuple = key if isinstance(key, tuple) else (key,)
        base = {column: value for column, value in zip([*group_cols, "ranker"], key_tuple)}
        label_summary = _label_rank_summary(group)
        for k in ks:
            rows.append(
                {
                    **base,
                    "rows": len(group),
                    **label_summary,
                    **_topk_metrics(group, k),
                }
            )

    sort_cols = [*group_cols, "ranker", "k"]
    return pd.DataFrame(rows).sort_values(sort_cols).reset_index(drop=True)


def labeled_rank_summary_table(
    long_df: pd.DataFrame,
    group_cols: list[str] | None = None,
) -> pd.DataFrame:
    group_cols = group_cols or []
    labeled = long_df.loc[long_df["expected_output"].ne("")].copy()
    if labeled.empty:
        return pd.DataFrame(columns=[*group_cols, "ranker", "expected_output", "count", "mean_rank", "median_rank"])

    return (
        labeled.groupby([*group_cols, "ranker", "expected_output"], dropna=False, sort=True)["rank"]
        .agg(count="size", mean_rank="mean", median_rank="median", min_rank="min", max_rank="max")
        .reset_index()
    )


def head_to_head_table(
    df: pd.DataFrame,
    group_cols: list[str] | None = None,
) -> pd.DataFrame:
    group_cols = group_cols or []
    labeled = df.loc[df["expected_output"].isin(EXPECTED_LABELS)].copy()
    grouped = labeled.groupby([*group_cols, "expected_output"], dropna=False, sort=True)
    rows: list[dict[str, object]] = []

    for key, group in grouped:
        key_tuple = key if isinstance(key, tuple) else (key,)
        base = {column: value for column, value in zip([*group_cols, "expected_output"], key_tuple)}

        if base["expected_output"] == "TopAnswer":
            aragorn_better = int((group["aragorn_rank"] < group["arax_rank"]).sum())
            arax_better = int((group["aragorn_rank"] > group["arax_rank"]).sum())
        else:
            aragorn_better = int((group["aragorn_rank"] > group["arax_rank"]).sum())
            arax_better = int((group["aragorn_rank"] < group["arax_rank"]).sum())

        ties = int((group["aragorn_rank"] == group["arax_rank"]).sum())

        rows.append(
            {
                **base,
                "count": len(group),
                "aragorn_better": aragorn_better,
                "arax_better": arax_better,
                "ties": ties,
                "aragorn_better_rate": aragorn_better / len(group) if len(group) else math.nan,
                "arax_better_rate": arax_better / len(group) if len(group) else math.nan,
            }
        )

    sort_cols = [*group_cols, "expected_output"] if group_cols else ["expected_output"]
    return pd.DataFrame(rows).sort_values(sort_cols).reset_index(drop=True)


def save_table(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False)


def _slugify(value: str) -> str:
    return "".join(ch.lower() if ch.isalnum() else "_" for ch in value).strip("_")


def _plot_hexbin(
    plot_df: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str,
    path: Path,
    x_max: float | None = None,
    y_max: float | None = None,
) -> None:
    if plot_df.empty:
        return

    if x_max is not None:
        plot_df = plot_df.loc[plot_df[x_col].le(x_max)]
    if y_max is not None:
        plot_df = plot_df.loc[plot_df[y_col].le(y_max)]
    if plot_df.empty:
        return

    fig, ax = plt.subplots(figsize=(7, 6))
    hb = ax.hexbin(plot_df[x_col], plot_df[y_col], gridsize=40, cmap="viridis", mincnt=1)
    ax.set_title(title)
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    lower = min(plot_df[x_col].min(), plot_df[y_col].min())
    upper = max(plot_df[x_col].max(), plot_df[y_col].max())
    if x_max is not None or y_max is not None:
        lower = min(lower, 1)
        upper = min(
            max(
                plot_df[x_col].max(),
                plot_df[y_col].max(),
            ),
            min(
                x_max if x_max is not None else upper,
                y_max if y_max is not None else upper,
            ),
        )
    ax.plot([lower, upper], [lower, upper], linestyle="--", color="white", linewidth=1)
    if x_max is not None:
        ax.set_xlim(0.5, x_max + 0.5)
    if y_max is not None:
        ax.set_ylim(0.5, y_max + 0.5)
    fig.colorbar(hb, ax=ax, label="rows")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_global_relationships(df: pd.DataFrame, output_dir: Path) -> None:
    plots = (
        ("aragorn_score", "arax_score", "global_score_hexbin.png", "Global Score Agreement"),
        ("aragorn_rank", "arax_rank", "global_rank_hexbin.png", "Global Rank Agreement"),
    )

    for x_col, y_col, filename, title in plots:
        plot_df = df[[x_col, y_col]].dropna()
        _plot_hexbin(plot_df, x_col, y_col, title, output_dir / filename)

    rank_df = df[["aragorn_rank", "arax_rank"]].dropna()
    _plot_hexbin(
        rank_df,
        "aragorn_rank",
        "arax_rank",
        "Global Rank Agreement (Top 100 x Top 100)",
        output_dir / "global_rank_hexbin_top100.png",
        x_max=100,
        y_max=100,
    )


def plot_relationships_by_ara(df: pd.DataFrame, output_dir: Path) -> None:
    plots = (
        ("aragorn_score", "arax_score", "score_hexbin_by_ara.png", "Score Agreement by ARA"),
        ("aragorn_rank", "arax_rank", "rank_hexbin_by_ara.png", "Rank Agreement by ARA"),
    )

    aras = sorted(df["ara"].dropna().unique())
    if not aras:
        return

    for x_col, y_col, filename, figure_title in plots:
        fig, axes = plt.subplots(
            nrows=1,
            ncols=len(aras),
            figsize=(7 * len(aras), 6),
            squeeze=False,
        )
        for ax, ara in zip(axes[0], aras):
            plot_df = df.loc[df["ara"].eq(ara), [x_col, y_col]].dropna()
            if plot_df.empty:
                ax.set_visible(False)
                continue

            hb = ax.hexbin(plot_df[x_col], plot_df[y_col], gridsize=40, cmap="viridis", mincnt=1)
            ax.set_title(ara)
            ax.set_xlabel(x_col)
            ax.set_ylabel(y_col)
            lower = min(plot_df[x_col].min(), plot_df[y_col].min())
            upper = max(plot_df[x_col].max(), plot_df[y_col].max())
            ax.plot([lower, upper], [lower, upper], linestyle="--", color="white", linewidth=1)
            fig.colorbar(hb, ax=ax, label="rows")

        fig.suptitle(figure_title)
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=160)
        plt.close(fig)

        for ara in aras:
            plot_df = df.loc[df["ara"].eq(ara), [x_col, y_col]].dropna()
            if plot_df.empty:
                continue
            ara_slug = _slugify(ara)
            stem = "score" if x_col == "aragorn_score" else "rank"
            _plot_hexbin(
                plot_df,
                x_col,
                y_col,
                f"{ara} {stem.capitalize()} Agreement",
                output_dir / f"{ara_slug}_{stem}_hexbin.png",
            )


def plot_question_rank_correlation(correlation_by_question: pd.DataFrame, output_dir: Path) -> None:
    rank_rows = correlation_by_question.loc[correlation_by_question["measure"].eq("rank")].dropna(subset=["spearman"])
    if rank_rows.empty:
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(rank_rows["spearman"], bins=20, color="#2c7fb8", edgecolor="white")
    ax.set_title("Per-Question Rank Spearman Correlation")
    ax.set_xlabel("Spearman correlation")
    ax.set_ylabel("question count")
    fig.tight_layout()
    fig.savefig(output_dir / "per_question_rank_spearman_hist.png", dpi=160)
    plt.close(fig)


def plot_question_rank_correlation_by_ara(correlation_by_qid_ara: pd.DataFrame, output_dir: Path) -> None:
    rank_rows = correlation_by_qid_ara.loc[correlation_by_qid_ara["measure"].eq("rank")].dropna(subset=["spearman"])
    if rank_rows.empty:
        return

    aras = sorted(rank_rows["ara"].dropna().unique())
    if not aras:
        return

    fig, axes = plt.subplots(
        nrows=1,
        ncols=len(aras),
        figsize=(6 * len(aras), 5),
        squeeze=False,
        sharey=True,
    )
    for ax, ara in zip(axes[0], aras):
        values = rank_rows.loc[rank_rows["ara"].eq(ara), "spearman"]
        if values.empty:
            ax.set_visible(False)
            continue

        ax.hist(values, bins=20, color="#2c7fb8", edgecolor="white")
        ax.set_title(ara)
        ax.set_xlabel("Spearman correlation")
        ax.set_ylabel("question count")

        ara_slug = _slugify(ara)
        fig_single, ax_single = plt.subplots(figsize=(8, 5))
        ax_single.hist(values, bins=20, color="#2c7fb8", edgecolor="white")
        ax_single.set_title(f"Per-Question Rank Spearman Correlation: {ara}")
        ax_single.set_xlabel("Spearman correlation")
        ax_single.set_ylabel("question count")
        fig_single.tight_layout()
        fig_single.savefig(output_dir / f"{ara_slug}_per_question_rank_spearman_hist.png", dpi=160)
        plt.close(fig_single)

    fig.suptitle("Per-Question Rank Spearman Correlation by ARA")
    fig.tight_layout()
    fig.savefig(output_dir / "per_question_rank_spearman_hist_by_ara.png", dpi=160)
    plt.close(fig)


def plot_qid_ara_rank_correlation_by_ara(correlation_by_qid_ara: pd.DataFrame, output_dir: Path) -> None:
    rank_rows = correlation_by_qid_ara.loc[correlation_by_qid_ara["measure"].eq("rank")].dropna(subset=["spearman"])
    if rank_rows.empty:
        return

    order = sorted(rank_rows["ara"].dropna().unique())
    data = [rank_rows.loc[rank_rows["ara"].eq(ara), "spearman"] for ara in order]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.boxplot(data, tick_labels=order, patch_artist=True)
    ax.set_title("Rank Spearman by Question+ARA Group")
    ax.set_xlabel("ARA")
    ax.set_ylabel("Spearman correlation")
    fig.tight_layout()
    fig.savefig(output_dir / "qid_ara_rank_spearman_by_ara_boxplot.png", dpi=160)
    plt.close(fig)


def plot_hits_at_k(metrics_overall: pd.DataFrame, output_dir: Path) -> None:
    if metrics_overall.empty:
        return

    fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(8, 9), sharex=True)
    for ranker, ranker_df in metrics_overall.groupby("ranker", sort=True):
        axes[0].plot(ranker_df["k"], ranker_df["hits_at_k"], marker="o", label=ranker)
        axes[1].plot(ranker_df["k"], ranker_df["nevershow_at_k"], marker="o", label=ranker)

    axes[0].set_title("TopAnswer Hits@k")
    axes[0].set_ylabel("count in top k")
    axes[1].set_title("NeverShow@k")
    axes[1].set_xlabel("k")
    axes[1].set_ylabel("count in top k")
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.legend()

    fig.tight_layout()
    fig.savefig(output_dir / "hits_and_nevershow_at_k.png", dpi=160)
    plt.close(fig)


def plot_hits_at_k_by_ara(metrics_by_ara: pd.DataFrame, output_dir: Path) -> None:
    if metrics_by_ara.empty:
        return

    aras = sorted(metrics_by_ara["ara"].dropna().unique())
    if not aras:
        return

    fig, axes = plt.subplots(
        nrows=2,
        ncols=len(aras),
        figsize=(6 * len(aras), 9),
        squeeze=False,
        sharex="col",
    )

    for column_index, ara in enumerate(aras):
        ara_df = metrics_by_ara.loc[metrics_by_ara["ara"].eq(ara)]
        if ara_df.empty:
            axes[0][column_index].set_visible(False)
            axes[1][column_index].set_visible(False)
            continue

        for ranker, ranker_df in ara_df.groupby("ranker", sort=True):
            axes[0][column_index].plot(ranker_df["k"], ranker_df["hits_at_k"], marker="o", label=ranker)
            axes[1][column_index].plot(ranker_df["k"], ranker_df["nevershow_at_k"], marker="o", label=ranker)

        axes[0][column_index].set_title(ara)
        axes[0][column_index].set_ylabel("hits in top k")
        axes[1][column_index].set_xlabel("k")
        axes[1][column_index].set_ylabel("NeverShow in top k")
        axes[0][column_index].grid(alpha=0.2)
        axes[1][column_index].grid(alpha=0.2)
        axes[0][column_index].legend()

        ara_slug = _slugify(ara)
        fig_single, single_axes = plt.subplots(nrows=2, ncols=1, figsize=(8, 9), sharex=True)
        for ranker, ranker_df in ara_df.groupby("ranker", sort=True):
            single_axes[0].plot(ranker_df["k"], ranker_df["hits_at_k"], marker="o", label=ranker)
            single_axes[1].plot(ranker_df["k"], ranker_df["nevershow_at_k"], marker="o", label=ranker)
        single_axes[0].set_title(f"{ara} TopAnswer Hits@k")
        single_axes[0].set_ylabel("count in top k")
        single_axes[1].set_title(f"{ara} NeverShow@k")
        single_axes[1].set_xlabel("k")
        single_axes[1].set_ylabel("count in top k")
        for ax in single_axes:
            ax.grid(alpha=0.2)
            ax.legend()
        fig_single.tight_layout()
        fig_single.savefig(output_dir / f"{ara_slug}_hits_and_nevershow_at_k.png", dpi=160)
        plt.close(fig_single)

    fig.suptitle("Hits@k and NeverShow@k by ARA")
    fig.tight_layout()
    fig.savefig(output_dir / "hits_and_nevershow_at_k_by_ara.png", dpi=160)
    plt.close(fig)


def plot_sensitivity_specificity(metrics_overall: pd.DataFrame, output_dir: Path) -> None:
    if metrics_overall.empty:
        return

    fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(8, 9), sharex=True)
    for ranker, ranker_df in metrics_overall.groupby("ranker", sort=True):
        axes[0].plot(ranker_df["k"], ranker_df["sensitivity_at_k"], marker="o", label=ranker)
        axes[1].plot(ranker_df["k"], ranker_df["specificity_at_k"], marker="o", label=ranker)

    axes[0].set_title("Sensitivity by k")
    axes[0].set_ylabel("sensitivity")
    axes[1].set_title("Specificity by k")
    axes[1].set_xlabel("k")
    axes[1].set_ylabel("specificity")
    axes[0].set_ylim(0, 1.05)
    axes[1].set_ylim(0, 1.05)
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.legend()

    fig.tight_layout()
    fig.savefig(output_dir / "sensitivity_specificity_at_k.png", dpi=160)
    plt.close(fig)


def run_analysis(input_path: Path, output_dir: Path, ks: Iterable[int]) -> dict[str, pd.DataFrame]:
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_results(input_path)
    long_df = ranker_long_frame(df)

    dataset_summary = summarize_dataset(df)
    dataset_label_counts = label_counts_table(df)
    correlation_global = correlation_table(df)
    correlation_by_question = correlation_table(df, ["qid"])
    correlation_by_ara = correlation_table(df, ["ara"])
    correlation_by_qid_ara = correlation_table(df, ["qid", "ara"])

    metrics_overall = ranking_metrics_table(long_df, ks)
    metrics_by_ara = ranking_metrics_table(long_df, ks, ["ara"])
    metrics_by_question = ranking_metrics_table(long_df, ks, ["qid"])
    labeled_summary_overall = labeled_rank_summary_table(long_df)
    labeled_summary_by_ara = labeled_rank_summary_table(long_df, ["ara"])
    head_to_head_overall = head_to_head_table(df)
    head_to_head_by_ara = head_to_head_table(df, ["ara"])

    tables = {
        "dataset_summary": dataset_summary,
        "dataset_label_counts": dataset_label_counts,
        "correlation_global": correlation_global,
        "correlation_by_question": correlation_by_question,
        "correlation_by_ara": correlation_by_ara,
        "correlation_by_qid_ara": correlation_by_qid_ara,
        "ranking_metrics_overall": metrics_overall,
        "ranking_metrics_by_ara": metrics_by_ara,
        "ranking_metrics_by_question": metrics_by_question,
        "labeled_rank_summary_overall": labeled_summary_overall,
        "labeled_rank_summary_by_ara": labeled_summary_by_ara,
        "head_to_head_overall": head_to_head_overall,
        "head_to_head_by_ara": head_to_head_by_ara,
    }

    for name, table in tables.items():
        save_table(table, output_dir / f"{name}.csv")

    plot_global_relationships(df, output_dir)
    plot_relationships_by_ara(df, output_dir)
    plot_question_rank_correlation(correlation_by_question, output_dir)
    plot_question_rank_correlation_by_ara(correlation_by_qid_ara, output_dir)
    plot_qid_ara_rank_correlation_by_ara(correlation_by_qid_ara, output_dir)
    plot_hits_at_k(metrics_overall, output_dir)
    plot_hits_at_k_by_ara(metrics_by_ara, output_dir)
    plot_sensitivity_specificity(metrics_overall, output_dir)

    return tables
