from pathlib import Path

from ranker_compare.analysis import (
    correlation_table,
    head_to_head_table,
    load_results,
    ranker_long_frame,
    run_analysis,
    ranking_metrics_table,
)
from ranker_compare.question_rank_scatter_grid import render_question_rank_scatter_grid


def test_load_results_normalizes_columns(tmp_path: Path) -> None:
    data = "\t".join(
        [
            "qid",
            "ARA",
            "expected_output",
            "aragorn_score",
            "arax_score",
            "aragorn_rank",
            "arax_rank",
        ]
    )
    data += "\n0\tARAGORN_ARA\tTopAnswer\t0.1\t0.9\t1\t2\n"
    path = tmp_path / "input.tsv"
    path.write_text(data)

    df = load_results(path)

    assert "ara" in df.columns
    assert df.loc[0, "ara"] == "ARAGORN_ARA"
    assert df.loc[0, "aragorn_rank"] == 1


def test_correlation_table_reports_perfect_rank_agreement(tmp_path: Path) -> None:
    path = tmp_path / "fixtures.tsv"
    path.write_text(
        "\n".join(
            [
                "qid\tARA\texpected_output\taragorn_score\tarax_score\taragorn_rank\tarax_rank",
                "0\tARAGORN_ARA\tTopAnswer\t0.9\t0.8\t1\t1",
                "0\tARAGORN_ARA\t\t0.5\t0.4\t2\t2",
                "0\tARAGORN_ARA\tNeverShow\t0.1\t0.2\t3\t3",
            ]
        )
    )
    df = load_results(path)

    table = correlation_table(df)
    rank_row = table.loc[table["measure"].eq("rank")].iloc[0]

    assert rank_row["spearman"] == 1.0
    assert rank_row["mean_abs_diff"] == 0.0


def test_ranking_metrics_and_head_to_head(tmp_path: Path) -> None:
    path = tmp_path / "metrics.tsv"
    path.write_text(
        "\n".join(
            [
                "qid\tARA\texpected_output\taragorn_score\tarax_score\taragorn_rank\tarax_rank",
                "0\tARAGORN_ARA\tTopAnswer\t0.9\t0.2\t1\t4",
                "0\tARAGORN_ARA\tTopAnswer\t0.8\t0.7\t2\t2",
                "0\tARAGORN_ARA\tNeverShow\t0.3\t0.9\t3\t1",
                "0\tARAGORN_ARA\tNeverShow\t0.2\t0.1\t4\t5",
            ]
        )
    )
    df = load_results(path)
    long_df = ranker_long_frame(df)

    metrics = ranking_metrics_table(long_df, ks=[2])
    aragorn_row = metrics.loc[metrics["ranker"].eq("ARAGORN_RANKER")].iloc[0]
    arax_row = metrics.loc[metrics["ranker"].eq("ARAX_RANKER")].iloc[0]
    head_to_head = head_to_head_table(df)

    assert aragorn_row["hits_at_k"] == 2
    assert aragorn_row["nevershow_at_k"] == 0
    assert aragorn_row["sensitivity_at_k"] == 1.0
    assert aragorn_row["specificity_at_k"] == 1.0

    assert arax_row["hits_at_k"] == 1
    assert arax_row["nevershow_at_k"] == 1
    assert arax_row["sensitivity_at_k"] == 0.5
    assert arax_row["specificity_at_k"] == 0.5

    top_answer_row = head_to_head.loc[head_to_head["expected_output"].eq("TopAnswer")].iloc[0]
    never_show_row = head_to_head.loc[head_to_head["expected_output"].eq("NeverShow")].iloc[0]

    assert top_answer_row["aragorn_better"] == 1
    assert top_answer_row["ties"] == 1
    assert never_show_row["aragorn_better"] == 1


def test_run_analysis_writes_per_ara_plot_outputs(tmp_path: Path) -> None:
    path = tmp_path / "input.tsv"
    path.write_text(
        "\n".join(
            [
                "qid\tARA\texpected_output\taragorn_score\tarax_score\taragorn_rank\tarax_rank",
                "0\tARAGORN_ARA\tTopAnswer\t0.9\t0.8\t1\t2",
                "0\tARAGORN_ARA\tNeverShow\t0.1\t0.2\t2\t1",
                "1\tARAX_ARA\tTopAnswer\t0.8\t0.7\t1\t1",
                "1\tARAX_ARA\tNeverShow\t0.2\t0.1\t2\t2",
                "2\tBTE_ARA\tTopAnswer\t0.7\t0.6\t1\t2",
                "2\tBTE_ARA\tNeverShow\t0.3\t0.4\t2\t1",
            ]
        )
    )

    output_dir = tmp_path / "outputs"
    run_analysis(path, output_dir, ks=[1, 2])

    expected_files = [
        "score_hexbin_by_ara.png",
        "rank_hexbin_by_ara.png",
        "aragorn_ara_score_hexbin.png",
        "aragorn_ara_rank_hexbin.png",
        "arax_ara_score_hexbin.png",
        "arax_ara_rank_hexbin.png",
        "bte_ara_score_hexbin.png",
        "bte_ara_rank_hexbin.png",
        "per_question_rank_spearman_hist_by_ara.png",
        "aragorn_ara_per_question_rank_spearman_hist.png",
        "arax_ara_per_question_rank_spearman_hist.png",
        "bte_ara_per_question_rank_spearman_hist.png",
        "hits_and_nevershow_at_k_by_ara.png",
        "aragorn_ara_hits_and_nevershow_at_k.png",
        "arax_ara_hits_and_nevershow_at_k.png",
        "bte_ara_hits_and_nevershow_at_k.png",
    ]

    for filename in expected_files:
        assert (output_dir / filename).exists(), filename


def test_render_question_rank_scatter_grid_writes_four_files(tmp_path: Path) -> None:
    path = tmp_path / "input.tsv"
    path.write_text(
        "\n".join(
            [
                "qid\tARA\texpected_output\taragorn_score\tarax_score\taragorn_rank\tarax_rank",
                "0\tARAGORN_ARA\tTopAnswer\t0.9\t0.8\t1\t2",
                "0\tARAGORN_ARA\t\t0.8\t0.7\t2\t1",
                "1\tARAX_ARA\tNeverShow\t0.1\t0.2\t3\t1",
                "1\tARAX_ARA\t\t0.2\t0.3\t1\t2",
                "2\tBTE_ARA\t\t0.3\t0.4\t2\t2",
                "2\tBTE_ARA\tTopAnswer\t0.7\t0.6\t1\t3",
            ]
        )
    )

    outputs = render_question_rank_scatter_grid(path, tmp_path / "outputs")
    names = sorted(path.name for path in outputs)

    assert names == [
        "question_rank_scatter_grid_aragorn_ara.png",
        "question_rank_scatter_grid_arax_ara.png",
        "question_rank_scatter_grid_bte_ara.png",
        "question_rank_scatter_grid_total.png",
    ]
