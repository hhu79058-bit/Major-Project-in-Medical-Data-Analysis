import json

import numpy as np
import pandas as pd

from ctg_analysis.reporting import (
    plot_class_distribution,
    plot_confusion,
    plot_importance,
    plot_model_comparison,
    save_json,
    save_table,
)


def test_reporting_writes_nonempty_tables_figures_and_metadata(tmp_path) -> None:
    table = save_table(pd.DataFrame({"value": [1, 2]}), tmp_path / "table.csv")
    metadata = save_json({"status": "ok"}, tmp_path / "metadata.json")
    class_plot = plot_class_distribution(pd.Series([1, 1, 2, 3]), tmp_path / "classes.png")
    confusion = plot_confusion(np.eye(3, dtype=int), tmp_path / "confusion.png")
    comparison = plot_model_comparison(
        pd.DataFrame(
            {
                "model": ["a"],
                "weighting": ["unweighted"],
                "macro_f1_mean": [0.8],
                "macro_f1_std": [0.02],
            }
        ),
        tmp_path / "comparison.png",
    )
    importance = plot_importance(
        pd.DataFrame(
            {"feature": ["x1", "x2"], "importance_mean": [0.2, 0.1], "importance_std": [0.01, 0.02]}
        ),
        tmp_path / "importance.png",
    )

    assert json.loads(metadata.read_text(encoding="utf-8")) == {"status": "ok"}
    assert table.stat().st_size > 0
    for path in (class_plot, confusion, comparison, importance):
        assert path.read_bytes().startswith(b"\x89PNG")

