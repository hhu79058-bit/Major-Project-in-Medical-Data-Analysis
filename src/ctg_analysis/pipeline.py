import argparse
import platform
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split

from .config import CLASS_NAMES, FEATURE_COLUMNS, ProjectConfig
from .data import download_dataset, load_ctg_excel
from .evaluation import evaluate_model, permutation_feature_importance
from .modeling import build_models, compare_weighting_strategies
from .reporting import (
    plot_class_distribution,
    plot_confusion,
    plot_feature_boxplots,
    plot_importance,
    plot_model_comparison,
    save_json,
    save_table,
)
from .statistics import (
    calculate_vif,
    descriptive_by_class,
    fit_multinomial_logit,
    select_regression_features,
    univariate_tests,
)
from .validation import validate_dataset


def run_analysis(config: ProjectConfig) -> dict[str, object]:
    config.create_output_dirs()
    frame = load_ctg_excel(config.source_file)
    quality = validate_dataset(frame)

    descriptive = descriptive_by_class(frame, FEATURE_COLUMNS)
    univariate = univariate_tests(frame, FEATURE_COLUMNS)
    vif = calculate_vif(frame[FEATURE_COLUMNS])
    regression_features = select_regression_features(frame, FEATURE_COLUMNS)
    regression = fit_multinomial_logit(frame, regression_features)

    save_table(descriptive, config.table_dir / "descriptive_by_class.csv")
    save_table(univariate, config.table_dir / "univariate_tests.csv")
    save_table(vif, config.table_dir / "vif.csv")
    save_table(regression, config.table_dir / "multinomial_logit.csv")

    X_train, X_test, y_train, y_test = train_test_split(
        frame[FEATURE_COLUMNS],
        frame["NSP"],
        test_size=config.test_size,
        random_state=config.random_seed,
        stratify=frame["NSP"],
    )
    comparison = compare_weighting_strategies(
        X_train, y_train, folds=5, random_seed=config.random_seed
    )
    save_table(comparison, config.table_dir / "model_comparison.csv")

    best = comparison.iloc[0]
    class_weight = None if best["weighting"] == "unweighted" else "balanced"
    model = build_models(config.random_seed, class_weight)[str(best["model"])]
    model.fit(X_train, y_train)
    evaluation = evaluate_model(model, X_test, y_test)
    importance = permutation_feature_importance(model, X_test, y_test, config.random_seed)

    save_table(evaluation.per_class, config.table_dir / "test_per_class.csv")
    save_table(pd.DataFrame([evaluation.metrics]), config.table_dir / "test_metrics.csv")
    save_table(importance, config.table_dir / "permutation_importance.csv")
    joblib.dump(model, config.model_dir / "best_model.joblib")

    top_features = univariate.head(6)["feature"].tolist()
    plot_class_distribution(frame["NSP"], config.figure_dir / "class_distribution.png")
    plot_feature_boxplots(frame, top_features, config.figure_dir / "top_feature_boxplots.png")
    plot_model_comparison(comparison, config.figure_dir / "model_comparison.png")
    plot_confusion(evaluation.confusion, config.figure_dir / "confusion_matrix.png")
    plot_importance(importance, config.figure_dir / "permutation_importance.png")

    metadata = {
        "dataset": "UCI Cardiotocography, dataset 193",
        "source_url": "https://archive.ics.uci.edu/dataset/193/cardiotocography",
        "quality": quality,
        "regression_features": regression_features,
        "random_seed": config.random_seed,
        "test_size": config.test_size,
        "cross_validation_folds": 5,
        "best_model": str(best["model"]),
        "weighting": str(best["weighting"]),
        "test_metrics": evaluation.metrics,
        "python_version": platform.python_version(),
        "scikit_learn_version": sklearn.__version__,
    }
    save_json(metadata, config.output_dir / "run_metadata.json")
    _write_summary(config.output_dir / "analysis_summary.md", metadata, comparison, importance)
    return metadata


def _write_summary(
    path: Path,
    metadata: dict[str, object],
    comparison: pd.DataFrame,
    importance: pd.DataFrame,
) -> None:
    quality = metadata["quality"]
    metrics = metadata["test_metrics"]
    class_counts = quality["class_counts"]
    lines = [
        "# CTG 分析结果摘要",
        "",
        "## 数据质量",
        "",
        f"- 有效样本：{quality['samples']} 条",
        f"- 输入特征：{quality['features']} 个",
        f"- 缺失值：{quality['missing_values']} 个",
        f"- 完全重复记录：{quality['duplicate_rows']} 条",
        f"- 类别分布：正常 {class_counts[1]}，可疑 {class_counts[2]}，病理 {class_counts[3]}",
        "",
        "## 最终模型",
        "",
        f"- 模型：{metadata['best_model']}",
        f"- 类别权重：{metadata['weighting']}",
        f"- 测试集准确率：{metrics['accuracy']:.3f}",
        f"- 测试集平衡准确率：{metrics['balanced_accuracy']:.3f}",
        f"- 测试集 Macro-F1：{metrics['macro_f1']:.3f}",
        f"- 测试集 Macro-AUC OvR：{metrics['macro_auc_ovr']:.3f}",
        "",
        "## 交叉验证前三名",
        "",
        _markdown_table(comparison.head(3)),
        "",
        "## 最重要的五个特征",
        "",
        _markdown_table(importance.head(5)),
        "",
        "## 解释边界",
        "",
        "结果反映该数据集内的统计关联和预测表现，不证明因果关系，也不能直接用于临床诊断。",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _markdown_table(frame: pd.DataFrame) -> str:
    columns = [str(column) for column in frame.columns]
    header = "| " + " | ".join(columns) + " |"
    divider = "| " + " | ".join("---" for _ in columns) + " |"
    rows = []
    for values in frame.itertuples(index=False, name=None):
        cells = [f"{value:.4f}" if isinstance(value, float) else str(value) for value in values]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, divider, *rows])


def main() -> None:
    parser = argparse.ArgumentParser(description="运行 UCI CTG 胎儿健康三分类分析")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    config = ProjectConfig(root=args.root.resolve())
    if args.download:
        download_dataset(config.raw_dir)
    metadata = run_analysis(config)
    metrics = metadata["test_metrics"]
    print(
        f"完成：{metadata['best_model']}，Macro-F1={metrics['macro_f1']:.3f}，"
        f"Macro-AUC={metrics['macro_auc_ovr']:.3f}"
    )


if __name__ == "__main__":
    main()
