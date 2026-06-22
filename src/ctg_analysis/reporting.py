import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import CLASS_NAMES


plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


def save_table(frame: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def save_json(payload: dict[str, object], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def plot_class_distribution(target: pd.Series, path: Path) -> Path:
    counts = target.value_counts().sort_index()
    figure, axis = plt.subplots(figsize=(6.5, 4.5))
    sns.barplot(x=[CLASS_NAMES[int(x)] for x in counts.index], y=counts.values, color="#4472C4", ax=axis)
    axis.set_xlabel("胎儿健康状态")
    axis.set_ylabel("样本数")
    axis.set_title("NSP 类别分布")
    for index, value in enumerate(counts.values):
        axis.text(index, value, str(value), ha="center", va="bottom")
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)
    return path


def plot_feature_boxplots(frame: pd.DataFrame, features: list[str], path: Path) -> Path:
    melted = frame[features + ["NSP"]].melt(id_vars="NSP", var_name="feature", value_name="value")
    melted["NSP"] = melted["NSP"].map(CLASS_NAMES)
    grid = sns.catplot(
        data=melted,
        x="NSP",
        y="value",
        order=list(CLASS_NAMES.values()),
        col="feature",
        col_wrap=3,
        kind="box",
        sharey=False,
        height=3.2,
        aspect=1.05,
        color="#8FAADC",
    )
    grid.set_axis_labels("胎儿健康状态", "特征值")
    grid.figure.suptitle("主要 CTG 特征的组间分布", y=1.02)
    grid.figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(grid.figure)
    return path


def plot_confusion(matrix: np.ndarray, path: Path) -> Path:
    names = list(CLASS_NAMES.values())
    figure, axis = plt.subplots(figsize=(6, 5))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=names, yticklabels=names, ax=axis)
    axis.set_xlabel("预测类别")
    axis.set_ylabel("真实类别")
    axis.set_title("独立测试集混淆矩阵")
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)
    return path


def plot_model_comparison(comparison: pd.DataFrame, path: Path) -> Path:
    display = comparison.copy()
    display["candidate"] = display["model"] + " (" + display["weighting"] + ")"
    display = display.sort_values("macro_f1_mean", ascending=True)
    figure, axis = plt.subplots(figsize=(8, 5.5))
    axis.barh(display["candidate"], display["macro_f1_mean"], xerr=display["macro_f1_std"], color="#5B9BD5")
    axis.set_xlabel("五折交叉验证 Macro-F1")
    axis.set_ylabel("候选模型")
    axis.set_xlim(0, 1)
    axis.set_title("模型性能比较")
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)
    return path


def plot_importance(importance: pd.DataFrame, path: Path, top_n: int = 12) -> Path:
    display = importance.head(top_n).sort_values("importance_mean")
    figure, axis = plt.subplots(figsize=(7.5, 5.5))
    axis.barh(display["feature"], display["importance_mean"], xerr=display["importance_std"], color="#70AD47")
    axis.set_xlabel("Macro-F1 置换重要性")
    axis.set_ylabel("特征")
    axis.set_title("最终模型的特征重要性")
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)
    return path
