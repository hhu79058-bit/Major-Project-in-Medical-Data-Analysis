# CTG Fetal Health Analysis Implementation Plan

> **状态说明（2026-06-23）：** 用户随后明确要求取消 TDD，改按普通课程大作业流程执行。本文件保留为早期规划记录，不再作为当前运行说明。实际安装、运行和交付方式以仓库根目录 `README.md` 为准。

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 构建一个可复现、可测试的 Python 分析项目，从 UCI CTG 数据生成统计分析、三分类模型评估、模型解释和课程报告素材。

**Architecture:** 核心逻辑放在 `src/ctg_analysis/` 的小型模块中，命令行入口只串联数据获取、校验、分析和导出。原始数据只读，所有尺度变换在 scikit-learn Pipeline 内完成，测试集只参与最终评估。

**Tech Stack:** Python 3.11+、pandas、NumPy、SciPy、statsmodels、scikit-learn、Matplotlib、Seaborn、ucimlrepo、joblib、pytest

---

## File Map

- `pyproject.toml`: 项目元数据、依赖、pytest 设置和命令行入口。
- `.gitignore`: 忽略虚拟环境、缓存、下载数据和生成结果。
- `README.md`: 安装、数据来源、运行方式、目录结构和研究边界。
- `src/ctg_analysis/config.py`: 固定随机种子、目标标签和路径配置。
- `src/ctg_analysis/data.py`: 从 UCI 获取数据并保存原始快照。
- `src/ctg_analysis/validation.py`: 校验字段、目标类别和数据质量。
- `src/ctg_analysis/preprocessing.py`: 分层划分和模型预处理管线。
- `src/ctg_analysis/statistics.py`: 描述统计、组间检验、多重校正和多项逻辑回归。
- `src/ctg_analysis/modeling.py`: 建立候选模型与交叉验证。
- `src/ctg_analysis/evaluation.py`: 统一计算测试集指标和混淆矩阵。
- `src/ctg_analysis/reporting.py`: 导出 CSV、PNG、模型和运行元数据。
- `src/ctg_analysis/pipeline.py`: 主分析流程与命令行入口。
- `tests/`: 与上述模块一一对应的行为测试。
- `docs/report-outline.md`: 课程报告结构和结果引用位置。
- `docs/ai-use-record.md`: AI 使用记录模板。

## Task 1: Project Scaffold and Reproducible Configuration

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `README.md`
- Create: `src/ctg_analysis/__init__.py`
- Create: `src/ctg_analysis/config.py`
- Test: `tests/test_config.py`

- [ ] **Step 1: Write the failing configuration test**

```python
from pathlib import Path

from ctg_analysis.config import ProjectConfig


def test_project_config_builds_expected_directories(tmp_path: Path) -> None:
    config = ProjectConfig(root=tmp_path)

    assert config.raw_dir == tmp_path / "data" / "raw"
    assert config.figure_dir == tmp_path / "outputs" / "figures"
    assert config.random_seed == 20260623
    assert config.class_names == {1: "normal", 2: "suspect", 3: "pathologic"}
```

- [ ] **Step 2: Run the test and verify RED**

Run: `python -m pytest tests/test_config.py -v`

Expected: FAIL with `ModuleNotFoundError: No module named 'ctg_analysis'`.

- [ ] **Step 3: Add packaging and minimal configuration**

Create `pyproject.toml` with:

```toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "ctg-fetal-health-analysis"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
  "joblib>=1.4,<2",
  "matplotlib>=3.9,<4",
  "numpy>=2.0,<3",
  "pandas>=2.2,<3",
  "scikit-learn>=1.5,<2",
  "scipy>=1.14,<2",
  "seaborn>=0.13,<1",
  "statsmodels>=0.14,<1",
  "ucimlrepo>=0.0.7,<1",
]

[project.optional-dependencies]
dev = ["pytest>=8.3,<9", "pytest-cov>=5,<6"]

[project.scripts]
ctg-analysis = "ctg_analysis.pipeline:main"

[tool.pytest.ini_options]
addopts = "-ra"
testpaths = ["tests"]
```

Create `src/ctg_analysis/config.py` with:

```python
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class ProjectConfig:
    root: Path = field(default_factory=Path.cwd)
    random_seed: int = 20260623
    test_size: float = 0.20
    class_names: dict[int, str] = field(
        default_factory=lambda: {1: "normal", 2: "suspect", 3: "pathologic"}
    )

    @property
    def raw_dir(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.root / "data" / "processed"

    @property
    def output_dir(self) -> Path:
        return self.root / "outputs"

    @property
    def figure_dir(self) -> Path:
        return self.output_dir / "figures"

    @property
    def table_dir(self) -> Path:
        return self.output_dir / "tables"

    @property
    def model_dir(self) -> Path:
        return self.output_dir / "models"
```

Create an empty `src/ctg_analysis/__init__.py`. Add `.venv/`, `__pycache__/`, `.pytest_cache/`, `data/raw/`, `data/processed/`, and `outputs/` to `.gitignore`. Add exact setup commands to `README.md`.

- [ ] **Step 4: Install the package and verify GREEN**

Run: `python -m pip install -e ".[dev]"`

Run: `python -m pytest tests/test_config.py -v`

Expected: PASS.

- [ ] **Step 5: Commit the scaffold**

```bash
git add pyproject.toml .gitignore README.md src/ctg_analysis/__init__.py src/ctg_analysis/config.py tests/test_config.py
git commit -m "build: scaffold CTG analysis project"
```

## Task 2: UCI Data Acquisition and Raw Snapshot

**Files:**
- Create: `src/ctg_analysis/data.py`
- Test: `tests/test_data.py`

- [ ] **Step 1: Write failing tests for dataset assembly and persistence**

```python
from pathlib import Path

import pandas as pd

from ctg_analysis.data import assemble_dataset, save_raw_snapshot


def test_assemble_dataset_joins_features_and_target() -> None:
    features = pd.DataFrame({"LB": [120.0, 130.0], "AC": [0.0, 0.01]})
    targets = pd.DataFrame({"NSP": [1, 3]})

    result = assemble_dataset(features, targets)

    assert result.columns.tolist() == ["LB", "AC", "NSP"]
    assert result["NSP"].tolist() == [1, 3]


def test_save_raw_snapshot_does_not_overwrite_existing_file(tmp_path: Path) -> None:
    frame = pd.DataFrame({"LB": [120.0], "NSP": [1]})
    path = save_raw_snapshot(frame, tmp_path)

    try:
        save_raw_snapshot(frame, tmp_path)
    except FileExistsError:
        pass
    else:
        raise AssertionError("existing raw snapshot must not be overwritten")

    assert path.read_text(encoding="utf-8").startswith("LB,NSP")
```

- [ ] **Step 2: Run the tests and verify RED**

Run: `python -m pytest tests/test_data.py -v`

Expected: FAIL because `ctg_analysis.data` does not exist.

- [ ] **Step 3: Implement data acquisition boundaries**

```python
from pathlib import Path

import pandas as pd
from ucimlrepo import fetch_ucirepo


UCI_DATASET_ID = 193


def assemble_dataset(features: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    if "NSP" not in targets.columns:
        raise ValueError("UCI target table must contain NSP")
    if not features.index.equals(targets.index):
        raise ValueError("feature and target indices do not align")
    return pd.concat([features.copy(), targets[["NSP"]].copy()], axis=1)


def fetch_ctg_dataset() -> pd.DataFrame:
    dataset = fetch_ucirepo(id=UCI_DATASET_ID)
    return assemble_dataset(dataset.data.features, dataset.data.targets)


def save_raw_snapshot(frame: pd.DataFrame, raw_dir: Path) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / "cardiotocography_uci_193.csv"
    if path.exists():
        raise FileExistsError(f"raw snapshot already exists: {path}")
    frame.to_csv(path, index=False)
    return path


def load_raw_snapshot(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"raw dataset not found: {path}")
    return pd.read_csv(path)
```

- [ ] **Step 4: Verify GREEN**

Run: `python -m pytest tests/test_data.py -v`

Expected: 2 tests PASS.

- [ ] **Step 5: Commit data acquisition**

```bash
git add src/ctg_analysis/data.py tests/test_data.py
git commit -m "feat: add UCI CTG data acquisition"
```

## Task 3: Dataset Schema and Quality Validation

**Files:**
- Create: `src/ctg_analysis/validation.py`
- Test: `tests/test_validation.py`

- [ ] **Step 1: Write failing schema tests**

```python
import pandas as pd
import pytest

from ctg_analysis.validation import validate_ctg_data


def valid_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "LB": [120.0, 130.0, 140.0],
            "AC": [0.0, 0.01, 0.02],
            "NSP": [1, 2, 3],
        }
    )


def test_validate_ctg_data_accepts_three_classes() -> None:
    report = validate_ctg_data(valid_frame(), required_features={"LB", "AC"})
    assert report["class_counts"] == {1: 1, 2: 1, 3: 1}


def test_validate_ctg_data_rejects_unknown_target() -> None:
    frame = valid_frame()
    frame.loc[0, "NSP"] = 4
    with pytest.raises(ValueError, match="unexpected NSP classes"):
        validate_ctg_data(frame, required_features={"LB", "AC"})


def test_validate_ctg_data_rejects_missing_required_feature() -> None:
    with pytest.raises(ValueError, match="missing required columns"):
        validate_ctg_data(valid_frame(), required_features={"LB", "AC", "FM"})
```

- [ ] **Step 2: Run the tests and verify RED**

Run: `python -m pytest tests/test_validation.py -v`

Expected: FAIL because `ctg_analysis.validation` does not exist.

- [ ] **Step 3: Implement strict validation**

```python
from collections.abc import Collection

import pandas as pd


EXPECTED_CLASSES = {1, 2, 3}


def validate_ctg_data(
    frame: pd.DataFrame,
    required_features: Collection[str],
) -> dict[str, object]:
    required = set(required_features) | {"NSP"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    if frame.empty:
        raise ValueError("CTG dataset is empty")
    if frame[list(required)].isna().any().any():
        raise ValueError("CTG dataset contains missing values in required columns")
    classes = {int(value) for value in frame["NSP"].unique()}
    if classes != EXPECTED_CLASSES:
        raise ValueError(f"unexpected NSP classes: {sorted(classes)}")
    non_numeric = [name for name in required if not pd.api.types.is_numeric_dtype(frame[name])]
    if non_numeric:
        raise ValueError(f"non-numeric required columns: {sorted(non_numeric)}")
    return {
        "rows": int(len(frame)),
        "columns": int(frame.shape[1]),
        "duplicate_rows": int(frame.duplicated().sum()),
        "class_counts": {
            int(key): int(value)
            for key, value in frame["NSP"].value_counts().sort_index().items()
        },
    }
```

- [ ] **Step 4: Verify GREEN**

Run: `python -m pytest tests/test_validation.py -v`

Expected: 3 tests PASS.

- [ ] **Step 5: Commit validation**

```bash
git add src/ctg_analysis/validation.py tests/test_validation.py
git commit -m "feat: validate CTG dataset schema"
```

## Task 4: Stratified Split and Leakage-Safe Preprocessing

**Files:**
- Create: `src/ctg_analysis/preprocessing.py`
- Test: `tests/test_preprocessing.py`

- [ ] **Step 1: Write failing split and pipeline tests**

```python
import numpy as np
import pandas as pd

from ctg_analysis.preprocessing import build_scaled_pipeline, stratified_split


def test_stratified_split_preserves_all_classes() -> None:
    frame = pd.DataFrame(
        {"x": range(30), "NSP": np.repeat([1, 2, 3], 10)}
    )
    split = stratified_split(frame, target="NSP", test_size=0.2, random_seed=7)
    assert set(split.y_train) == {1, 2, 3}
    assert set(split.y_test) == {1, 2, 3}
    assert len(split.X_test) == 6


def test_scaler_is_not_fitted_before_pipeline_fit() -> None:
    pipeline = build_scaled_pipeline()
    assert not hasattr(pipeline.named_steps["scale"], "mean_")
```

- [ ] **Step 2: Run the tests and verify RED**

Run: `python -m pytest tests/test_preprocessing.py -v`

Expected: FAIL because `ctg_analysis.preprocessing` does not exist.

- [ ] **Step 3: Implement the split and unfitted pipeline**

```python
from dataclasses import dataclass

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class DataSplit:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def stratified_split(
    frame: pd.DataFrame,
    target: str,
    test_size: float,
    random_seed: int,
) -> DataSplit:
    X = frame.drop(columns=[target])
    y = frame[target].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_seed,
        stratify=y,
    )
    return DataSplit(X_train, X_test, y_train, y_test)


def build_scaled_pipeline(class_weight: str | None = None) -> Pipeline:
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    max_iter=3000,
                    class_weight=class_weight,
                    random_state=20260623,
                ),
            ),
        ]
    )
```

- [ ] **Step 4: Verify GREEN**

Run: `python -m pytest tests/test_preprocessing.py -v`

Expected: 2 tests PASS.

- [ ] **Step 5: Commit preprocessing**

```bash
git add src/ctg_analysis/preprocessing.py tests/test_preprocessing.py
git commit -m "feat: add leakage-safe preprocessing"
```

## Task 5: Descriptive Statistics and Univariate Tests

**Files:**
- Create: `src/ctg_analysis/statistics.py`
- Test: `tests/test_statistics.py`

- [ ] **Step 1: Write failing statistical analysis tests**

```python
import pandas as pd

from ctg_analysis.statistics import describe_by_class, univariate_kruskal


def sample_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "LB": [110, 111, 120, 121, 140, 141],
            "AC": [0, 0, 1, 1, 2, 2],
            "NSP": [1, 1, 2, 2, 3, 3],
        }
    )


def test_describe_by_class_has_one_row_per_feature_and_class() -> None:
    result = describe_by_class(sample_frame(), target="NSP")
    assert len(result) == 6
    assert set(result.columns) >= {"feature", "NSP", "median", "q1", "q3"}


def test_univariate_kruskal_applies_fdr_correction() -> None:
    result = univariate_kruskal(sample_frame(), target="NSP")
    assert result["feature"].tolist() == ["AC", "LB"]
    assert result["p_adjusted"].between(0, 1).all()
    assert result["effect_size_epsilon_squared"].between(0, 1).all()
```

- [ ] **Step 2: Run the tests and verify RED**

Run: `python -m pytest tests/test_statistics.py -v`

Expected: FAIL because the statistical functions do not exist.

- [ ] **Step 3: Implement deterministic summary and Kruskal-Wallis tests**

```python
import pandas as pd
from scipy.stats import kruskal
from statsmodels.stats.multitest import multipletests


def describe_by_class(frame: pd.DataFrame, target: str) -> pd.DataFrame:
    features = sorted(name for name in frame.columns if name != target)
    records: list[dict[str, float | int | str]] = []
    for feature in features:
        for group, values in frame.groupby(target, observed=True)[feature]:
            records.append(
                {
                    "feature": feature,
                    target: int(group),
                    "n": int(values.count()),
                    "mean": float(values.mean()),
                    "std": float(values.std()),
                    "median": float(values.median()),
                    "q1": float(values.quantile(0.25)),
                    "q3": float(values.quantile(0.75)),
                }
            )
    return pd.DataFrame.from_records(records)


def univariate_kruskal(frame: pd.DataFrame, target: str) -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []
    group_count = frame[target].nunique()
    sample_count = len(frame)
    for feature in sorted(name for name in frame.columns if name != target):
        groups = [part[feature].to_numpy() for _, part in frame.groupby(target)]
        statistic, p_value = kruskal(*groups)
        epsilon_squared = max(
            0.0, min(1.0, (statistic - group_count + 1) / (sample_count - group_count))
        )
        rows.append(
            {
                "feature": feature,
                "statistic": statistic,
                "p_value": p_value,
                "effect_size_epsilon_squared": epsilon_squared,
            }
        )
    result = pd.DataFrame(rows)
    result["p_adjusted"] = multipletests(result["p_value"], method="fdr_bh")[1]
    return result
```

- [ ] **Step 4: Verify GREEN**

Run: `python -m pytest tests/test_statistics.py -v`

Expected: 2 tests PASS.

- [ ] **Step 5: Commit descriptive and univariate statistics**

```bash
git add src/ctg_analysis/statistics.py tests/test_statistics.py
git commit -m "feat: add CTG statistical summaries"
```

## Task 6: Multinomial Logistic Regression

**Files:**
- Modify: `src/ctg_analysis/statistics.py`
- Modify: `tests/test_statistics.py`

- [ ] **Step 1: Add a failing regression result test**

```python
import numpy as np
import pandas as pd

from ctg_analysis.statistics import calculate_vif, fit_multinomial_logit


def test_multinomial_logit_returns_coefficients_and_confidence_intervals() -> None:
    rng = np.random.default_rng(4)
    frame = pd.DataFrame(
        {
            "x1": np.r_[rng.normal(-2, 0.3, 30), rng.normal(0, 0.3, 30), rng.normal(2, 0.3, 30)],
            "x2": rng.normal(size=90),
            "NSP": np.repeat([1, 2, 3], 30),
        }
    )
    result = fit_multinomial_logit(frame, target="NSP")
    assert set(result.columns) >= {"outcome", "term", "coefficient", "odds_ratio", "ci_low", "ci_high", "p_value"}
    assert set(result["outcome"]) == {2, 3}


def test_calculate_vif_reports_each_predictor() -> None:
    frame = pd.DataFrame({"x1": range(10), "x2": np.arange(10) ** 2})
    result = calculate_vif(frame)
    assert set(result["feature"]) == {"x1", "x2"}
    assert (result["vif"] >= 1).all()
```

- [ ] **Step 2: Run the focused test and verify RED**

Run: `python -m pytest tests/test_statistics.py::test_multinomial_logit_returns_coefficients_and_confidence_intervals -v`

Expected: FAIL because `fit_multinomial_logit` is not defined.

- [ ] **Step 3: Implement multinomial regression with standardized predictors**

Add imports and function:

```python
import numpy as np
import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor


def calculate_vif(features: pd.DataFrame) -> pd.DataFrame:
    scaled = StandardScaler().fit_transform(features)
    return pd.DataFrame(
        {
            "feature": features.columns,
            "vif": [
                float(variance_inflation_factor(scaled, index))
                for index in range(features.shape[1])
            ],
        }
    ).sort_values(["vif", "feature"], ascending=[False, True]).reset_index(drop=True)


def fit_multinomial_logit(frame: pd.DataFrame, target: str) -> pd.DataFrame:
    X = frame.drop(columns=[target])
    y = frame[target].astype(int) - 1
    scaled = pd.DataFrame(StandardScaler().fit_transform(X), columns=X.columns, index=X.index)
    design = sm.add_constant(scaled, has_constant="add")
    fitted = sm.MNLogit(y, design).fit(method="newton", maxiter=200, disp=False)
    confidence = fitted.conf_int()
    rows: list[dict[str, float | int | str]] = []
    for outcome_index in fitted.params.columns:
        outcome = int(outcome_index) + 2
        for term in fitted.params.index:
            coefficient = float(fitted.params.loc[term, outcome_index])
            ci_low = float(confidence.loc[(outcome_index, term), "lower"])
            ci_high = float(confidence.loc[(outcome_index, term), "upper"])
            rows.append(
                {
                    "outcome": outcome,
                    "term": term,
                    "coefficient": coefficient,
                    "odds_ratio": float(np.exp(coefficient)),
                    "ci_low": float(np.exp(ci_low)),
                    "ci_high": float(np.exp(ci_high)),
                    "p_value": float(fitted.pvalues.loc[term, outcome_index]),
                }
            )
    return pd.DataFrame.from_records(rows)
```

During implementation, inspect the installed statsmodels `conf_int()` index and column names. If they differ, adapt only the extraction logic while preserving the returned schema asserted by the test.

- [ ] **Step 4: Verify all statistics tests GREEN**

Run: `python -m pytest tests/test_statistics.py -v`

Expected: 4 tests PASS without convergence warnings.

- [ ] **Step 5: Commit multinomial regression**

```bash
git add src/ctg_analysis/statistics.py tests/test_statistics.py
git commit -m "feat: add multinomial regression analysis"
```

## Task 7: Candidate Models and Cross-Validation

**Files:**
- Create: `src/ctg_analysis/modeling.py`
- Test: `tests/test_modeling.py`

- [ ] **Step 1: Write failing model registry and comparison tests**

```python
from sklearn.datasets import make_classification

from ctg_analysis.modeling import build_models, compare_models, compare_weighting_strategies


def test_build_models_contains_five_named_candidates() -> None:
    models = build_models(random_seed=9, class_weight="balanced")
    assert list(models) == ["logistic", "decision_tree", "random_forest", "svm", "gradient_boosting"]


def test_compare_models_returns_macro_f1_for_each_candidate() -> None:
    X, y = make_classification(
        n_samples=90,
        n_features=6,
        n_informative=4,
        n_classes=3,
        random_state=9,
    )
    models = build_models(random_seed=9, class_weight="balanced")
    result = compare_models(models, X, y, folds=3, random_seed=9)
    assert result["model"].tolist() == sorted(models)
    assert result["macro_f1_mean"].between(0, 1).all()


def test_weighting_comparison_labels_both_strategies() -> None:
    X, y = make_classification(
        n_samples=90,
        n_features=6,
        n_informative=4,
        n_classes=3,
        random_state=9,
    )
    result = compare_weighting_strategies(X, y, folds=3, random_seed=9)
    assert set(result["weighting"]) == {"unweighted", "balanced"}
```

- [ ] **Step 2: Run the tests and verify RED**

Run: `python -m pytest tests/test_modeling.py -v`

Expected: FAIL because `ctg_analysis.modeling` does not exist.

- [ ] **Step 3: Implement model factories and consistent validation**

```python
from collections.abc import Mapping

import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


def _scaled(model: object) -> Pipeline:
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()), ("model", model)])


def _tree(model: object) -> Pipeline:
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("model", model)])


def build_models(random_seed: int, class_weight: str | None) -> dict[str, Pipeline]:
    return {
        "logistic": _scaled(LogisticRegression(max_iter=3000, class_weight=class_weight, random_state=random_seed)),
        "decision_tree": _tree(DecisionTreeClassifier(max_depth=8, class_weight=class_weight, random_state=random_seed)),
        "random_forest": _tree(RandomForestClassifier(n_estimators=400, class_weight=class_weight, random_state=random_seed, n_jobs=-1)),
        "svm": _scaled(SVC(C=1.0, probability=True, class_weight=class_weight, random_state=random_seed)),
        "gradient_boosting": _tree(GradientBoostingClassifier(random_state=random_seed)),
    }


def compare_models(
    models: Mapping[str, Pipeline],
    X: object,
    y: object,
    folds: int,
    random_seed: int,
) -> pd.DataFrame:
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_seed)
    rows = []
    for name, model in models.items():
        scores = cross_validate(model, X, y, cv=cv, scoring={"macro_f1": "f1_macro", "balanced_accuracy": "balanced_accuracy"}, n_jobs=-1)
        rows.append(
            {
                "model": name,
                "macro_f1_mean": scores["test_macro_f1"].mean(),
                "macro_f1_std": scores["test_macro_f1"].std(),
                "balanced_accuracy_mean": scores["test_balanced_accuracy"].mean(),
            }
        )
    return pd.DataFrame(rows).sort_values("model").reset_index(drop=True)


def compare_weighting_strategies(
    X: object,
    y: object,
    folds: int,
    random_seed: int,
) -> pd.DataFrame:
    frames = []
    for label, class_weight in [("unweighted", None), ("balanced", "balanced")]:
        models = build_models(random_seed, class_weight)
        if class_weight == "balanced":
            models.pop("gradient_boosting")
        result = compare_models(
            models, X, y, folds, random_seed
        )
        result.insert(0, "weighting", label)
        frames.append(result)
    return pd.concat(frames, ignore_index=True)
```

- [ ] **Step 4: Verify GREEN**

Run: `python -m pytest tests/test_modeling.py -v`

Expected: 3 tests PASS.

- [ ] **Step 5: Commit model comparison**

```bash
git add src/ctg_analysis/modeling.py tests/test_modeling.py
git commit -m "feat: compare CTG classification models"
```

## Task 8: Final Test Evaluation and Model Selection

**Files:**
- Create: `src/ctg_analysis/evaluation.py`
- Test: `tests/test_evaluation.py`

- [ ] **Step 1: Write failing evaluation tests**

```python
import numpy as np

from ctg_analysis.evaluation import evaluate_predictions, select_best_model


def test_evaluate_predictions_uses_fixed_class_order() -> None:
    y_true = np.array([1, 1, 2, 2, 3, 3])
    y_pred = np.array([1, 2, 2, 2, 3, 1])
    result = evaluate_predictions(y_true, y_pred, labels=[1, 2, 3])
    assert result.confusion_matrix.shape == (3, 3)
    assert result.metrics["macro_f1"] > 0
    assert set(result.per_class["class"]) == {1, 2, 3}


def test_select_best_model_prioritizes_macro_f1_then_stability() -> None:
    rows = [
        {"model": "a", "macro_f1_mean": 0.80, "macro_f1_std": 0.05},
        {"model": "b", "macro_f1_mean": 0.80, "macro_f1_std": 0.02},
    ]
    assert select_best_model(rows) == "b"
```

- [ ] **Step 2: Run the tests and verify RED**

Run: `python -m pytest tests/test_evaluation.py -v`

Expected: FAIL because `ctg_analysis.evaluation` does not exist.

- [ ] **Step 3: Implement fixed-label evaluation**

```python
from dataclasses import dataclass
from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix, f1_score


@dataclass(frozen=True)
class EvaluationResult:
    metrics: dict[str, float]
    per_class: pd.DataFrame
    confusion_matrix: np.ndarray


def evaluate_predictions(y_true: object, y_pred: object, labels: Sequence[int]) -> EvaluationResult:
    report = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    per_class = pd.DataFrame(
        [
            {"class": label, **{key: float(value) for key, value in report[str(label)].items()}}
            for label in labels
        ]
    )
    metrics = {
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro")),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    return EvaluationResult(metrics, per_class, matrix)


def select_best_model(rows: Sequence[dict[str, object]]) -> str:
    ranked = sorted(rows, key=lambda row: (-float(row["macro_f1_mean"]), float(row["macro_f1_std"]), str(row["model"])))
    return str(ranked[0]["model"])
```

- [ ] **Step 4: Verify GREEN**

Run: `python -m pytest tests/test_evaluation.py -v`

Expected: 2 tests PASS.

- [ ] **Step 5: Commit evaluation**

```bash
git add src/ctg_analysis/evaluation.py tests/test_evaluation.py
git commit -m "feat: evaluate final CTG predictions"
```

## Task 8A: Probability Metrics and Model Explanation

**Files:**
- Modify: `src/ctg_analysis/evaluation.py`
- Create: `src/ctg_analysis/explain.py`
- Modify: `tests/test_evaluation.py`
- Create: `tests/test_explain.py`

- [ ] **Step 1: Write failing AUC and permutation importance tests**

Add to `tests/test_evaluation.py`:

```python
from ctg_analysis.evaluation import evaluate_probabilities


def test_evaluate_probabilities_returns_macro_ovr_auc() -> None:
    y_true = np.array([1, 2, 3, 1, 2, 3])
    probabilities = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8],
            [0.7, 0.2, 0.1],
            [0.2, 0.7, 0.1],
            [0.2, 0.1, 0.7],
        ]
    )
    assert evaluate_probabilities(y_true, probabilities, labels=[1, 2, 3]) == 1.0
```

Create `tests/test_explain.py`:

```python
import pandas as pd
from sklearn.linear_model import LogisticRegression

from ctg_analysis.explain import permutation_feature_importance


def test_permutation_importance_returns_each_feature() -> None:
    X = pd.DataFrame({"strong": [0, 0, 1, 1, 2, 2] * 5, "noise": [0, 1, 0, 1, 0, 1] * 5})
    y = pd.Series([1, 1, 2, 2, 3, 3] * 5)
    model = LogisticRegression(max_iter=1000).fit(X, y)
    result = permutation_feature_importance(model, X, y, random_seed=4)
    assert set(result["feature"]) == {"strong", "noise"}
    assert result.iloc[0]["importance_mean"] >= result.iloc[-1]["importance_mean"]
```

- [ ] **Step 2: Run focused tests and verify RED**

Run: `python -m pytest tests/test_evaluation.py::test_evaluate_probabilities_returns_macro_ovr_auc tests/test_explain.py -v`

Expected: FAIL because both new functions are undefined.

- [ ] **Step 3: Implement macro one-vs-rest AUC**

Add to `src/ctg_analysis/evaluation.py`:

```python
from sklearn.metrics import roc_auc_score


def evaluate_probabilities(y_true: object, probabilities: np.ndarray, labels: Sequence[int]) -> float:
    if probabilities.ndim != 2 or probabilities.shape[1] != len(labels):
        raise ValueError("probability columns must match the fixed class labels")
    return float(
        roc_auc_score(
            y_true,
            probabilities,
            labels=list(labels),
            multi_class="ovr",
            average="macro",
        )
    )
```

- [ ] **Step 4: Implement held-out permutation importance**

Create `src/ctg_analysis/explain.py`:

```python
import pandas as pd
from sklearn.inspection import permutation_importance


def permutation_feature_importance(
    fitted_model: object,
    X: pd.DataFrame,
    y: pd.Series,
    random_seed: int,
) -> pd.DataFrame:
    result = permutation_importance(
        fitted_model,
        X,
        y,
        scoring="f1_macro",
        n_repeats=20,
        random_state=random_seed,
        n_jobs=-1,
    )
    return (
        pd.DataFrame(
            {
                "feature": X.columns,
                "importance_mean": result.importances_mean,
                "importance_std": result.importances_std,
            }
        )
        .sort_values(["importance_mean", "feature"], ascending=[False, True])
        .reset_index(drop=True)
    )
```

Use permutation importance as the required model-agnostic explanation. Do not add SHAP to the base dependency set; add it only as a separately documented supplemental analysis after the required pipeline is stable, because SHAP compatibility changes more frequently than the core stack.

- [ ] **Step 5: Verify GREEN**

Run: `python -m pytest tests/test_evaluation.py tests/test_explain.py -v`

Expected: all tests PASS.

- [ ] **Step 6: Commit probability metrics and explanation**

```bash
git add src/ctg_analysis/evaluation.py src/ctg_analysis/explain.py tests/test_evaluation.py tests/test_explain.py
git commit -m "feat: explain CTG model predictions"
```

## Task 9: Result Export and Visualizations

**Files:**
- Create: `src/ctg_analysis/reporting.py`
- Test: `tests/test_reporting.py`

- [ ] **Step 1: Write failing export tests**

```python
from pathlib import Path

import numpy as np
import pandas as pd

from ctg_analysis.reporting import save_class_distribution, save_confusion_matrix, save_json, save_table


def test_save_table_writes_nonempty_csv(tmp_path: Path) -> None:
    path = save_table(pd.DataFrame({"model": ["logistic"], "macro_f1": [0.8]}), tmp_path / "models.csv")
    assert path.stat().st_size > 0


def test_save_confusion_matrix_writes_png(tmp_path: Path) -> None:
    path = save_confusion_matrix(np.eye(3, dtype=int), ["normal", "suspect", "pathologic"], tmp_path / "matrix.png")
    assert path.read_bytes().startswith(b"\x89PNG")


def test_save_json_writes_utf8_metadata(tmp_path: Path) -> None:
    path = save_json({"random_seed": 20260623, "dataset": "UCI 193"}, tmp_path / "run.json")
    assert '"random_seed": 20260623' in path.read_text(encoding="utf-8")


def test_save_class_distribution_writes_png(tmp_path: Path) -> None:
    path = save_class_distribution(pd.Series([1, 1, 2, 3], name="NSP"), tmp_path / "classes.png")
    assert path.read_bytes().startswith(b"\x89PNG")
```

- [ ] **Step 2: Run the tests and verify RED**

Run: `python -m pytest tests/test_reporting.py -v`

Expected: FAIL because `ctg_analysis.reporting` does not exist.

- [ ] **Step 3: Implement deterministic exports**

```python
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def save_table(frame: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def save_json(payload: dict[str, object], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def save_class_distribution(target: pd.Series, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    counts = target.value_counts().sort_index()
    figure, axis = plt.subplots(figsize=(6, 4))
    sns.barplot(x=counts.index.astype(str), y=counts.values, ax=axis, color="#4472C4")
    axis.set_xlabel("NSP class")
    axis.set_ylabel("Sample count")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)
    return path


def save_confusion_matrix(matrix: np.ndarray, class_names: list[str], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(6, 5))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=axis)
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("True class")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)
    return path
```

- [ ] **Step 4: Verify GREEN**

Run: `python -m pytest tests/test_reporting.py -v`

Expected: 4 tests PASS.

- [ ] **Step 5: Commit reporting helpers**

```bash
git add src/ctg_analysis/reporting.py tests/test_reporting.py
git commit -m "feat: export CTG analysis results"
```

## Task 10: End-to-End Analysis Pipeline

**Files:**
- Create: `src/ctg_analysis/pipeline.py`
- Test: `tests/test_pipeline.py`

- [ ] **Step 1: Write a failing end-to-end test with local fixture data**

```python
from pathlib import Path

import numpy as np
import pandas as pd

from ctg_analysis.pipeline import run_analysis


def test_run_analysis_creates_core_outputs(tmp_path: Path) -> None:
    rng = np.random.default_rng(12)
    frame = pd.DataFrame(
        {
            "LB": np.r_[rng.normal(120, 2, 30), rng.normal(135, 2, 30), rng.normal(150, 2, 30)],
            "AC": rng.uniform(0, 0.02, 90),
            "NSP": np.repeat([1, 2, 3], 30),
        }
    )
    result = run_analysis(frame, root=tmp_path, folds=3)
    assert result.best_model in {"logistic", "decision_tree", "random_forest", "svm", "gradient_boosting"}
    assert (tmp_path / "outputs" / "tables" / "model_comparison.csv").is_file()
    assert (tmp_path / "outputs" / "tables" / "permutation_importance.csv").is_file()
    assert (tmp_path / "outputs" / "figures" / "confusion_matrix.png").is_file()
    assert (tmp_path / "outputs" / "run_metadata.json").is_file()
```

- [ ] **Step 2: Run the test and verify RED**

Run: `python -m pytest tests/test_pipeline.py -v`

Expected: FAIL because `ctg_analysis.pipeline` does not exist.

- [ ] **Step 3: Implement pipeline orchestration**

```python
import argparse
from dataclasses import dataclass
from pathlib import Path
import platform

import joblib
import pandas as pd
import sklearn

from ctg_analysis.config import ProjectConfig
from ctg_analysis.data import fetch_ctg_dataset, load_raw_snapshot, save_raw_snapshot
from ctg_analysis.evaluation import evaluate_predictions, evaluate_probabilities
from ctg_analysis.explain import permutation_feature_importance
from ctg_analysis.modeling import build_models, compare_weighting_strategies
from ctg_analysis.preprocessing import stratified_split
from ctg_analysis.reporting import save_class_distribution, save_confusion_matrix, save_json, save_table
from ctg_analysis.statistics import calculate_vif, describe_by_class, fit_multinomial_logit, univariate_kruskal
from ctg_analysis.validation import validate_ctg_data


@dataclass(frozen=True)
class AnalysisResult:
    best_model: str
    macro_f1: float
    macro_auc_ovr: float


def run_analysis(frame: pd.DataFrame, root: Path, folds: int = 5) -> AnalysisResult:
    config = ProjectConfig(root=root)
    feature_names = [name for name in frame.columns if name != "NSP"]
    validate_ctg_data(frame, required_features=feature_names)
    save_class_distribution(frame["NSP"], config.figure_dir / "class_distribution.png")
    save_table(describe_by_class(frame, "NSP"), config.table_dir / "descriptive_by_class.csv")
    save_table(univariate_kruskal(frame, "NSP"), config.table_dir / "univariate_tests.csv")
    save_table(calculate_vif(frame.drop(columns=["NSP"])), config.table_dir / "vif.csv")
    save_table(fit_multinomial_logit(frame, "NSP"), config.table_dir / "multinomial_logit.csv")

    split = stratified_split(frame, "NSP", config.test_size, config.random_seed)
    comparison = compare_weighting_strategies(
        split.X_train, split.y_train, folds, config.random_seed
    )
    save_table(comparison, config.table_dir / "model_comparison.csv")
    best_row = comparison.sort_values(
        ["macro_f1_mean", "macro_f1_std", "model"],
        ascending=[False, True, True],
    ).iloc[0]
    best_name = str(best_row["model"])
    class_weight = None if best_row["weighting"] == "unweighted" else "balanced"
    models = build_models(config.random_seed, class_weight=class_weight)
    best_model = models[best_name].fit(split.X_train, split.y_train)
    predictions = best_model.predict(split.X_test)
    probabilities = best_model.predict_proba(split.X_test)
    evaluation = evaluate_predictions(split.y_test, predictions, labels=[1, 2, 3])
    macro_auc = evaluate_probabilities(split.y_test, probabilities, labels=[1, 2, 3])
    importance = permutation_feature_importance(
        best_model, split.X_test, split.y_test, config.random_seed
    )
    save_table(evaluation.per_class, config.table_dir / "test_per_class.csv")
    save_table(importance, config.table_dir / "permutation_importance.csv")
    save_confusion_matrix(evaluation.confusion_matrix, list(config.class_names.values()), config.figure_dir / "confusion_matrix.png")
    config.model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, config.model_dir / "best_model.joblib")
    save_json(
        {
            "dataset": "UCI Machine Learning Repository dataset 193",
            "random_seed": config.random_seed,
            "test_size": config.test_size,
            "cross_validation_folds": folds,
            "best_model": best_name,
            "weighting": str(best_row["weighting"]),
            "macro_f1": evaluation.metrics["macro_f1"],
            "macro_auc_ovr": macro_auc,
            "python_version": platform.python_version(),
            "scikit_learn_version": sklearn.__version__,
        },
        config.output_dir / "run_metadata.json",
    )
    return AnalysisResult(best_name, evaluation.metrics["macro_f1"], macro_auc)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the UCI CTG analysis")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    config = ProjectConfig(root=args.root)
    raw_path = config.raw_dir / "cardiotocography_uci_193.csv"
    if args.download:
        frame = fetch_ctg_dataset()
        save_raw_snapshot(frame, config.raw_dir)
    else:
        frame = load_raw_snapshot(raw_path)
    result = run_analysis(frame, root=args.root)
    print(
        f"best_model={result.best_model} macro_f1={result.macro_f1:.3f} "
        f"macro_auc_ovr={result.macro_auc_ovr:.3f}"
    )


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Verify the end-to-end test GREEN**

Run: `python -m pytest tests/test_pipeline.py -v`

Expected: PASS and core output files exist.

- [ ] **Step 5: Run the full test suite**

Run: `python -m pytest -v`

Expected: all tests PASS with no unhandled warnings.

- [ ] **Step 6: Commit the pipeline**

```bash
git add src/ctg_analysis/pipeline.py tests/test_pipeline.py
git commit -m "feat: run end-to-end CTG analysis"
```

## Task 11: Real Dataset Run and Result Sanity Checks

**Files:**
- Modify: `README.md`
- Create: `docs/data-quality-notes.md`
- Generated, ignored: `data/raw/cardiotocography_uci_193.csv`
- Generated, ignored: `outputs/`

- [ ] **Step 1: Download the official dataset**

Run: `ctg-analysis --download`

Expected: the command creates the raw CSV, validates three NSP classes, runs the analysis, and prints the selected model with Macro-F1.

- [ ] **Step 2: Inspect the generated quality facts**

Run:

```powershell
python -c "import pandas as pd; p='data/raw/cardiotocography_uci_193.csv'; d=pd.read_csv(p); print(d.shape); print(d['NSP'].value_counts().sort_index()); print(d.isna().sum().sum()); print(d.duplicated().sum())"
```

Expected: more than 100 rows, classes exactly `1, 2, 3`, and explicit counts for missing and duplicate rows. Record the observed values in `docs/data-quality-notes.md`; do not hard-code expected values before observing the official snapshot.

- [ ] **Step 3: Inspect statistical and model outputs**

Run:

```powershell
Get-ChildItem outputs\tables,outputs\figures,outputs\models -Recurse | Select-Object FullName,Length
Import-Csv outputs\tables\model_comparison.csv | Format-Table
Import-Csv outputs\tables\test_per_class.csv | Format-Table
```

Expected: all files are nonempty, all metrics are between 0 and 1, and every class appears in the per-class table.

- [ ] **Step 4: Add reproducibility instructions to README**

Document these commands exactly:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest -v
ctg-analysis --download
ctg-analysis
```

State that the second download attempt intentionally fails to protect the raw snapshot, and that later runs omit `--download`.

- [ ] **Step 5: Commit verified data notes and documentation**

```bash
git add README.md docs/data-quality-notes.md
git commit -m "docs: record CTG data quality and reproduction"
```

## Task 12: Course Report and AI Use Materials

**Files:**
- Create: `docs/report-outline.md`
- Create: `docs/ai-use-record.md`
- Create: `docs/submission-checklist.md`

- [ ] **Step 1: Create the report outline tied to generated artifacts**

Use these exact sections and evidence links in `docs/report-outline.md`:

```markdown
# 医学调查与数据分析报告书提纲

## 1 绪论
研究背景、研究现状、研究目的与意义、研究内容。

## 2 研究设计
数据来源、变量定义、数据质量、预处理方法和技术路线。

## 3 单因素分析
引用 `outputs/tables/descriptive_by_class.csv` 和 `outputs/tables/univariate_tests.csv`。

## 4 多因素分析
引用 `outputs/tables/multinomial_logit.csv`，报告优势比、95% 置信区间和局限性。

## 5 三分类预测模型
引用 `outputs/tables/model_comparison.csv`、`outputs/tables/test_per_class.csv` 和 `outputs/figures/confusion_matrix.png`。

## 6 讨论
比较统计与模型结果，结合真实临床文献，不作因果推断或临床诊断声明。

## 7 总结与展望
总结主要发现、数据限制、外部验证需求和后续工作。
```

- [ ] **Step 2: Create the AI use record template**

```markdown
# AI 使用记录

| 日期 | 工具 | 使用环节 | 输入内容概述 | 输出用途 | 人工核验方式 | 最终采用情况 |
|---|---|---|---|---|---|---|
| 2026-06-23 | Codex | 项目设计 | 课程指导书要求与选题 | 生成项目规范和实施计划 | 对照指导书、运行测试、核对数据来源 | 待逐项记录 |

AI 不直接替代数据分析执行、结果核验、文献阅读或最终报告署名责任。
```

- [ ] **Step 3: Create the submission checklist**

Include checkboxes for the 3000 to 5000 Chinese-character report, AI use table, source code, raw data source, processed outputs, duplicate-check screenshot below 20%, PPT, group member division, and final reproducibility run.

- [ ] **Step 4: Check documentation for unsupported claims**

Run: `rg -n "因果|诊断|临床应用|显著提高|证明" README.md docs`

Expected: every match is either a boundary statement or supported by observed output and cited evidence. Rewrite any unsupported claim.

- [ ] **Step 5: Commit course materials**

```bash
git add docs/report-outline.md docs/ai-use-record.md docs/submission-checklist.md
git commit -m "docs: add CTG course deliverable templates"
```

## Task 13: Final Verification and Publish

**Files:**
- Modify only files required by failures found below.

- [ ] **Step 1: Run all automated tests**

Run: `python -m pytest -v`

Expected: all tests PASS.

- [ ] **Step 2: Run the analysis from the saved raw snapshot**

Run: `ctg-analysis`

Expected: command exits with code 0, prints the selected model and Macro-F1, and regenerates all core outputs.

- [ ] **Step 3: Verify repository hygiene**

Run: `git status --short --ignored`

Expected: source and documentation changes are tracked; `.venv/`, `data/raw/`, `data/processed/`, and `outputs/` are ignored; no secrets, tokens, or temporary files are staged.

- [ ] **Step 4: Verify the final diff**

Run: `git diff --check HEAD~1..HEAD`

Expected: no whitespace errors.

- [ ] **Step 5: Push the verified commits**

```bash
git push origin main
```

Expected: local `main` and `origin/main` point to the same commit.
