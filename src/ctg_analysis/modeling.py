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
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", model),
        ]
    )


def _tree(model: object) -> Pipeline:
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("model", model)])


def build_models(random_seed: int, class_weight: str | None) -> dict[str, Pipeline]:
    return {
        "logistic_regression": _scaled(
            LogisticRegression(max_iter=3000, class_weight=class_weight, random_state=random_seed)
        ),
        "decision_tree": _tree(
            DecisionTreeClassifier(max_depth=8, min_samples_leaf=5, class_weight=class_weight, random_state=random_seed)
        ),
        "random_forest": _tree(
            RandomForestClassifier(
                n_estimators=400,
                min_samples_leaf=2,
                class_weight=class_weight,
                random_state=random_seed,
                n_jobs=-1,
            )
        ),
        "svm": _scaled(
            SVC(C=1.0, probability=True, class_weight=class_weight, random_state=random_seed)
        ),
        "gradient_boosting": _tree(GradientBoostingClassifier(random_state=random_seed)),
    }


def compare_models(
    models: Mapping[str, Pipeline],
    X: pd.DataFrame,
    y: pd.Series,
    folds: int,
    random_seed: int,
    weighting: str,
) -> pd.DataFrame:
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_seed)
    rows = []
    for name, model in models.items():
        scores = cross_validate(
            model,
            X,
            y,
            cv=cv,
            scoring={
                "macro_f1": "f1_macro",
                "balanced_accuracy": "balanced_accuracy",
                "accuracy": "accuracy",
            },
            n_jobs=-1,
        )
        rows.append(
            {
                "model": name,
                "weighting": weighting,
                "macro_f1_mean": float(scores["test_macro_f1"].mean()),
                "macro_f1_std": float(scores["test_macro_f1"].std()),
                "balanced_accuracy_mean": float(scores["test_balanced_accuracy"].mean()),
                "accuracy_mean": float(scores["test_accuracy"].mean()),
            }
        )
    return pd.DataFrame(rows)


def compare_weighting_strategies(
    X: pd.DataFrame,
    y: pd.Series,
    folds: int,
    random_seed: int,
) -> pd.DataFrame:
    unweighted = compare_models(
        build_models(random_seed, None), X, y, folds, random_seed, "unweighted"
    )
    balanced_models = build_models(random_seed, "balanced")
    balanced_models.pop("gradient_boosting")
    balanced = compare_models(
        balanced_models, X, y, folds, random_seed, "balanced"
    )
    return (
        pd.concat([unweighted, balanced], ignore_index=True)
        .sort_values(["macro_f1_mean", "macro_f1_std"], ascending=[False, True])
        .reset_index(drop=True)
    )

