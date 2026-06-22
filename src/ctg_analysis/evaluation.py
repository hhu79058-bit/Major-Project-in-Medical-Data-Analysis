from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


@dataclass(frozen=True)
class EvaluationResult:
    metrics: dict[str, float]
    per_class: pd.DataFrame
    confusion: np.ndarray


def evaluate_model(model: object, X_test: pd.DataFrame, y_test: pd.Series) -> EvaluationResult:
    labels = [1, 2, 3]
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)
    report = classification_report(
        y_test,
        predictions,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    per_class = pd.DataFrame(
        [
            {"class": label, **{key: float(value) for key, value in report[str(label)].items()}}
            for label in labels
        ]
    )
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, predictions)),
        "macro_f1": float(f1_score(y_test, predictions, average="macro")),
        "macro_auc_ovr": float(
            roc_auc_score(y_test, probabilities, labels=labels, multi_class="ovr", average="macro")
        ),
    }
    return EvaluationResult(metrics, per_class, confusion_matrix(y_test, predictions, labels=labels))


def permutation_feature_importance(
    model: object,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    random_seed: int,
) -> pd.DataFrame:
    result = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="f1_macro",
        n_repeats=20,
        random_state=random_seed,
        n_jobs=-1,
    )
    return (
        pd.DataFrame(
            {
                "feature": X_test.columns,
                "importance_mean": result.importances_mean,
                "importance_std": result.importances_std,
            }
        )
        .sort_values(["importance_mean", "feature"], ascending=[False, True])
        .reset_index(drop=True)
    )

