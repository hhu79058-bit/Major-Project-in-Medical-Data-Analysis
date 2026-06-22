import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import GradientBoostingClassifier

from ctg_analysis.evaluation import evaluate_model, permutation_feature_importance


def test_evaluation_and_importance_use_fixed_three_class_output() -> None:
    X, y = make_classification(
        n_samples=150,
        n_features=6,
        n_informative=5,
        n_redundant=0,
        n_classes=3,
        random_state=5,
    )
    X = pd.DataFrame(X, columns=[f"x{index}" for index in range(6)])
    y = pd.Series(y + 1)
    model = GradientBoostingClassifier(random_state=5).fit(X, y)

    evaluation = evaluate_model(model, X, y)
    importance = permutation_feature_importance(model, X, y, random_seed=5)

    assert evaluation.confusion.shape == (3, 3)
    assert set(evaluation.per_class["class"]) == {1, 2, 3}
    assert all(0 <= value <= 1 for value in evaluation.metrics.values())
    assert set(importance["feature"]) == set(X.columns)

