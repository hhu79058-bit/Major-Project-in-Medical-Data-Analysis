from sklearn.datasets import make_classification

from ctg_analysis.modeling import compare_weighting_strategies


def test_compare_weighting_strategies_returns_ranked_candidates() -> None:
    X, y = make_classification(
        n_samples=120,
        n_features=8,
        n_informative=6,
        n_redundant=0,
        n_classes=3,
        random_state=11,
    )
    result = compare_weighting_strategies(X, y, folds=3, random_seed=11)

    assert len(result) == 9
    assert set(result["weighting"]) == {"unweighted", "balanced"}
    assert result["macro_f1_mean"].between(0, 1).all()
    assert result["macro_f1_mean"].is_monotonic_decreasing

