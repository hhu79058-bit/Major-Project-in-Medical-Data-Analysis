from pathlib import Path

import numpy as np
import pandas as pd

from ctg_analysis.config import FEATURE_COLUMNS
from ctg_analysis.data import load_ctg_excel
from ctg_analysis.statistics import (
    descriptive_by_class,
    fit_multinomial_logit,
    select_regression_features,
    univariate_tests,
)


ROOT = Path(__file__).resolve().parents[1]


def test_descriptive_and_univariate_outputs_have_required_fields() -> None:
    frame = pd.DataFrame(
        {
            "x1": np.r_[np.arange(10), np.arange(10) + 10, np.arange(10) + 20],
            "x2": np.tile(np.arange(10), 3),
            "NSP": np.repeat([1, 2, 3], 10),
        }
    )

    descriptive = descriptive_by_class(frame, ["x1", "x2"])
    tests = univariate_tests(frame, ["x1", "x2"])

    assert len(descriptive) == 6
    assert {"median", "q1", "q3"}.issubset(descriptive.columns)
    assert tests["p_adjusted_fdr"].between(0, 1).all()
    assert tests["effect_size_epsilon_squared"].between(0, 1).all()


def test_real_multinomial_regression_has_interpretable_output() -> None:
    frame = load_ctg_excel(ROOT / "data" / "raw" / "uci_193" / "CTG.xls")
    features = select_regression_features(frame, FEATURE_COLUMNS)
    result = fit_multinomial_logit(frame, features)

    assert set(features) == {"DP", "ASTV", "ALTV", "AC", "MSTV", "Mode", "LB", "Variance", "UC"}
    assert set(result["outcome_vs_normal"]) == {2, 3}
    assert {"odds_ratio", "ci_low", "ci_high", "p_value"}.issubset(result.columns)

