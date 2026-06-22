import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import kruskal
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor


def descriptive_by_class(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    for feature in features:
        for label, values in frame.groupby("NSP")[feature]:
            rows.append(
                {
                    "feature": feature,
                    "NSP": int(label),
                    "n": int(values.count()),
                    "mean": float(values.mean()),
                    "std": float(values.std()),
                    "median": float(values.median()),
                    "q1": float(values.quantile(0.25)),
                    "q3": float(values.quantile(0.75)),
                }
            )
    return pd.DataFrame(rows)


def univariate_tests(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    rows = []
    group_count = frame["NSP"].nunique()
    sample_count = len(frame)
    for feature in features:
        groups = [part[feature].dropna().to_numpy() for _, part in frame.groupby("NSP")]
        statistic, p_value = kruskal(*groups)
        effect_size = max(
            0.0,
            min(1.0, (float(statistic) - group_count + 1) / (sample_count - group_count)),
        )
        rows.append(
            {
                "feature": feature,
                "statistic": float(statistic),
                "p_value": float(p_value),
                "effect_size_epsilon_squared": effect_size,
            }
        )
    result = pd.DataFrame(rows)
    result["p_adjusted_fdr"] = multipletests(result["p_value"], method="fdr_bh")[1]
    return result.sort_values(["p_adjusted_fdr", "effect_size_epsilon_squared"], ascending=[True, False])


def calculate_vif(frame: pd.DataFrame) -> pd.DataFrame:
    non_constant = frame.loc[:, frame.nunique() > 1]
    scaled = StandardScaler().fit_transform(non_constant)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        values = [
            float(variance_inflation_factor(scaled, index))
            for index in range(scaled.shape[1])
        ]
    return (
        pd.DataFrame({"feature": non_constant.columns, "vif": values})
        .sort_values(["vif", "feature"], ascending=[False, True])
        .reset_index(drop=True)
    )


def select_regression_features(
    frame: pd.DataFrame,
    candidate_features: list[str],
    max_features: int = 10,
) -> list[str]:
    ranked = univariate_tests(frame, candidate_features)["feature"].tolist()
    selected: list[str] = []
    for feature in ranked:
        if any(abs(frame[feature].corr(frame[existing])) >= 0.90 for existing in selected):
            continue
        selected.append(feature)
        if len(selected) == max_features:
            break
    while len(selected) > 2:
        vif = calculate_vif(frame[selected])
        if float(vif.iloc[0]["vif"]) <= 10.0:
            break
        selected.remove(str(vif.iloc[0]["feature"]))
    return selected


def fit_multinomial_logit(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    X = frame[features].copy()
    scaled = pd.DataFrame(
        StandardScaler().fit_transform(X),
        columns=features,
        index=X.index,
    )
    design = sm.add_constant(scaled, has_constant="add")
    target = frame["NSP"].astype(int) - 1
    model = sm.MNLogit(target, design)
    fitted = model.fit(method="bfgs", maxiter=500, disp=False)
    confidence = fitted.conf_int()
    rows: list[dict[str, float | int | str]] = []
    for outcome_index in fitted.params.columns:
        outcome = int(outcome_index) + 2
        confidence_outcome = str(int(outcome_index) + 1)
        for term in fitted.params.index:
            coefficient = float(fitted.params.loc[term, outcome_index])
            lower = float(confidence.loc[(confidence_outcome, term), "lower"])
            upper = float(confidence.loc[(confidence_outcome, term), "upper"])
            rows.append(
                {
                    "outcome_vs_normal": outcome,
                    "term": term,
                    "coefficient": coefficient,
                    "odds_ratio": float(np.exp(coefficient)),
                    "ci_low": float(np.exp(lower)),
                    "ci_high": float(np.exp(upper)),
                    "p_value": float(fitted.pvalues.loc[term, outcome_index]),
                }
            )
    return pd.DataFrame(rows)
