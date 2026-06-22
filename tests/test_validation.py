import pandas as pd
import pytest

from ctg_analysis.config import FEATURE_COLUMNS
from ctg_analysis.validation import validate_dataset


def make_frame() -> pd.DataFrame:
    rows = 120
    frame = pd.DataFrame({name: range(rows) for name in FEATURE_COLUMNS})
    frame["NSP"] = [1, 2, 3] * 40
    return frame


def test_validate_dataset_reports_quality() -> None:
    report = validate_dataset(make_frame())

    assert report["samples"] == 120
    assert report["features"] == 21
    assert report["class_counts"] == {1: 40, 2: 40, 3: 40}


def test_validate_dataset_rejects_unknown_class() -> None:
    frame = make_frame()
    frame.loc[0, "NSP"] = 4

    with pytest.raises(ValueError, match="NSP 类别异常"):
        validate_dataset(frame)

