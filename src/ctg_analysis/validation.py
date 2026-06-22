import pandas as pd

from .config import FEATURE_COLUMNS


def validate_dataset(frame: pd.DataFrame) -> dict[str, object]:
    expected = set(FEATURE_COLUMNS + ["NSP"])
    missing_columns = sorted(expected - set(frame.columns))
    if missing_columns:
        raise ValueError(f"缺少必要字段: {missing_columns}")
    if len(frame) < 100:
        raise ValueError(f"有效样本不足 100 条，当前为 {len(frame)} 条")
    classes = sorted(frame["NSP"].dropna().unique().astype(int).tolist())
    if classes != [1, 2, 3]:
        raise ValueError(f"NSP 类别异常: {classes}")
    missing_values = int(frame[FEATURE_COLUMNS + ["NSP"]].isna().sum().sum())
    class_counts = {
        int(label): int(count)
        for label, count in frame["NSP"].value_counts().sort_index().items()
    }
    return {
        "samples": int(len(frame)),
        "features": len(FEATURE_COLUMNS),
        "missing_values": missing_values,
        "duplicate_rows": int(frame.duplicated().sum()),
        "class_counts": class_counts,
    }

