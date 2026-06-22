from pathlib import Path

from ctg_analysis.config import FEATURE_COLUMNS
from ctg_analysis.data import download_dataset, load_ctg_excel


ROOT = Path(__file__).resolve().parents[1]


def test_load_official_ctg_excel() -> None:
    frame = load_ctg_excel(ROOT / "data" / "raw" / "uci_193" / "CTG.xls")

    assert frame.shape == (2126, 22)
    assert frame.columns.tolist() == FEATURE_COLUMNS + ["NSP"]
    assert sorted(frame["NSP"].unique().tolist()) == [1, 2, 3]


def test_download_returns_existing_source_without_overwriting() -> None:
    source = download_dataset(ROOT / "data" / "raw")

    assert source == ROOT / "data" / "raw" / "uci_193" / "CTG.xls"
    assert source.stat().st_size > 0

