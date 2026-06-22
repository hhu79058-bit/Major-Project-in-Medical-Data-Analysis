from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import pandas as pd

from .config import FEATURE_COLUMNS


UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/193/cardiotocography.zip"


def download_dataset(raw_dir: Path) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    archive = raw_dir / "cardiotocography.zip"
    extract_dir = raw_dir / "uci_193"
    source = extract_dir / "CTG.xls"
    if source.exists():
        return source
    urlretrieve(UCI_ZIP_URL, archive)
    extract_dir.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as bundle:
        bundle.extractall(extract_dir)
    if not source.exists():
        raise FileNotFoundError("UCI archive did not contain CTG.xls")
    return source


def load_ctg_excel(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"找不到原始数据文件: {path}")
    frame = pd.read_excel(
        path,
        sheet_name="Data",
        header=1,
        usecols="K:AE,AT",
        engine="xlrd",
    )
    frame.columns = FEATURE_COLUMNS + ["NSP"]
    frame = frame[FEATURE_COLUMNS + ["NSP"]].dropna(how="all")
    frame = frame.dropna(subset=["NSP"]).copy()
    frame[FEATURE_COLUMNS] = frame[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    frame["NSP"] = pd.to_numeric(frame["NSP"], errors="raise").astype(int)
    return frame.reset_index(drop=True)
