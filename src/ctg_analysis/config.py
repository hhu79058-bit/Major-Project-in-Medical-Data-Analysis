from dataclasses import dataclass, field
from pathlib import Path


FEATURE_COLUMNS = [
    "LB", "AC", "FM", "UC", "DL", "DS", "DP", "ASTV", "MSTV", "ALTV",
    "MLTV", "Width", "Min", "Max", "Nmax", "Nzeros", "Mode", "Mean",
    "Median", "Variance", "Tendency",
]

CLASS_NAMES = {1: "正常", 2: "可疑", 3: "病理"}


@dataclass(frozen=True)
class ProjectConfig:
    root: Path = field(default_factory=Path.cwd)
    random_seed: int = 20260623
    test_size: float = 0.20

    @property
    def raw_dir(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def source_file(self) -> Path:
        return self.raw_dir / "uci_193" / "CTG.xls"

    @property
    def output_dir(self) -> Path:
        return self.root / "outputs"

    @property
    def table_dir(self) -> Path:
        return self.output_dir / "tables"

    @property
    def figure_dir(self) -> Path:
        return self.output_dir / "figures"

    @property
    def model_dir(self) -> Path:
        return self.output_dir / "models"

    def create_output_dirs(self) -> None:
        for path in (self.table_dir, self.figure_dir, self.model_dir):
            path.mkdir(parents=True, exist_ok=True)

