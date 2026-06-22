from pathlib import Path
from shutil import copy2

from ctg_analysis.config import ProjectConfig
from ctg_analysis.pipeline import run_analysis


ROOT = Path(__file__).resolve().parents[1]


def test_full_pipeline_reproduces_core_results(tmp_path: Path) -> None:
    source_dir = tmp_path / "data" / "raw" / "uci_193"
    source_dir.mkdir(parents=True)
    copy2(ROOT / "data" / "raw" / "uci_193" / "CTG.xls", source_dir / "CTG.xls")

    metadata = run_analysis(ProjectConfig(root=tmp_path))

    assert metadata["quality"]["samples"] == 2126
    assert metadata["best_model"] == "gradient_boosting"
    assert metadata["test_metrics"]["macro_f1"] > 0.90
    assert (tmp_path / "outputs" / "analysis_summary.md").is_file()
    assert (tmp_path / "outputs" / "figures" / "confusion_matrix.png").is_file()
