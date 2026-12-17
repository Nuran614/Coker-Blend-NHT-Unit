from pathlib import Path

from src.figure_pipeline import FIGURE_KEYS
from src.report import FIGURES, _numbers

ROOT = Path(__file__).resolve().parents[1]


def test_report_figures_match_pipeline_keys():
    assert {key for key, *_ in FIGURES} == set(FIGURE_KEYS)


def test_report_numbers_read_every_table():
    numbers = _numbers(ROOT / "reports_methodology")
    for start in ("Lowest holdout R2", "Holdout error", "Joint coverage", "HYSYS check, MICL", "HYSYS check, C-MICL",
                  "Largest coker share meeting all limits in HYSYS"):
        assert any(k.startswith(start) for k in numbers), start
