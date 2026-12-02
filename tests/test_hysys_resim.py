"""Offline checks of the HYSYS re-simulation (HYSYS_RESIM.py) and of its conversion
(analysis/hysys_validation_results.py), with the fake case of tests/test_wincom.py.

Run: ``python -m pytest tests/test_hysys_resim.py -q``.
"""

from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from test_wincom import CHARGE, FakeHysys  # noqa: E402

import HYSYS_RESIM  # noqa: E402
from WINCOM import ProcessConstants  # noqa: E402

FIELDS = ["point_id", "point_kind", "coker_percent", "region_delta", "h2_hc_ratio_sm3_m3", "inlet_temp_c",
          "reactor_pressure_kpa", "h2_flow_kgmole_h", "recycle_h2_purity", "e_real_kw_surrogate"]


class FakeWithLoop(FakeHysys):
    """The fake case plus the recycle-block hydrogen cells the cutter correction reads."""

    def execute_simulation(self, coker_flow_m3_h, tail_split=None, **kw):
        raw, ok = super().execute_simulation(coker_flow_m3_h, tail_split=tail_split, **kw)
        # All hydrogen that leaves the tee towards the compressor enters the recycle block: no cutter loss.
        to_block = raw["separator_gas_molar_flow_kgmole_h"] * raw["purge_h2_kgmole_h"] / raw["purge_gas_kgmole_h"] \
            - raw["purge_h2_kgmole_h"]
        raw.update(rcy_inlet_h2_kgmole_h=to_block, rcy_outlet_h2_kgmole_h=to_block)
        return raw, ok


def write_points(path: Path, rows: list[tuple]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(FIELDS)
        for w, ratio, purity in rows:
            v = 160.0 / (1 - w / 100)
            writer.writerow([f"min_energy_ReLU_MICL_{w}", "min_energy", float(w), "", ratio, 295.0, 3200.0,
                             ratio * v / 23.64434, purity, 2.0e4])


def test_every_point_is_solved_at_its_purity_and_a_rerun_resumes(tmp_path):
    points, out = tmp_path / "points.csv", tmp_path / "raw.csv"
    write_points(points, [(5, 120.0, 0.70), (12, 150.0, 0.78), (19, 200.0, 0.85)])
    fake = FakeWithLoop(CHARGE, ProcessConstants())
    HYSYS_RESIM.run(fake, points, out, retry_pause_sec=0.0)
    rows = list(csv.DictReader(out.open()))
    assert [r["point_id"] for r in rows] == [f"min_energy_ReLU_MICL_{w}" for w in (5, 12, 19)]
    assert all(r["accepted"] == "True" for r in rows), [r["reasons"] for r in rows]
    for r in rows:
        assert abs(float(r["recycle_h2_purity_tee"]) - float(r["requested_purity"])) <= HYSYS_RESIM.PURITY_TOLERANCE
        # The flow written is the optimum's flow, recovered from its H2/HC ratio.
        assert float(r["hydrogen_feed_molar_flow_kgmole_h"]) == pytest.approx(float(r["requested_h2_flow_kgmole_h"]))
    assert (tmp_path / "raw_provenance.json").exists()
    solves = len(fake.blends)
    HYSYS_RESIM.run(fake, points, out, retry_pause_sec=0.0)
    assert len(fake.blends) == solves and len(list(csv.DictReader(out.open()))) == 3


def test_a_fractional_blend_is_refused(tmp_path):
    points = tmp_path / "points.csv"
    write_points(points, [(5, 120.0, 0.70)])
    text = points.read_text().replace(",5.0,", ",5.5,")
    points.write_text(text)
    with pytest.raises(RuntimeError, match="whole-number blends"):
        HYSYS_RESIM.read_points(points)


def test_conversion_gives_the_columns_the_figures_read(tmp_path):
    points, out = tmp_path / "points.csv", tmp_path / "raw.csv"
    write_points(points, [(5, 120.0, 0.70), (19, 200.0, 0.85)])
    HYSYS_RESIM.run(FakeWithLoop(CHARGE, ProcessConstants()), points, out, retry_pause_sec=0.0)
    spec = importlib.util.spec_from_file_location("hvr", ROOT / "analysis" / "hysys_validation_results.py")
    hvr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hvr)
    from src.config import ProcessConfig
    from src.optimization import hydrogen_energy_kw
    config = ProcessConfig()
    result = hvr.convert(pd.read_csv(out), config)
    assert list(result.point_id) == ["min_energy_ReLU_MICL_5", "min_energy_ReLU_MICL_19"]
    for col in ("product_sulfur_ppm", "product_nitrogen_ppm", "e_total_kw", "e_real_kw", "catalyst_life_years"):
        assert f"hysys_{col}" in result.columns and result[f"hysys_{col}"].notna().all()
    expected = result.hysys_e_total_kw + hydrogen_energy_kw(result.hysys_make_up_h2_kmol_h,
                                                            result.hysys_hydrogen_loss_kmol_h, config)
    assert result.hysys_e_real_kw.to_numpy() == pytest.approx(expected.to_numpy())
