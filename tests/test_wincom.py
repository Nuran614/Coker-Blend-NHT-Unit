"""Offline checks of the HYSYS data harvester (WINCOM.py), run without HYSYS.

A fake controller stands in for the COM interface, so the gates, the pre-flight check, the design and the resume
fingerprint are tested on the machine that writes the code rather than discovered on the one that runs the campaign.

Run: ``python -m pytest tests/test_wincom.py -q``.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from WINCOM import (
    DatasetAuditor,
    DatasetGenerator,
    FlowsheetTags,
    HysysDirectController,
    ProcessConstants,
    SamplingConfig,
)

CHARGE = {"sr_naphtha_nitrogen_ppm": 120.0, "sr_naphtha_sulfur_ppm": 240.0, "sr_naphtha_std_density_kg_m3": 735.0,
          "coker_naphtha_nitrogen_ppm": 300.0, "coker_naphtha_sulfur_ppm": 1300.0,
          "coker_naphtha_std_density_kg_m3": 760.0}


def healthy_raw(blend: float = 20.0) -> dict:
    """One reading that passes every gate: make-up 500 x 0.99 = 495, losses 440 + 0.002 + 20, consumption 34.998."""
    return {
        "outlet_temp_c": 320.0, "outlet_pressure_kpa": 2950.0, "q_coker_kw": 20.0, "q_sr_kw": 100.0,
        "q_wash_water_kw": 5.0, "qc1_kw": 300.0, "ac100_duty_kw": 15000.0, "ac100_duty_kj_h": 5.4e7, "fh100_duty_kw": 3000.0,
        "fuel_gas_mass_flow_kg_h": 300.0, "fuel_gas_std_flow_sm3_h": 400.0, "fuel_gas_mass_lhv_kj_kg": 47599.0,
        "make_up_compressor_power_kw": 50.0, "make_up_cooler_duty_kw": 20.0,
        "make_up_h2_molar_flow_kgmole_h": 500.0, "recycle_gas_molar_flow_kgmole_h": 1500.0,
        "separator_gas_molar_flow_kgmole_h": 2000.0, "sour_water_h2_molar_flow_kgmole_h": 0.002,
        "naphtha_h2_molar_flow_kgmole_h": 20.0, "duty_signs_ok": True, "mass_in_kg_h": 1.0e5,
        "mass_out_kg_h": 1.0e5, "feed_sulfur_ppm": 400.0, "product_sulfur_ppm": 1.0, "feed_nitrogen_ppm": 150.0,
        "product_nitrogen_ppm": 1.0, "feed_basic_nitrogen_ppm": 140.0, "product_basic_nitrogen_ppm": 0.9,
        "reactor_inlet_olefin_wt_pct": 8.0, "reactor_effluent_olefin_wt_pct": 0.001, "feed_octane": 61.0, "product_octane": 60.0,
        "y_h2_in": 0.85, "y_h2_out": 0.80, "y_h2s_out": 0.01, "y_h2_rec": 0.88, "h2_hc_ratio_calc": 138.0,
        "lhsv_calc": 4.5,
        "fresh_feed_sulfur_ppm": 240.0 + blend * 10.0, "fresh_feed_nitrogen_ppm": 120.0 + blend * 2.0,
        "fresh_feed_basic_nitrogen_ppm": 100.0, "fresh_feed_olefin_vol_pct": blend * 0.4,
        "fresh_feed_octane": 61.0, "fresh_feed_std_density_kg_m3": 740.0,
        "liquid_product_sulfur_ppm": 0.8, "liquid_product_nitrogen_ppm": 0.6,
        "liquid_product_basic_nitrogen_ppm": 0.5, "liquid_product_olefin_vol_pct": 0.001,
        "liquid_product_octane": 60.0,
        "make_up_h2_mole_fraction": 0.99, "reactor_inlet_h2_kgmole_h": 1300.0, "reactor_outlet_h2_kgmole_h": 1265.0,
        "purge_h2_kgmole_h": 440.0, "purge_gas_kgmole_h": 500.0, "reactor_inlet_pressure_kpa": 2977.0,
        "liquid_product_std_density_kg_m3": 705.0, "liquid_product_std_volume_flow_m3_h": 195.0,
    }


class FakeHysys:
    """Answers the two calls the generator makes; every solve returns ``healthy_raw`` for the blend asked."""

    def __init__(self, charge: dict, constants: ProcessConstants):
        self.charge = charge
        self.constants = constants
        self.blends: list[float] = []
        self.case = None
        self.app = None

    def read_cells(self, cells):
        return {name: self.charge.get(name) for name in cells}

    def reset_solver(self):
        return True

    def execute_simulation(self, coker_flow_m3_h, tail_split=None, **_):
        sr = self.constants.sr_flow_baseline_m3_h
        blend = 100.0 * coker_flow_m3_h / (sr + coker_flow_m3_h)
        self.blends.append(round(blend, 6))
        raw = healthy_raw(blend)
        if tail_split is not None:
            # Purity odds 25 (split + 0.02), the slope seen in the HYSYS log; make-up replaces consumption 35, purge and
            # losses 20.002.
            purge = tail_split * 1000.0
            odds = 25.0 * (tail_split + 0.02)
            purity = odds / (1.0 + odds)
            raw.update(purge_h2_kgmole_h=purge, purge_gas_kgmole_h=purge / purity, y_h2_rec=purity,
                       separator_gas_molar_flow_kgmole_h=1000.0 / purity,
                       make_up_h2_molar_flow_kgmole_h=(34.998 + purge + 20.002) / 0.99)
        return raw, True


def make_generator(tmp_path: Path, **overrides) -> DatasetGenerator:
    config = replace(SamplingConfig(num_samples=62, output_path=tmp_path / "corpus.csv", retry_pause_sec=0.0),
                     **overrides)
    return DatasetGenerator(FlowsheetTags(), ProcessConstants(), config)


def test_fan_coefficient_is_the_couper_three_row_example():
    # 60 HP for 20 MBtu/h (Couper 2012, Example 8.9): 3 x 0.7456999 kW per 1.055056e6 kJ/h.
    k = ProcessConstants().air_cooler_fan_kw_per_kj_h
    assert k == pytest.approx(2.1204e-6, rel=1e-4)
    assert k * 3600.0 == pytest.approx(0.007633, rel=1e-3)      # kW of fan per kW of duty


def test_healthy_reading_is_accepted_and_reports_the_reactor_consumption():
    auditor = DatasetAuditor(ProcessConstants(), require_extended=True)
    inputs = auditor.calculate_inputs(20, 138.0, 295.0, 3000.0, 0.85)
    record = auditor.evaluate_record(1, inputs, healthy_raw(), True)
    assert record.thermodynamic_validity_status, auditor.last_reasons
    assert record.reactor_h2_consumption_kgmole_h == pytest.approx(35.0)
    assert record.hydrogen_balance_error_fraction == pytest.approx(abs(34.998 - 35.0) / 1300.0, abs=1e-6)


def test_open_hydrogen_loop_is_recorded_not_rejected():
    # No source gives a tolerance for the loop hydrogen balance, so it is recorded and never gates a run.
    auditor = DatasetAuditor(ProcessConstants(), require_extended=True)
    raw = healthy_raw()
    raw["reactor_outlet_h2_kgmole_h"] = 1290.0
    record = auditor.evaluate_record(1, auditor.calculate_inputs(20, 138.0, 295.0, 3000.0, 0.85), raw, True)
    assert record.thermodynamic_validity_status
    assert record.hydrogen_balance_error_fraction > 1e-2


def test_purge_hydrogen_is_read_and_bed_pressure_drop_uses_the_reactor_inlet():
    auditor = DatasetAuditor(ProcessConstants(), require_extended=True)
    record = auditor.evaluate_record(1, auditor.calculate_inputs(20, 138.0, 295.0, 3000.0, 0.85), healthy_raw(), True)
    assert record.purge_h2_molar_flow_kgmole_h == pytest.approx(440.0)
    assert record.reactor_inlet_pressure_kpa == pytest.approx(2977.0)
    assert record.reactor_bed_pressure_drop_kpa == pytest.approx(27.0)


def test_purge_hydrogen_above_the_purge_gas_is_rejected():
    # Tail gas carries 500 kgmole/h; 600 kgmole/h of hydrogen in it is impossible.
    auditor = DatasetAuditor(ProcessConstants(), require_extended=True)
    raw = healthy_raw()
    raw["purge_h2_kgmole_h"] = 600.0
    record = auditor.evaluate_record(1, auditor.calculate_inputs(20, 138.0, 295.0, 3000.0, 0.85), raw, True)
    assert not record.thermodynamic_validity_status
    assert any("check I5, J2" in r for r in auditor.last_reasons)


def test_missing_extended_cell_is_rejected_only_when_required():
    raw = healthy_raw()
    raw["liquid_product_nitrogen_ppm"] = None
    for required, accepted in ((True, False), (False, True)):
        auditor = DatasetAuditor(ProcessConstants(), require_extended=required)
        record = auditor.evaluate_record(1, auditor.calculate_inputs(20, 138.0, 295.0, 3000.0, 0.85), raw, True)
        assert record.thermodynamic_validity_status is accepted


def test_preflight_passes_and_ends_at_the_lowest_blend(tmp_path):
    gen = make_generator(tmp_path)
    fake = FakeHysys(CHARGE, gen.constants)
    checks = gen.preflight(fake)
    assert sorted(set(fake.blends), reverse=True) == pytest.approx([35.0, 5.0])
    assert checks["charge_streams"]["coker_naphtha_nitrogen_ppm"] == 300.0


@pytest.mark.parametrize("prop", ["nitrogen", "sulfur"])
def test_preflight_stops_on_an_inverted_assay(tmp_path, prop):
    gen = make_generator(tmp_path)
    charge = dict(CHARGE)
    charge[f"coker_naphtha_{prop}_ppm"] = 7.4          # the first corpus: coker naphtha leaner than straight run
    with pytest.raises(RuntimeError, match=f"coker naphtha {prop}"):
        gen.preflight(FakeHysys(charge, gen.constants))


def test_preflight_stops_when_charge_cells_are_missing(tmp_path):
    gen = make_generator(tmp_path)
    charge = {k: v for k, v in CHARGE.items() if k != "sr_naphtha_std_density_kg_m3"}
    with pytest.raises(RuntimeError, match="charge-stream cells unreadable"):
        gen.preflight(FakeHysys(charge, gen.constants))


def test_every_slice_is_a_latin_hypercube(tmp_path):
    gen = make_generator(tmp_path, num_samples=31 * 7, design_candidates=3)
    per_slice, total = gen.design_size()
    unit = gen._select_design(per_slice)
    assert unit.shape == (total, 4)
    for j in range(4):
        assert sorted(np.floor(unit[:, j] * total).astype(int)) == list(range(total))
        for i in range(31):
            block = unit[i * per_slice:(i + 1) * per_slice, j]
            assert sorted(np.floor(block * per_slice).astype(int)) == list(range(per_slice))


def test_fingerprint_changes_with_the_design(tmp_path):
    a = make_generator(tmp_path, design_candidates=2)
    b = make_generator(tmp_path, design_candidates=2, temp_bounds=(280.0, 311.0))
    pa, pb = a.generate_doe_points(), b.generate_doe_points()
    assert a.design_fingerprint(pa) == a.design_fingerprint(pa)
    assert a.design_fingerprint(pa) != b.design_fingerprint(pb)


def test_unconvertible_unit_stops_the_preflight(tmp_path):
    gen = make_generator(tmp_path)
    fake = FakeHysys(CHARGE, gen.constants)
    fake.fallback_cells = {"DATA!G2"}
    with pytest.raises(RuntimeError, match="DATA!G2"):
        gen.preflight(fake)


def test_unwritable_set_point_is_an_error():
    class Solver:
        CanSolve = True
        IsSolving = False
    controller = object.__new__(HysysDirectController)
    controller.tags, controller.flowsheet, controller.solver = FlowsheetTags(), None, Solver()
    controller._unit_warnings, controller.fallback_cells = set(), set()
    with pytest.raises(RuntimeError, match="A1"):
        controller.execute_simulation(10.0, 295.0, 3000.0, 1000.0)


def test_new_campaign_never_overwrites_a_corpus(tmp_path):
    gen = make_generator(tmp_path, design_candidates=2)
    gen.config.output_path.write_text("old corpus")
    with pytest.raises(RuntimeError, match="exists"):
        gen.run(FakeHysys(CHARGE, gen.constants))
    assert gen.config.output_path.read_text() == "old corpus"


def test_make_up_fraction_given_in_percent_is_rejected():
    auditor = DatasetAuditor(ProcessConstants(), require_extended=True)
    raw = healthy_raw()
    raw["make_up_h2_mole_fraction"] = 99.0
    record = auditor.evaluate_record(1, auditor.calculate_inputs(20, 138.0, 295.0, 3000.0, 0.85), raw, True)
    assert not record.thermodynamic_validity_status


def test_campaign_end_to_end_with_a_fake_case(tmp_path):
    import csv
    import json
    gen = make_generator(tmp_path, num_samples=62, design_candidates=2)
    fake = FakeHysys(CHARGE, gen.constants)
    fake.reset_solver = lambda: True
    gen.run(fake)
    rows = list(csv.DictReader(gen.config.output_path.open()))
    assert len(rows) == 62
    assert {r["thermodynamic_validity_status"] for r in rows} == {"True"}
    assert float(rows[0]["air_cooler_fan_power_kw"]) == pytest.approx(5.4e7 * 2.1204e-6, rel=1e-3)
    provenance = json.loads((tmp_path / "corpus_provenance.json").read_text())
    assert provenance["charge_streams"]["coker_naphtha_nitrogen_ppm"] == 300.0
    progress = (tmp_path / "corpus.progress").read_text().split(",")
    assert progress[:2] == ["62", "62"] and progress[2] == provenance["design_fingerprint"]


def test_sulfur_weight_percent_is_read_as_ppm():
    class Ctl(HysysDirectController):
        def __init__(self):
            self.tags = FlowsheetTags()
        def get_spreadsheet_cell(self, sheet, cell, unit=None):
            assert (cell, unit) == ("H1", "%")
            return 0.0236
    assert Ctl().read_cells({"sr_naphtha_sulfur_ppm": ("H1", "wt%")}) == {"sr_naphtha_sulfur_ppm": pytest.approx(236.0)}


def test_olefin_columns_keep_their_basis():
    # B7/B8 are the reactor model's wt %; F4/G4 are petroleum properties in vol %, the specification basis.
    from WINCOM import SimulationRecord
    names = set(SimulationRecord.__dataclass_fields__)
    assert {"fresh_feed_olefin_content_vol_pct", "liquid_product_olefin_content_vol_pct",
            "reactor_inlet_olefin_content_wt_pct", "reactor_effluent_olefin_content_wt_pct"} <= names


def test_split_reaches_the_purity_target_within_the_tolerance(tmp_path):
    # 0.72 needs a split of 0.083; from the safe start 0.16 one scaled step lands within 0.03.
    gen = make_generator(tmp_path)
    inputs = gen.auditor.calculate_inputs(20, 138.0, 295.0, 3000.0, 0.72)
    raw, _ = gen.solve_point(FakeHysys(CHARGE, gen.constants), inputs)
    assert raw["purge_iterations"] == 2
    assert raw["recycle_h2_purity_tee"] == pytest.approx(0.72, abs=0.03)
    record = gen.auditor.evaluate_record(1, inputs, raw, True)
    assert record.thermodynamic_validity_status, gen.auditor.last_reasons
    assert record.recycle_h2_purity_target == 0.72


def test_purity_below_its_lower_bound_is_not_accepted_even_near_the_target(tmp_path):
    gen = make_generator(tmp_path)
    original = FakeHysys(CHARGE, gen.constants).execute_simulation
    fake = FakeHysys(CHARGE, gen.constants)

    def low(*args, tail_split=None, **kw):
        raw, ok = original(*args, tail_split=tail_split, **kw)
        raw.update(purge_gas_kgmole_h=raw["purge_h2_kgmole_h"] / 0.69)   # 0.01 from a 0.70 target, but below 0.70
        return raw, ok
    fake.execute_simulation = low
    raw, _ = gen.solve_point(fake, gen.auditor.calculate_inputs(20, 138.0, 295.0, 3000.0, 0.70))
    assert not raw["purge_converged"]


def test_preflight_stops_when_the_loop_does_not_settle_at_the_least_purge(tmp_path):
    gen = make_generator(tmp_path, retry_pause_sec=0.0)
    fake = FakeHysys(CHARGE, gen.constants)
    fake.reset_solver = lambda: True
    original = fake.execute_simulation

    def stuck(*args, tail_split=None, **kw):
        raw, _ = original(*args, tail_split=tail_split, **kw)
        return raw, tail_split >= 0.10   # the loop cannot settle with less purge; 0.70 needs 0.073
    fake.execute_simulation = stuck
    with pytest.raises(RuntimeError, match=r"cannot hold purity 0\.7"):
        gen.preflight(fake)


def test_preflight_stops_when_j1_is_the_other_tee_outlet(tmp_path):
    gen = make_generator(tmp_path)
    fake = FakeHysys(CHARGE, gen.constants)
    original = fake.execute_simulation

    def swapped(*args, tail_split=None, **kw):
        raw, ok = original(*args, tail_split=tail_split, **kw)
        if tail_split is not None:   # J1 steers TD, so Tail gas carries the complement
            raw["purge_gas_kgmole_h"] = (1.0 - tail_split) * raw["separator_gas_molar_flow_kgmole_h"]
        return raw, ok
    fake.execute_simulation = swapped
    with pytest.raises(RuntimeError, match="J1 is not the Tail gas flow ratio"):
        gen.preflight(fake)


def test_unsettled_point_is_retried_and_physical_rejection_is_not(tmp_path):
    gen = make_generator(tmp_path, retry_pause_sec=0.0)
    fake = FakeHysys(CHARGE, gen.constants)
    fake.reset_solver = lambda: True
    original, calls = fake.execute_simulation, []

    def flaky(*args, **kw):
        raw, _ = original(*args, **kw)
        calls.append(1)
        return raw, len(calls) > 1   # the first solve does not settle
    fake.execute_simulation = flaky
    inputs = gen.auditor.calculate_inputs(20, 138.0, 295.0, 3000.0, 0.85)
    record, _ = gen._solve_with_retries(fake, inputs, 1)
    assert record.thermodynamic_validity_status and record.solve_attempts == 2

    def hot(*args, **kw):
        raw, ok = original(*args, **kw)
        raw["outlet_temp_c"] = 450.0      # above the 399 C design maximum: physics, not the solver
        return raw, ok
    fake.execute_simulation = hot
    record, _ = gen._solve_with_retries(fake, inputs, 1)
    assert not record.thermodynamic_validity_status and record.solve_attempts == 1


def test_point_that_misses_its_purity_is_retried_then_rejected(tmp_path):
    gen = make_generator(tmp_path, retry_pause_sec=0.0)
    fake = FakeHysys(CHARGE, gen.constants)
    fake.reset_solver = lambda: True
    original = fake.execute_simulation

    def frozen(*args, tail_split=None, **kw):
        raw, ok = original(*args, tail_split=tail_split, **kw)
        raw.update(purge_gas_kgmole_h=raw["purge_h2_kgmole_h"] / 0.6)   # purity stuck at 0.60
        return raw, ok
    fake.execute_simulation = frozen
    record, _ = gen._solve_with_retries(fake, gen.auditor.calculate_inputs(5, 137.5, 295.0, 3000.0, 0.75), 1)
    assert not record.thermodynamic_validity_status and record.solve_attempts == 3
    assert any("did not reach its target" in r for r in gen.auditor.last_reasons)


def test_loop_that_blows_up_with_too_little_purge_steps_back(tmp_path):
    # Purity odds 2000 split^2; below a split of 0.03 the loop does not settle. 0.85 needs a split of 0.0532.
    gen = make_generator(tmp_path)
    fake = FakeHysys(CHARGE, gen.constants)
    original, resets = fake.execute_simulation, []
    fake.reset_solver = lambda: resets.append(1) or True

    def steep(*args, tail_split=None, **kw):
        raw, _ = original(*args, tail_split=tail_split, **kw)
        odds = 2000.0 * tail_split ** 2
        raw.update(purge_gas_kgmole_h=raw["purge_h2_kgmole_h"] * (1.0 + odds) / odds)
        return raw, tail_split >= 0.03
    fake.execute_simulation = steep
    raw, converged = gen.solve_point(fake, gen.auditor.calculate_inputs(20, 138.0, 295.0, 3000.0, 0.85))
    assert converged and raw["purge_converged"] and resets == [1]
    assert raw["recycle_h2_purity_tee"] == pytest.approx(0.85, abs=0.01)


def test_open_recycle_loop_is_rejected_and_retried():
    auditor = DatasetAuditor(ProcessConstants(), require_extended=True)
    raw = healthy_raw()
    raw.update(rcy_inlet_h2_kgmole_h=1000.0, rcy_outlet_h2_kgmole_h=968.0)   # 3 % apart, tolerance 0.1 %
    record = auditor.evaluate_record(1, auditor.calculate_inputs(20, 138.0, 295.0, 3000.0, 0.85), raw, True)
    assert not record.thermodynamic_validity_status
    assert any("did not converge" in r for r in auditor.last_reasons)   # retryable


def test_idle_solver_showing_the_old_solution_is_not_settled():
    class Solver:
        IsSolving = False
        IsConsistent = True
        CanSolve = True
    controller = object.__new__(HysysDirectController)
    controller.solver = Solver()
    controller._result_fingerprint = lambda: (1.0, 2.0, 3.0, 4.0)
    assert not controller.wait_for_convergence(stability_window=0.1, stale_timeout=0.5,
                                               previous=(1.0, 2.0, 3.0, 4.0))
    assert controller.wait_for_convergence(stability_window=0.1, stale_timeout=0.5,
                                           previous=(0.0, 2.0, 3.0, 4.0))


def test_only_the_first_solve_of_a_point_must_move_the_results(tmp_path):
    gen = make_generator(tmp_path)
    fake = FakeHysys(CHARGE, gen.constants)
    original, flags = fake.execute_simulation, []

    def spy(*args, require_change=True, **kw):
        flags.append(require_change)
        return original(*args, **kw)
    fake.execute_simulation = spy
    inputs = gen.auditor.calculate_inputs(20, 138.0, 295.0, 3000.0, 0.72)
    gen.solve_point(fake, inputs)
    assert flags[0] is True and not any(flags[1:]) and len(flags) > 1   # J1-only steps may return the same cells
    flags.clear()
    gen._last_split = gen.constants.tail_split_start
    gen.solve_point(fake, inputs, retry=True)    # a retry of the very same split may return the same cells too
    assert not any(flags)


def test_purge_step_below_the_recycle_tolerance_is_lengthened(tmp_path):
    # HYSYS keeps the old loop when the split moves by less than about 0.01, as in the campaign log.
    gen = make_generator(tmp_path)
    fake = FakeHysys(CHARGE, gen.constants)
    original, state, written = fake.execute_simulation, {}, []

    def dead_band(*args, tail_split=None, require_change=True, **kw):
        raw, ok = original(*args, tail_split=tail_split, **kw)
        written.append(tail_split)
        if not require_change and "split" in state and abs(tail_split - state["split"]) < 0.0099:
            raw.update(purge_gas_kgmole_h=raw["purge_h2_kgmole_h"] / state["purity"])
        else:
            state.update(split=tail_split, purity=raw["purge_h2_kgmole_h"] / raw["purge_gas_kgmole_h"])
        return raw, ok
    fake.execute_simulation = dead_band
    gen.constants = replace(gen.constants, purity_tolerance=0.002)   # forces small secant steps
    raw, _ = gen.solve_point(fake, gen.auditor.calculate_inputs(20, 138.0, 295.0, 3000.0, 0.75))
    steps = [abs(b - a) for a, b in zip(written, written[1:])]
    assert len(steps) >= 2 and min(steps) >= 0.01 - 1e-12
    assert len(set(written)) == len(written)        # no split is solved twice
    assert not raw["purge_converged"]                # 0.002 is finer than the recycle can resolve


def test_lost_hysys_stops_the_campaign_without_skipping_the_point(tmp_path):
    gen = make_generator(tmp_path, num_samples=62, design_candidates=2)
    fake = FakeHysys(CHARGE, gen.constants)
    original, calls = fake.execute_simulation, []

    def dies(*args, **kw):
        calls.append(1)
        if len(calls) > 20:                       # pre-flight and the first points pass, then HYSYS is gone
            raise KeyError(-2147023174, "The RPC server is unavailable.")
        return original(*args, **kw)
    fake.execute_simulation = dies
    with pytest.raises(RuntimeError, match="stopped responding"):
        gen.run(fake)
    done = int((tmp_path / "corpus.progress").read_text().split(",")[0])
    rows = len(gen.config.output_path.read_text().splitlines()) - 1
    rejects = len((tmp_path / "corpus_rejects.csv").read_text().splitlines()) - 1
    assert rejects == 0 and done == rows             # the point HYSYS died on is neither rejected nor skipped

