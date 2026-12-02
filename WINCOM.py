# pyright: reportAttributeAccessIssue=false
# pyright: reportMissingImports=false
# pyright: reportUnknownMemberType=false
# pyright: reportOptionalMemberAccess=false
# HYSYS data harvester: writes each design point into the DATA spreadsheet, waits for a settled solution,
# reads the results, audits the run and appends it to a CSV. Runs on Windows with the case open in HYSYS;
# tests/test_wincom.py checks the logic offline.

from __future__ import annotations

import csv
import gc
import hashlib
import json
import logging
import math
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from scipy.spatial.distance import pdist

try:
    import pywintypes
    import win32com.client as win32
except ImportError:
    pywintypes = None  # type: ignore[assignment]
    win32 = None       # type: ignore[assignment]

logger = logging.getLogger("wincom")
COM_EXCEPTIONS = (AttributeError, KeyError) + ((pywintypes.com_error,) if pywintypes else ())

# HYSYS writes 32767 into a cell it has not computed.
HYSYS_SENTINEL = 32767.0
# COM errors that mean HYSYS itself is gone (RPC call failed, RPC server unavailable), not that a point failed.
HYSYS_LOST = (-2147023170, -2147023174)


def _is_sentinel(value: float) -> bool:
    return abs(abs(value) - HYSYS_SENTINEL) < 1e-6


@dataclass(frozen=True)
class FlowsheetTags:
    spreadsheet_data: str = "DATA"
    spreadsheet_calculations: str = "CALCULATIONS"


# DATA cells, name -> (cell, unit): fresh feed (F), liquid product (G), charge streams (H, read once) and
# hydrogen flows (I, J). Sulfur cells hold "Sulfur Wt Pct" and are converted to ppm on reading.
@dataclass(frozen=True)
class ExtendedCells:
    fresh_feed: ClassVar[dict[str, tuple[str, str | None]]] = {
        "fresh_feed_sulfur_ppm": ("F1", "wt%"),
        "fresh_feed_basic_nitrogen_ppm": ("F2", "ppmwt"),
        "fresh_feed_nitrogen_ppm": ("F3", "ppmwt"),
        "fresh_feed_olefin_vol_pct": ("F4", "%"),
        "fresh_feed_octane": ("F5", None),
        "fresh_feed_std_density_kg_m3": ("F6", "kg/m3"),
    }
    liquid_product: ClassVar[dict[str, tuple[str, str | None]]] = {
        "liquid_product_sulfur_ppm": ("G1", "wt%"),
        "liquid_product_basic_nitrogen_ppm": ("G2", "ppmwt"),
        "liquid_product_nitrogen_ppm": ("G3", "ppmwt"),
        "liquid_product_olefin_vol_pct": ("G4", "%"),
        "liquid_product_octane": ("G5", None),
        "liquid_product_std_density_kg_m3": ("G6", "kg/m3"),
        "liquid_product_std_volume_flow_m3_h": ("G7", "m3/h"),
    }
    charge_streams: ClassVar[dict[str, tuple[str, str | None]]] = {
        "sr_naphtha_sulfur_ppm": ("H1", "wt%"),
        "sr_naphtha_nitrogen_ppm": ("H2", "ppmwt"),
        "sr_naphtha_std_density_kg_m3": ("H3", "kg/m3"),
        "coker_naphtha_sulfur_ppm": ("H4", "wt%"),
        "coker_naphtha_nitrogen_ppm": ("H5", "ppmwt"),
        "coker_naphtha_std_density_kg_m3": ("H6", "kg/m3"),
    }
    hydrogen: ClassVar[dict[str, tuple[str, str | None]]] = {
        "make_up_h2_mole_fraction": ("I1", None),
        "reactor_inlet_h2_kgmole_h": ("I2", "kgmole/h"),
        "reactor_outlet_h2_kgmole_h": ("I3", "kgmole/h"),
        # Purge (Tail gas) hydrogen, read on the tee outlet.
        "purge_h2_kgmole_h": ("I5", "kgmole/h"),
        # A3 sets the pressure upstream of the exchanger and heater; this is the reactor inlet.
        "reactor_inlet_pressure_kpa": ("I6", "kPa"),
        # Tail gas total flow.
        "purge_gas_kgmole_h": ("J2", "kgmole/h"),
    }
    # Recorded when readable; a missing value is not a reason to reject.
    recorded: ClassVar[dict[str, tuple[str, str | None]]] = {
        "sour_water_flow_mmscfd": ("I4", None),
        # Hydrogen into and out of the recycle block; a difference is hydrogen the block creates or removes.
        "rcy_inlet_h2_kgmole_h": ("J3", "kgmole/h"),
        "rcy_outlet_h2_kgmole_h": ("J4", "kgmole/h"),
    }

    @classmethod
    def per_run(cls) -> dict[str, tuple[str, str | None]]:
        return {**cls.fresh_feed, **cls.liquid_product, **cls.hydrogen}


@dataclass(frozen=True)
class ProcessConstants:
    # Straight-run flow is fixed and coker naphtha is added on top, so the throughput rises with the blend.
    sr_flow_baseline_m3_h: float = 160.0
    standard_molar_volume_sm3_kmol: float = 23.64434
    # Refinery fuel gas (mostly methane with some hydrogen).
    co2_emission_factor_kg_per_gj: float = 57.6

    # Fan power per kJ/h of air-cooler duty: 3 hp per MBtu/h, converted to kW.
    air_cooler_fan_kw_per_kj_h: float = 3.0 * 0.7456999 / (1.0e6 * 1.055056)

    # Reactor design temperature.
    max_outlet_temp_c: float = 399.0

    # A heating value on the wrong basis gives an efficiency far above 100 %.
    furnace_efficiency_bounds_pct: tuple[float, float] = (0.0, 100.0)

    # Flows and powers are not negative and mole fractions lie in [0, 1]; anything else is an unconverged loop.
    VALUE_ENVELOPES: ClassVar[dict[str, tuple[float, float]]] = {
        "make_up_h2_molar_flow_kgmole_h": (0.0, float("inf")),
        "recycle_gas_molar_flow_kgmole_h": (0.0, float("inf")),
        "separator_gas_molar_flow_kgmole_h": (0.0, float("inf")),
        "make_up_compressor_power_kw": (0.0, float("inf")),
        "qc1_kw": (0.0, float("inf")),
        "q_coker_kw": (0.0, float("inf")),
        "q_sr_kw": (0.0, float("inf")),
        "q_wash_water_kw": (0.0, float("inf")),
        "ac100_duty_kw": (0.0, float("inf")),
        "fh100_duty_kw": (0.0, float("inf")),
        "fuel_gas_mass_flow_kg_h": (0.0, float("inf")),
        "fuel_gas_mass_lhv_kj_kg": (0.0, float("inf")),
        "make_up_h2_mole_fraction": (0.0, 1.0),
        "purge_h2_kgmole_h": (0.0, float("inf")),
        "purge_gas_kgmole_h": (0.0, float("inf")),
        "liquid_product_std_density_kg_m3": (0.0, float("inf")),
        "liquid_product_std_volume_flow_m3_h": (0.0, float("inf")),
    }

    # Recycle tolerance of the case; J2 / D5 must match J1 to it.
    recycle_tolerance: float = 1e-3
    # HYSYS checks a recycle at ten times its base tolerance by default, so the block's hydrogen closes to 1 %.
    recycle_closure_limit: float = 1e-2
    # Purge control (operational). The start is the median split of the last campaign: plenty of purge, so the loop
    # stays stable; retries start from it too. A point counts when its purity lands within the tolerance of its
    # target and not below the lower purity bound.
    tail_split_start: float = 0.16
    tail_split_bounds: tuple[float, float] = (1e-4, 0.9)
    purity_tolerance: float = 0.03
    max_purge_solves: int = 5



@dataclass(frozen=True)
class SamplingConfig:
    # n = slices x runs per slice: 4,000 requested gives 31 x 129 = 3,999.
    num_samples: int = 4000
    random_seed: int = 42

    # Best of 200 candidates on the maximin distance, with a cap on the within-slice correlation.
    design_candidates: int = 200
    max_within_slice_correlation: float = 0.20
    output_path: Path = Path("data/hysys_dataset.csv")

    # Retrofit of an existing straight-run unit: the equipment caps the pressure, and below 2500 kPa the flowsheet
    # does not converge. The inlet stays at or below 310 C because the coker olefins heat the bed.
    coker_bounds: tuple[int, int] = (5, 35)
    h2_hc_bounds: tuple[float, float] = (50.0, 225.0)
    temp_bounds: tuple[float, float] = (280.0, 310.0)
    pressure_bounds: tuple[float, float] = (2500.0, 3500.0)
    # Recycle-gas H2 purity the purge aims at. Below 0.70 nitrogen and sulfur removal suffer; above 0.85 the purge
    # throws away most of the make-up hydrogen.
    purity_bounds: tuple[float, float] = (0.70, 0.85)
    # Per-point budget, settling window and the wait before an idle but inconsistent flowsheet is abandoned.
    idle_timeout_sec: float = 600.0
    stability_window_sec: float = 2.5
    inconsistent_timeout_sec: float = 60.0
    # HYSYS starts a new solve within seconds; this long idle on the old solution means it ignored the point.
    stale_timeout_sec: float = 15.0
    # A point that does not settle, leaves a cell unread, misses its purity or leaves the recycle open is solved
    # again from a reset solver and the safe split; physical rejections are not retried.
    max_solve_attempts: int = 3
    retry_pause_sec: float = 10.0
    heartbeat_interval_sec: float = 15.0

    # Resume from the sidecar file after a crash.
    resume: bool = True

    # With require_extended_cells a run missing any ExtendedCells value is rejected.
    assay_name: str = "Azeri Light-2016 (AspenTech characterisation, Azerilight_2016.xlsx)"
    require_extended_cells: bool = True
    preflight: bool = True


# One accepted run; the field names are the CSV header and new columns are appended at the end.
@dataclass
class SimulationRecord:
    sample_id: int
    coker_blend_ratio_pct: int
    coker_feed_flow_m3_h: float
    total_liquid_feed_flow_m3_h: float
    reactor_inlet_temperature_c: float
    reactor_operating_pressure_kpa: float
    hydrogen_feed_molar_flow_kgmole_h: float
    hydrogen_feed_std_flow_sm3_h: float
    liquid_hourly_space_velocity_h1: float | None
    hydrogen_to_hydrocarbon_ratio_sm3_m3: float | None
    make_up_h2_molar_flow_kgmole_h: float | None
    make_up_h2_contained_kgmole_h: float | None
    recycle_gas_molar_flow_kgmole_h: float | None
    separator_gas_molar_flow_kgmole_h: float | None
    purge_gas_molar_flow_kgmole_h: float | None
    purge_share_of_separator_gas: float | None
    purge_h2_molar_flow_kgmole_h: float | None
    sour_water_h2_molar_flow_kgmole_h: float | None
    naphtha_h2_molar_flow_kgmole_h: float | None
    chemical_hydrogen_consumption_kgmole_h: float | None
    hydrogen_loss_kgmole_h: float | None
    feed_sulfur_concentration_ppm: float | None
    product_sulfur_concentration_ppm: float | None
    feed_nitrogen_concentration_ppm: float | None
    product_nitrogen_concentration_ppm: float | None
    feed_basic_nitrogen_concentration_ppm: float | None
    product_basic_nitrogen_concentration_ppm: float | None
    reactor_inlet_olefin_content_wt_pct: float | None
    reactor_effluent_olefin_content_wt_pct: float | None
    feed_research_octane_number: float | None
    product_research_octane_number: float | None
    research_octane_number_loss: float | None
    reactor_outlet_temperature_c: float | None
    reactor_bed_temperature_rise_c: float | None
    reactor_outlet_pressure_kpa: float | None
    reactor_bed_pressure_drop_kpa: float | None
    coker_feed_pump_power_kw: float | None
    straight_run_pump_power_kw: float | None
    wash_water_pump_power_kw: float | None
    recycle_gas_compressor_power_kw: float | None
    make_up_compressor_power_kw: float | None
    make_up_cooler_duty_kw: float | None
    air_cooler_heat_duty_kw: float | None
    air_cooler_fan_power_kw: float | None
    fired_heater_absorbed_duty_kw: float | None
    fuel_gas_mass_flow_kg_h: float | None
    fuel_gas_std_flow_sm3_h: float | None
    fuel_gas_mass_lhv_kj_kg: float | None
    fuel_chemical_energy_rate_gj_h: float | None
    furnace_thermal_efficiency_pct: float | None
    co2_emissions_rate_kg_h: float | None
    total_electrical_power_kw: float | None
    furnace_fuel_energy_duty_kw: float | None
    total_energy_consumption_kw: float | None
    inlet_hydrogen_mole_fraction: float | None
    outlet_hydrogen_mole_fraction: float | None
    outlet_h2s_mole_fraction: float | None
    recycle_hydrogen_mole_fraction: float | None
    inlet_hydrogen_partial_pressure_kpa: float | None
    outlet_hydrogen_partial_pressure_kpa: float | None
    outlet_h2s_partial_pressure_kpa: float | None
    reactor_mass_balance_error_fraction: float | None
    simulation_converged_status: bool
    thermodynamic_validity_status: bool
    fresh_feed_sulfur_concentration_ppm: float | None = None
    fresh_feed_nitrogen_concentration_ppm: float | None = None
    fresh_feed_basic_nitrogen_concentration_ppm: float | None = None
    fresh_feed_olefin_content_vol_pct: float | None = None
    fresh_feed_research_octane_number: float | None = None
    fresh_feed_std_density_kg_m3: float | None = None
    liquid_product_sulfur_concentration_ppm: float | None = None
    liquid_product_nitrogen_concentration_ppm: float | None = None
    liquid_product_basic_nitrogen_concentration_ppm: float | None = None
    liquid_product_olefin_content_vol_pct: float | None = None
    liquid_product_research_octane_number: float | None = None
    make_up_h2_mole_fraction: float | None = None
    reactor_h2_consumption_kgmole_h: float | None = None
    hydrogen_balance_error_fraction: float | None = None
    reactor_inlet_pressure_kpa: float | None = None
    liquid_product_std_density_kg_m3: float | None = None
    liquid_product_std_volume_flow_m3_h: float | None = None
    sour_water_flow_mmscfd: float | None = None
    rcy_inlet_h2_kgmole_h: float | None = None
    rcy_outlet_h2_kgmole_h: float | None = None
    tail_gas_split_fraction: float | None = None
    purge_to_make_up_h2_ratio: float | None = None
    purge_iterations: int | None = None
    recycle_h2_purity_target: float | None = None
    recycle_h2_purity_tee: float | None = None
    solve_attempts: int | None = None
    # Set points written without a unit, and the largest set-point read-back difference; recorded, not gated.
    set_point_fallbacks: str | None = None
    set_point_readback_max_rel_diff: float | None = None


# COM interface to the running case: writes set points, waits for a settled solution, reads the results.
class HysysDirectController:
    def __init__(self, tags: FlowsheetTags) -> None:
        self.tags = tags
        self._unit_warnings: set[str] = set()
        # Cells whose requested unit HYSYS refused; the pre-flight stops on any.
        self.fallback_cells: set[str] = set()
        self.app: Any = None
        self.case: Any = None
        self.solver: Any = None
        self.flowsheet: Any = None

        if win32 is None:
            raise RuntimeError("win32com required.")
        try:
            self.app = win32.Dispatch("HYSYS.Application")
            self.app.Visible = True
            self.case = self.app.ActiveDocument
            if self.case is None:
                raise RuntimeError("No active HYSYS case.")
            self.solver = self.case.Solver
            self.flowsheet = self.case.Flowsheet
        except COM_EXCEPTIONS as exc:
            raise RuntimeError(f"HYSYS COM failed: {exc}") from exc

    # HYSYS accepts different spellings of a unit depending on the variable type.
    UNIT_ALIASES: ClassVar[dict[str, tuple[str, ...]]] = {
        "ppm": ("ppm", "ppmwt", "mg/kg"),
        "ppmwt": ("ppmwt", "ppm", "mg/kg"),
        "STD_m3/h": ("STD_m3/h", "std m3/h", "m3/h"),
        "%": ("%", "Percent", "pct"),
    }

    def _warn_once(self, key: str, message: str, *args: Any) -> None:
        if key not in self._unit_warnings:
            self._unit_warnings.add(key)
            logger.warning(message, *args)

    # Value in the requested unit, converted by HYSYS; None when unreadable or the sentinel.
    def get_spreadsheet_cell(  # noqa: PLR0911  (one return per outcome: converted, sentinel, unreadable, raw fallback)
        self, sheet_name: str, cell_coord: str, unit: str | None = None
    ) -> float | None:
        if not self.flowsheet:
            return None
        try:
            sheet = self.flowsheet.Operations.Item(sheet_name)
            cell = sheet.Cell(cell_coord)

            variable = getattr(cell, "Variable", None)
            if unit and variable is not None:
                for spelling in self.UNIT_ALIASES.get(unit, (unit,)):
                    try:
                        value = variable.GetValue(spelling)
                    except COM_EXCEPTIONS:
                        continue
                    if value is not None:
                        numeric = float(value)
                        if _is_sentinel(numeric):
                            self._warn_once(cell_coord, "%s!%s returned the 32767 sentinel: HYSYS did not compute it",
                                            sheet_name, cell_coord)
                            return None
                        return numeric
                raw = getattr(cell, "CellValue", None)
                self.fallback_cells.add(f"{sheet_name}!{cell_coord}")
                shown = getattr(variable, "GetUnit", lambda: "unknown")() if hasattr(variable, "GetUnit") else "unknown"
                self._warn_once(cell_coord,
                                "%s!%s: no accepted spelling of %s; raw value %s is in %r - declare its basis",
                                sheet_name, cell_coord, unit, raw, shown)
                if raw is None:
                    return None
                numeric = float(raw)
                return None if _is_sentinel(numeric) else numeric

            val = getattr(cell, "CellValue", None)
            if val is not None:
                val_str = str(val).strip()
                if val_str and val_str.lower() not in ("none", "empty", "null", "nan", "-"):
                    numeric = float(val)
                    if _is_sentinel(numeric):
                        self._warn_once(cell_coord, "%s!%s returned the 32767 sentinel", sheet_name, cell_coord)
                        return None
                    return numeric
            return None
        except COM_EXCEPTIONS:
            return None

    def set_spreadsheet_cell(self, sheet_name: str, cell_coord: str, value: float, unit: str | None = None) -> bool:
        if not self.flowsheet:
            return False
        try:
            sheet = self.flowsheet.Operations.Item(sheet_name)
            cell = sheet.Cell(cell_coord)

            if hasattr(cell, "Variable") and cell.Variable is not None:
                try:
                    if unit:
                        cell.Variable.SetValue(float(value), unit)
                    else:
                        cell.Variable.SetValue(float(value))
                    return True
                except COM_EXCEPTIONS:
                    pass

            # CellValue carries no unit, so the value lands in the cell's own unit.
            logger.warning("%s!%s: Variable.SetValue failed; written through CellValue without unit %s",
                           sheet_name, cell_coord, unit)
            self.fallback_cells.add(f"{sheet_name}!{cell_coord}")   # the pre-flight check stops on these
            self.write_fallbacks = [*getattr(self, "write_fallbacks", []), cell_coord]
            cell.CellValue = float(value)
            return True
        except COM_EXCEPTIONS:
            return False

    # A few result cells that tell a fresh solution from the previous run.
    def _result_fingerprint(self) -> tuple[float | None, ...]:
        sheet = self.tags.spreadsheet_data
        return tuple(self.get_spreadsheet_cell(sheet, cell) for cell in ("B2", "D1", "D10", "C8"))

    def reset_solver(self) -> bool:
        try:
            self.solver.CanSolve = False
            if hasattr(self.solver, "Reset"):
                self.solver.Reset()
            self.solver.CanSolve = True
            time.sleep(0.5)
            return True
        except COM_EXCEPTIONS:
            return False

    # Settled means: solver idle, flowsheet consistent and result cells unchanged for stability_window seconds.
    # With `previous` the cells must also differ from it: new set points that leave the old solution on screen for
    # stale_timeout mean HYSYS did not start, and the point is reported as unsolved.
    def wait_for_convergence(
        self,
        idle_timeout: float = 600.0,
        stability_window: float = 2.5,
        inconsistent_timeout: float = 15.0,
        heartbeat_interval: float = 15.0,
        previous: tuple[float | None, ...] | None = None,
        stale_timeout: float = 15.0,
    ) -> bool:
        t_start = time.time()
        stable_start: float | None = None
        inconsistent_start: float | None = None
        unchanged_start: float | None = None
        last_heartbeat = time.time()
        last_seen = self._result_fingerprint()

        time.sleep(0.3)

        while True:
            elapsed = time.time() - t_start
            is_solving = bool(self.solver.IsSolving)
            is_consistent = bool(getattr(self.solver, "IsConsistent", True))

            if is_solving:
                stable_start = None
                inconsistent_start = None
                unchanged_start = None
            elif not is_consistent:
                stable_start = None
                if inconsistent_start is None:
                    inconsistent_start = time.time()
                elif time.time() - inconsistent_start > inconsistent_timeout:
                    logger.warning("solver idle but flowsheet inconsistent for %.0f s; point is unsolved",
                                   inconsistent_timeout)
                    return False
            else:
                inconsistent_start = None
                current = self._result_fingerprint()
                if previous is not None and current == previous:
                    stable_start = None
                    if unchanged_start is None:
                        unchanged_start = time.time()
                    elif time.time() - unchanged_start > stale_timeout:
                        logger.warning("results still those of the previous solve after %.0f s", stale_timeout)
                        return False
                elif current != last_seen:
                    last_seen = current
                    stable_start = None
                elif stable_start is None:
                    stable_start = time.time()
                elif time.time() - stable_start >= stability_window:
                    return True

            if time.time() - last_heartbeat >= heartbeat_interval:
                state = "solving" if is_solving else ("inconsistent" if not is_consistent else "settling")
                print(f"[{int(elapsed)}s] {state}", flush=True)
                last_heartbeat = time.time()

            if elapsed > idle_timeout:
                logger.warning("no settled solution within %.0f s", idle_timeout)
                return False

            time.sleep(0.3)

    def execute_simulation(
        self,
        coker_flow_m3_h: float,
        temp_c: float,
        pressure_kpa: float,
        h2_flow_kgmole_h: float,
        idle_timeout: float = 600.0,
        stability_window: float = 2.5,
        inconsistent_timeout: float = 15.0,
        heartbeat_interval: float = 15.0,
        tail_split: float | None = None,
        require_change: bool = True,
        stale_timeout: float = 15.0,
    ) -> tuple[dict[str, Any], bool]:
        # An unchanged fingerprint after the solve means the flowsheet did not re-solve.
        before = self._result_fingerprint()
        self.write_fallbacks: list[str] = []   # set points of this run written through CellValue

        self.solver.CanSolve = False

        # A set point that cannot be written would leave the previous one in place; that is an error, not a reject.
        data_sheet = self.tags.spreadsheet_data
        set_points = [("A1", coker_flow_m3_h, "m3/h"), ("A2", temp_c, "C"), ("A3", pressure_kpa, "kPa"),
                      ("A4", h2_flow_kgmole_h, "kgmole/h")]
        if tail_split is not None:   # J1 is the TEE-100 flow ratio of Tail gas
            set_points.append(("J1", tail_split, None))
        for cell, value, unit in set_points:
            if not self.set_spreadsheet_cell(data_sheet, cell, value, unit):
                self.solver.CanSolve = True
                raise RuntimeError(f"set point {data_sheet}!{cell} could not be written")

        self.solver.CanSolve = True

        t0 = time.time()
        while time.time() - t0 < 1.5:
            if self.solver.IsSolving:
                break
            time.sleep(0.05)

        settled = self.wait_for_convergence(
            idle_timeout=idle_timeout,
            stability_window=stability_window,
            inconsistent_timeout=inconsistent_timeout,
            heartbeat_interval=heartbeat_interval,
            previous=before if require_change else None,
            stale_timeout=stale_timeout,
        )

        time.sleep(0.3)

        after = self._result_fingerprint()
        # A retry of the same set points may legitimately return the same cells.
        moved = (after != before or not require_change) and any(v is not None for v in after)
        if settled and not moved:
            logger.warning("results identical to the previous run; the flowsheet did not re-solve")
        is_converged = settled and moved

        def concentration(cell: str, unit: str) -> float | None:
            return self.get_spreadsheet_cell(data_sheet, cell, unit)

        # B: reactor inlet and effluent quality.
        feed_s = concentration("B1", "ppm")
        prod_s = concentration("B2", "ppm")
        feed_basic_n = concentration("B3", "ppmwt")
        feed_n = concentration("B4", "ppmwt")
        prod_basic_n = concentration("B5", "ppmwt")
        prod_n = concentration("B6", "ppmwt")
        # Reactor olefins are wt % with no convertible unit; the specification uses G4 (vol %).
        feed_olefins = self.get_spreadsheet_cell(data_sheet, "B7")
        prod_olefins = self.get_spreadsheet_cell(data_sheet, "B8")
        feed_ron = self.get_spreadsheet_cell(data_sheet, "B9")
        prod_ron = self.get_spreadsheet_cell(data_sheet, "B10")

        # C: shaft powers and duties. D: mass flows, hydrogen sinks, fuel and reactor outlet. E: mole fractions.
        coker_pump_kw = self.get_spreadsheet_cell(data_sheet, "C1", "kW")
        sr_pump_kw = self.get_spreadsheet_cell(data_sheet, "C2", "kW")
        wash_pump_kw = self.get_spreadsheet_cell(data_sheet, "C3", "kW")
        make_up_cooler_kw = self.get_spreadsheet_cell(data_sheet, "C4", "kW")
        make_up_comp_kw = self.get_spreadsheet_cell(data_sheet, "C5", "kW")
        comp_kw = self.get_spreadsheet_cell(data_sheet, "C6", "kW")
        ac100_duty_kj_h = self.get_spreadsheet_cell(data_sheet, "C7", "kJ/h")
        ac100_duty_kw = None if ac100_duty_kj_h is None else ac100_duty_kj_h / 3600.0
        fh_duty_kw = self.get_spreadsheet_cell(data_sheet, "C8", "kW")

        m_in = self.get_spreadsheet_cell(data_sheet, "D1", "kg/h")
        m_out = self.get_spreadsheet_cell(data_sheet, "D2", "kg/h")
        make_up_molar = self.get_spreadsheet_cell(data_sheet, "D3", "kgmole/h")
        recycle_molar = self.get_spreadsheet_cell(data_sheet, "D4", "kgmole/h")
        # D5 is the total separator gas.
        separator_gas_molar = self.get_spreadsheet_cell(data_sheet, "D5", "kgmole/h")
        water_h2_molar = self.get_spreadsheet_cell(data_sheet, "D6", "kgmole/h")
        fuel_kg_h = self.get_spreadsheet_cell(data_sheet, "D7", "kg/h")
        fuel_sm3_h = self.get_spreadsheet_cell(data_sheet, "D8", "STD_m3/h")
        fuel_lhv = self.get_spreadsheet_cell(data_sheet, "D9", "kJ/kg")
        outlet_temp = self.get_spreadsheet_cell(data_sheet, "D10", "C")
        outlet_press = self.get_spreadsheet_cell(data_sheet, "D11", "kPa")
        naphtha_h2_molar = self.get_spreadsheet_cell(data_sheet, "D12", "kgmole/h")

        y_h2_in = self.get_spreadsheet_cell(data_sheet, "E1")
        y_h2_out = self.get_spreadsheet_cell(data_sheet, "E2")
        y_h2s_out = self.get_spreadsheet_cell(data_sheet, "E3")
        y_h2_rec = self.get_spreadsheet_cell(data_sheet, "E4")

        # H2/HC and LHSV as HYSYS computes them.
        calc_sheet = self.tags.spreadsheet_calculations
        h2_hc_calc = self.get_spreadsheet_cell(calc_sheet, "B2")
        lhsv_calc = self.get_spreadsheet_cell(calc_sheet, "C2")

        # The air cooler reports a negative duty and the heater a positive one; a reversed sign is a mis-wired cell.
        duty_signs_ok = True
        for value, want_negative, label in ((ac100_duty_kw, True, "AC-100"), (fh_duty_kw, False, "FH-100")):
            if value is not None and (value > 0) == want_negative and value != 0.0:
                logger.warning("%s duty has the wrong sign (%.1f kW); check which cell points at which unit",
                               label, value)
                duty_signs_ok = False
        ac100_duty_kw = None if ac100_duty_kw is None else abs(ac100_duty_kw)
        ac100_duty_kj_h = None if ac100_duty_kj_h is None else abs(ac100_duty_kj_h)
        fh_duty_kw = None if fh_duty_kw is None else abs(fh_duty_kw)

        data = {
            "outlet_temp_c": outlet_temp,
            "outlet_pressure_kpa": outlet_press,
            "q_coker_kw": coker_pump_kw,
            "q_sr_kw": sr_pump_kw,
            "q_wash_water_kw": wash_pump_kw,
            "qc1_kw": comp_kw,
            "ac100_duty_kw": ac100_duty_kw,
            "ac100_duty_kj_h": ac100_duty_kj_h,
            "fh100_duty_kw": fh_duty_kw,
            "fuel_gas_mass_flow_kg_h": fuel_kg_h,
            "fuel_gas_std_flow_sm3_h": fuel_sm3_h,
            "fuel_gas_mass_lhv_kj_kg": fuel_lhv,
            "make_up_compressor_power_kw": make_up_comp_kw,
            "make_up_cooler_duty_kw": make_up_cooler_kw,
            "make_up_h2_molar_flow_kgmole_h": make_up_molar,
            "recycle_gas_molar_flow_kgmole_h": recycle_molar,
            "separator_gas_molar_flow_kgmole_h": separator_gas_molar,
            "sour_water_h2_molar_flow_kgmole_h": water_h2_molar,
            "naphtha_h2_molar_flow_kgmole_h": naphtha_h2_molar,
            "duty_signs_ok": duty_signs_ok,
            "mass_in_kg_h": m_in,
            "mass_out_kg_h": m_out,
            "feed_sulfur_ppm": feed_s,
            "product_sulfur_ppm": prod_s,
            "feed_nitrogen_ppm": feed_n,
            "product_nitrogen_ppm": prod_n,
            "feed_basic_nitrogen_ppm": feed_basic_n,
            "product_basic_nitrogen_ppm": prod_basic_n,
            "reactor_inlet_olefin_wt_pct": feed_olefins,
            "reactor_effluent_olefin_wt_pct": prod_olefins,
            "feed_octane": feed_ron,
            "product_octane": prod_ron,
            "y_h2_in": y_h2_in,
            "y_h2_out": y_h2_out,
            "y_h2s_out": y_h2s_out,
            "y_h2_rec": y_h2_rec,
            "h2_hc_ratio_calc": h2_hc_calc,
            "lhsv_calc": lhsv_calc,
        }
        data.update(self.read_cells({**ExtendedCells.per_run(), **ExtendedCells.recorded}))
        # A set point that landed in another unit shows up as a read-back difference.
        diffs = []
        for cell, value, unit in set_points:
            back = self.get_spreadsheet_cell(data_sheet, cell, unit)
            if back is not None and value:
                diffs.append(abs(back - value) / abs(value))
        data["set_point_fallbacks"] = ";".join(self.write_fallbacks) or None
        data["set_point_readback_max_rel_diff"] = max(diffs) if diffs else None
        return data, is_converged

    def read_cells(self, cells: dict[str, tuple[str, str | None]]) -> dict[str, float | None]:
        sheet = self.tags.spreadsheet_data
        out: dict[str, float | None] = {}
        for name, (cell, unit) in cells.items():
            if unit == "wt%":
                value = self.get_spreadsheet_cell(sheet, cell, "%")
                out[name] = None if value is None else value * 1.0e4
            else:
                out[name] = self.get_spreadsheet_cell(sheet, cell, unit)
        return out


# Turns raw readings into a record and decides whether it may enter the corpus; the reasons go to the rejects file.
class DatasetAuditor:
    def __init__(self, constants: ProcessConstants, require_extended: bool = False) -> None:
        self.constants = constants
        self.require_extended = require_extended
        self.last_reasons: list[str] = []

    # The blend is vol % of the total charge; the H2 set point follows from H2/HC.
    def calculate_inputs(self, coker_pct: int, ratio_h2_hc: float, t_in: float, p_kpa: float,
                         purity_target: float) -> dict[str, Any]:
        coker_pct_int = int(coker_pct)
        coker_flow = self.constants.sr_flow_baseline_m3_h * (coker_pct_int / (100.0 - coker_pct_int))
        total_feed = self.constants.sr_flow_baseline_m3_h + coker_flow
        h2_stdm3 = total_feed * ratio_h2_hc
        h2_flow_kgmole = h2_stdm3 / self.constants.standard_molar_volume_sm3_kmol

        return {
            "coker_percent": coker_pct_int,
            "coker_flow_m3_h": float(coker_flow),
            "sr_flow_m3_h": float(self.constants.sr_flow_baseline_m3_h),
            "total_feed_m3_h": float(total_feed),
            "h2_stdm3_h": float(h2_stdm3),
            "h2_flow_kgmole_h": float(h2_flow_kgmole),
            "inlet_temp_c": float(t_in),
            "reactor_pressure_kpa": float(p_kpa),
            "recycle_h2_purity_target": float(purity_target),
        }

    # A missing reading is a rejection, not a pass.
    def _validate_physics(
        self,
        mb_error: float | None,
        delta_t: float | None,
        t_out: float | None,
        ron_loss: float | None,
        raw: dict[str, Any],
        is_converged: bool,
        pumps_complete: bool,
        furnace_ok: bool,
        energy_complete: bool,
        reasons: list[str],
    ) -> bool:
        c = self.constants
        # The mass balance is recorded, not gated; convergence comes from the solver state.
        if mb_error is None:
            reasons.append("mass flows unreadable")
        if delta_t is None:
            reasons.append("bed temperature rise unreadable")
        elif delta_t < 0.0:
            reasons.append(f"bed temperature rise negative ({delta_t:.1f} C)")
        if t_out is None:
            reasons.append("outlet temperature unreadable")
        elif t_out > c.max_outlet_temp_c:
            reasons.append(f"outlet temperature {t_out:.1f} C above {c.max_outlet_temp_c:.0f} C")
        if raw.get("product_sulfur_ppm") is None and raw.get("product_octane") is None:
            reasons.append("no product quality read at all")
        if ron_loss is None:
            reasons.append("octane unreadable")
        for key, label in (("make_up_h2_molar_flow_kgmole_h", "make-up gas (D3)"),
                           ("separator_gas_molar_flow_kgmole_h", "separator gas (D5)")):
            if raw.get(key) is None:
                reasons.append(f"{label} unreadable")
        if not is_converged:
            reasons.append("flowsheet did not converge")
        if not pumps_complete:
            reasons.append("a shaft power could not be read")
        if not furnace_ok and not reasons:
            reasons.append("a duty has the wrong sign: check which cell points at which unit")
        if not energy_complete:
            reasons.append("energy total incomplete")
        return not reasons

    def evaluate_record(
        self,
        sample_id: int,
        inputs: dict[str, Any],
        raw: dict[str, Any],
        is_converged: bool,
    ) -> SimulationRecord:
        total_feed = inputs["total_feed_m3_h"]

        lhsv_reported = raw.get("lhsv_calc")
        lhsv = round(float(lhsv_reported), 4) if lhsv_reported is not None else None

        h2_hc_reported = raw.get("h2_hc_ratio_calc")
        h2_hc = round(float(h2_hc_reported), 2) if h2_hc_reported is not None else None

        f_oct, p_oct = raw.get("feed_octane"), raw.get("product_octane")
        ron_loss = round(f_oct - p_oct, 4) if (f_oct is not None and p_oct is not None) else None

        t_in, t_out = inputs["inlet_temp_c"], raw.get("outlet_temp_c")
        delta_t = round(t_out - t_in, 4) if (t_out is not None and t_in is not None) else None

        p_in = raw.get("reactor_inlet_pressure_kpa")
        p_out = raw.get("outlet_pressure_kpa")
        delta_p = round(p_in - p_out, 4) if (p_in is not None and p_out is not None) else None

        # The fan is not simulated; its power follows from the cooler duty.
        ac100_duty = raw.get("ac100_duty_kw")
        ac100_duty_kj_h = raw.get("ac100_duty_kj_h")
        ac100_fan = (round(ac100_duty_kj_h * self.constants.air_cooler_fan_kw_per_kj_h, 2)
                     if ac100_duty_kj_h is not None else None)

        comp_kw = raw.get("qc1_kw")
        make_up_comp_kw = raw.get("make_up_compressor_power_kw")
        electrical = [raw.get("q_coker_kw"), raw.get("q_sr_kw"), raw.get("q_wash_water_kw"),
                      comp_kw, make_up_comp_kw, ac100_fan]
        pumps_complete = all(v is not None for v in electrical)
        w_elec_total = round(sum(v for v in electrical if v is not None), 2)

        fh_duty_kw = raw.get("fh100_duty_kw")
        fuel_kg_h = raw.get("fuel_gas_mass_flow_kg_h")
        fuel_sm3_h = raw.get("fuel_gas_std_flow_sm3_h")
        fuel_lhv = raw.get("fuel_gas_mass_lhv_kj_kg")

        # Bought energy = fuel (mass flow x LHV) + shaft powers; adding duties would count heat twice.
        fuel_chem_gj_h = round((fuel_kg_h * fuel_lhv) / 1e6, 4) if (fuel_kg_h and fuel_lhv) else None
        q_furnace_fuel = round((fuel_kg_h * fuel_lhv) / 3600.0, 2) if (fuel_kg_h and fuel_lhv) else None
        furnace_eff_pct = (
            round(((fh_duty_kw * 3600.0) / (fuel_kg_h * fuel_lhv)) * 100.0, 2)
            if (fuel_kg_h and fuel_lhv and fuel_kg_h > 0 and fuel_lhv > 0 and fh_duty_kw)
            else None
        )
        co2_rate = round(fuel_chem_gj_h * self.constants.co2_emission_factor_kg_per_gj, 2) if fuel_chem_gj_h else None
        e_total = round(w_elec_total + q_furnace_fuel, 2) if q_furnace_fuel is not None else None

        # Make-up replaces consumption plus purge, sour-water and naphtha losses.
        make_up_gas = raw.get("make_up_h2_molar_flow_kgmole_h")
        y_make_up = raw.get("make_up_h2_mole_fraction")
        make_up = (round(make_up_gas * y_make_up, 4)
                   if (make_up_gas is not None and y_make_up is not None) else None)
        recycle = raw.get("recycle_gas_molar_flow_kgmole_h")
        separator_gas = raw.get("separator_gas_molar_flow_kgmole_h")
        # D5 - D4 is not the purge: D4 sits behind the stream cutter on another component basis.
        purge_gas_read = raw.get("purge_gas_kgmole_h")
        purge_gas = round(purge_gas_read, 4) if purge_gas_read is not None else None
        purge_read = raw.get("purge_h2_kgmole_h")
        purge = round(purge_read, 4) if purge_read is not None else None
        water_h2 = raw.get("sour_water_h2_molar_flow_kgmole_h")
        naphtha_h2 = raw.get("naphtha_h2_molar_flow_kgmole_h")
        sinks = (purge, water_h2, naphtha_h2)
        h2_loss = round(sum(sinks), 4) if all(v is not None for v in sinks) else None
        chem_h2 = round(make_up - h2_loss, 4) if (make_up is not None and h2_loss is not None) else None

        # Consumption across the reactor; a gap to make-up minus losses is a loss the sheet does not read.
        h2_in, h2_out = raw.get("reactor_inlet_h2_kgmole_h"), raw.get("reactor_outlet_h2_kgmole_h")
        reactor_h2 = round(h2_in - h2_out, 4) if (h2_in is not None and h2_out is not None) else None
        h2_balance_error = (round(abs(chem_h2 - reactor_h2) / h2_in, 6)
                            if (chem_h2 is not None and reactor_h2 is not None and h2_in) else None)

        y_h2_in = raw.get("y_h2_in")
        y_h2_out = raw.get("y_h2_out")
        y_h2s_out = raw.get("y_h2s_out")
        y_h2_rec = raw.get("y_h2_rec")

        p_h2_in = round(y_h2_in * p_in, 4) if (y_h2_in is not None and p_in is not None) else None
        p_h2_out = round(y_h2_out * p_out, 4) if (y_h2_out is not None and p_out is not None) else None
        p_h2s_out = round(y_h2s_out * p_out, 4) if (y_h2s_out is not None and p_out is not None) else None

        m_in, m_out = raw.get("mass_in_kg_h"), raw.get("mass_out_kg_h")
        mb_error = abs((m_in - m_out) / m_in) if (m_in and m_out and m_in > 0) else None

        reasons: list[str] = []
        if not raw.get("duty_signs_ok", True):
            reasons.append("AC-100 or FH-100 duty has the wrong sign")
        envelope_ok = True
        for key, (low, high) in self.constants.VALUE_ENVELOPES.items():
            value = raw.get(key)
            if value is not None and not (low <= value <= high):
                logger.warning("%s = %.4g is outside the plausible range %g to %g", key, value, low, high)
                reasons.append(f"{key}={value:.4g} outside {low:g}..{high:g}")
                envelope_ok = False
        # More hydrogen than gas in the purge means I5 or J2 points at another stream.
        if purge_read is not None and purge_gas_read is not None and purge_read > purge_gas_read:
            reasons.append(f"purge H2 ({purge_read:.1f}) exceeds Tail gas ({purge_gas:.1f} kgmole/h): check I5, J2")
            envelope_ok = False
        if raw.get("purge_converged") is False and is_converged:
            reasons.append(f"purge did not reach its target purity {inputs['recycle_h2_purity_target']:.3f} "
                           f"(reached {raw.get('recycle_h2_purity_tee')})")
            envelope_ok = False
        rcy_in, rcy_out = raw.get("rcy_inlet_h2_kgmole_h"), raw.get("rcy_outlet_h2_kgmole_h")
        if rcy_in and rcy_out is not None and abs(rcy_in - rcy_out) / rcy_in > self.constants.recycle_closure_limit:
            reasons.append(f"recycle loop did not converge (H2 in {rcy_in:.1f}, out {rcy_out:.1f} kgmole/h)")
            envelope_ok = False
        if chem_h2 is not None and chem_h2 <= 0.0:
            logger.warning("chemical hydrogen consumption %.1f kmol/h is not positive; the balance does not close",
                           chem_h2)
            reasons.append(f"chemical H2 consumption not positive ({chem_h2:.1f} kgmole/h)")
            envelope_ok = False

        if self.require_extended:
            missing = [name for name in ExtendedCells.per_run() if raw.get(name) is None]
            if missing:
                reasons.append("extended cells unreadable: " + ", ".join(missing))
                envelope_ok = False

        lo, hi = self.constants.furnace_efficiency_bounds_pct
        furnace_ok = furnace_eff_pct is None or lo <= furnace_eff_pct <= hi
        if not furnace_ok:
            logger.warning("furnace efficiency %.1f %% is outside %.0f-%.0f %%; check the heating-value basis",
                           furnace_eff_pct, lo, hi)
            reasons.append(f"furnace efficiency {furnace_eff_pct:.1f} % outside {lo:.0f}-{hi:.0f} %")
        is_valid = self._validate_physics(
            mb_error, delta_t, t_out, ron_loss, raw, is_converged, pumps_complete,
            furnace_ok and bool(raw.get("duty_signs_ok", True)) and envelope_ok,
            energy_complete=e_total is not None,
            reasons=reasons,
        )
        self.last_reasons = reasons

        return SimulationRecord(
            sample_id=sample_id,
            coker_blend_ratio_pct=int(inputs["coker_percent"]),
            coker_feed_flow_m3_h=round(inputs["coker_flow_m3_h"], 4),
            total_liquid_feed_flow_m3_h=round(total_feed, 4),
            reactor_inlet_temperature_c=round(inputs["inlet_temp_c"], 4),
            reactor_operating_pressure_kpa=round(inputs["reactor_pressure_kpa"], 4),
            hydrogen_feed_molar_flow_kgmole_h=round(inputs["h2_flow_kgmole_h"], 4),
            hydrogen_feed_std_flow_sm3_h=round(inputs["h2_stdm3_h"], 4),
            liquid_hourly_space_velocity_h1=lhsv,
            hydrogen_to_hydrocarbon_ratio_sm3_m3=h2_hc,
            make_up_h2_molar_flow_kgmole_h=round(make_up_gas, 4) if make_up_gas is not None else None,
            make_up_h2_contained_kgmole_h=make_up,
            recycle_gas_molar_flow_kgmole_h=round(recycle, 4) if recycle is not None else None,
            separator_gas_molar_flow_kgmole_h=round(separator_gas, 4) if separator_gas is not None else None,
            purge_gas_molar_flow_kgmole_h=purge_gas,
            purge_share_of_separator_gas=(round(purge_gas / separator_gas, 5)
                                          if (purge_gas is not None and separator_gas) else None),
            purge_h2_molar_flow_kgmole_h=purge,
            sour_water_h2_molar_flow_kgmole_h=round(water_h2, 4) if water_h2 is not None else None,
            naphtha_h2_molar_flow_kgmole_h=round(naphtha_h2, 4) if naphtha_h2 is not None else None,
            chemical_hydrogen_consumption_kgmole_h=chem_h2,
            hydrogen_loss_kgmole_h=h2_loss,
            feed_sulfur_concentration_ppm=raw.get("feed_sulfur_ppm"),
            product_sulfur_concentration_ppm=raw.get("product_sulfur_ppm"),
            feed_nitrogen_concentration_ppm=raw.get("feed_nitrogen_ppm"),
            product_nitrogen_concentration_ppm=raw.get("product_nitrogen_ppm"),
            feed_basic_nitrogen_concentration_ppm=raw.get("feed_basic_nitrogen_ppm"),
            product_basic_nitrogen_concentration_ppm=raw.get("product_basic_nitrogen_ppm"),
            reactor_inlet_olefin_content_wt_pct=raw.get("reactor_inlet_olefin_wt_pct"),
            reactor_effluent_olefin_content_wt_pct=raw.get("reactor_effluent_olefin_wt_pct"),
            feed_research_octane_number=f_oct,
            product_research_octane_number=p_oct,
            research_octane_number_loss=ron_loss,
            reactor_outlet_temperature_c=t_out,
            reactor_bed_temperature_rise_c=delta_t,
            reactor_outlet_pressure_kpa=p_out,
            reactor_bed_pressure_drop_kpa=delta_p,
            coker_feed_pump_power_kw=raw.get("q_coker_kw"),
            straight_run_pump_power_kw=raw.get("q_sr_kw"),
            wash_water_pump_power_kw=raw.get("q_wash_water_kw"),
            recycle_gas_compressor_power_kw=comp_kw,
            make_up_compressor_power_kw=make_up_comp_kw,
            make_up_cooler_duty_kw=raw.get("make_up_cooler_duty_kw"),
            air_cooler_heat_duty_kw=ac100_duty,
            air_cooler_fan_power_kw=ac100_fan,
            fired_heater_absorbed_duty_kw=fh_duty_kw,
            fuel_gas_mass_flow_kg_h=round(fuel_kg_h, 2) if fuel_kg_h is not None else None,
            fuel_gas_std_flow_sm3_h=round(fuel_sm3_h, 2) if fuel_sm3_h is not None else None,
            fuel_gas_mass_lhv_kj_kg=fuel_lhv,
            fuel_chemical_energy_rate_gj_h=fuel_chem_gj_h,
            furnace_thermal_efficiency_pct=furnace_eff_pct,
            co2_emissions_rate_kg_h=co2_rate,
            total_electrical_power_kw=w_elec_total,
            furnace_fuel_energy_duty_kw=q_furnace_fuel,
            total_energy_consumption_kw=e_total,
            inlet_hydrogen_mole_fraction=y_h2_in,
            outlet_hydrogen_mole_fraction=y_h2_out,
            outlet_h2s_mole_fraction=y_h2s_out,
            recycle_hydrogen_mole_fraction=y_h2_rec,
            inlet_hydrogen_partial_pressure_kpa=p_h2_in,
            outlet_hydrogen_partial_pressure_kpa=p_h2_out,
            outlet_h2s_partial_pressure_kpa=p_h2s_out,
            reactor_mass_balance_error_fraction=float(f"{mb_error:.6e}") if mb_error is not None else None,
            simulation_converged_status=is_converged,
            thermodynamic_validity_status=is_valid,
            fresh_feed_sulfur_concentration_ppm=raw.get("fresh_feed_sulfur_ppm"),
            fresh_feed_nitrogen_concentration_ppm=raw.get("fresh_feed_nitrogen_ppm"),
            fresh_feed_basic_nitrogen_concentration_ppm=raw.get("fresh_feed_basic_nitrogen_ppm"),
            fresh_feed_olefin_content_vol_pct=raw.get("fresh_feed_olefin_vol_pct"),
            fresh_feed_research_octane_number=raw.get("fresh_feed_octane"),
            fresh_feed_std_density_kg_m3=raw.get("fresh_feed_std_density_kg_m3"),
            liquid_product_sulfur_concentration_ppm=raw.get("liquid_product_sulfur_ppm"),
            liquid_product_nitrogen_concentration_ppm=raw.get("liquid_product_nitrogen_ppm"),
            liquid_product_basic_nitrogen_concentration_ppm=raw.get("liquid_product_basic_nitrogen_ppm"),
            liquid_product_olefin_content_vol_pct=raw.get("liquid_product_olefin_vol_pct"),
            liquid_product_research_octane_number=raw.get("liquid_product_octane"),
            make_up_h2_mole_fraction=y_make_up,
            reactor_h2_consumption_kgmole_h=reactor_h2,
            hydrogen_balance_error_fraction=h2_balance_error,
            reactor_inlet_pressure_kpa=p_in,
            liquid_product_std_density_kg_m3=raw.get("liquid_product_std_density_kg_m3"),
            liquid_product_std_volume_flow_m3_h=raw.get("liquid_product_std_volume_flow_m3_h"),
            sour_water_flow_mmscfd=raw.get("sour_water_flow_mmscfd"),
            rcy_inlet_h2_kgmole_h=raw.get("rcy_inlet_h2_kgmole_h"),
            rcy_outlet_h2_kgmole_h=raw.get("rcy_outlet_h2_kgmole_h"),
            tail_gas_split_fraction=raw.get("tail_gas_split_fraction"),
            purge_to_make_up_h2_ratio=raw.get("purge_to_make_up_h2_ratio"),
            purge_iterations=raw.get("purge_iterations"),
            recycle_h2_purity_target=inputs["recycle_h2_purity_target"],
            recycle_h2_purity_tee=raw.get("recycle_h2_purity_tee"),
            solve_attempts=raw.get("solve_attempts"),
            set_point_fallbacks=raw.get("set_point_fallbacks"),
            set_point_readback_max_rel_diff=raw.get("set_point_readback_max_rel_diff"),
        )


# Builds the design, drives HYSYS point by point and writes the CSV as it goes.
class DatasetGenerator:
    def __init__(self, tags: FlowsheetTags, constants: ProcessConstants, config: SamplingConfig) -> None:
        self.tags = tags
        self.constants = constants
        self.config = config
        self.auditor = DatasetAuditor(constants, require_extended=config.require_extended_cells)

    # Continuous design axes in the order of the unit-cube columns.
    def _axes(self) -> dict[str, tuple[float, float]]:
        c = self.config
        return {"h2_hc_ratio_stdm3_m3": c.h2_hc_bounds, "inlet_temp_c": c.temp_bounds,
                "reactor_pressure_kpa": c.pressure_bounds, "recycle_h2_purity_target": c.purity_bounds}

    # Each slice is a Latin hypercube on per_slice levels and the union one on n levels. Levels are permuted
    # independently per column, or the columns come out correlated.
    def _sliced_latin_hypercube(self, per_slice: int, rng: np.random.Generator) -> np.ndarray:
        n_slices = self.config.coker_bounds[1] - self.config.coker_bounds[0] + 1
        n = n_slices * per_slice
        dims = len(self._axes())
        unit = np.empty((n, dims))
        for j in range(dims):
            blocks = np.arange(n).reshape(per_slice, n_slices).copy()
            for k in range(per_slice):
                blocks[k] = rng.permutation(blocks[k])
            for i in range(n_slices):
                levels = rng.permutation(blocks[:, i])
                unit[i * per_slice:(i + 1) * per_slice, j] = (levels + rng.random(per_slice)) / n
        return unit

    def _select_design(self, per_slice: int) -> np.ndarray:
        cap = self.config.max_within_slice_correlation
        best: tuple[float, np.ndarray] | None = None
        best_any: tuple[float, np.ndarray] | None = None
        n_slices = self.config.coker_bounds[1] - self.config.coker_bounds[0] + 1
        pair = np.triu_indices(len(self._axes()), 1)
        for trial in range(self.config.design_candidates):
            unit = self._sliced_latin_hypercube(per_slice, np.random.default_rng(self.config.random_seed + trial))
            maximin = float(pdist(unit).min())
            worst_corr = max(
                float(np.abs(np.corrcoef(unit[i * per_slice:(i + 1) * per_slice].T)[pair]).max())
                for i in range(n_slices)
            )
            if best_any is None or maximin > best_any[0]:
                best_any = (maximin, unit)
            if worst_corr <= cap and (best is None or maximin > best[0]):
                best = (maximin, unit)
        if best is None:
            logger.warning("no candidate met the within-slice correlation cap of %.2f; using the best maximin design",
                           cap)
            best = best_any  # type: ignore[assignment]
        assert best is not None
        return best[1]

    @staticmethod
    def _nearest_neighbour_path(points: np.ndarray, start: int = 0) -> list[int]:
        n = len(points)
        if n == 0:
            return []
        remaining = set(range(n))
        order = [start]
        remaining.discard(start)
        current = points[start]
        while remaining:
            candidates = np.fromiter(remaining, dtype=int)
            nearest = int(candidates[np.argmin(((points[candidates] - current) ** 2).sum(axis=1))])
            order.append(nearest)
            remaining.discard(nearest)
            current = points[nearest]
        return order

    # HYSYS starts each solve from the previous one, so points are visited slice by slice along a nearest-neighbour
    # path. The order changes convergence, not the design.
    def _continuation_order(self, unit: np.ndarray, per_slice: int) -> list[int]:
        order: list[int] = []
        previous_end: np.ndarray | None = None
        n_slices = len(unit) // per_slice
        for i in range(n_slices):
            base = i * per_slice
            block = unit[base:base + per_slice]
            start = 0 if previous_end is None else int(np.argmin(((block - previous_end) ** 2).sum(axis=1)))
            local = self._nearest_neighbour_path(block, start)
            order.extend(base + j for j in local)
            previous_end = block[local[-1]]
        return order

    def design_size(self) -> tuple[int, int]:
        n_slices = self.config.coker_bounds[1] - self.config.coker_bounds[0] + 1
        per_slice = max(1, round(self.config.num_samples / n_slices))
        return per_slice, per_slice * n_slices

    def generate_doe_points(self) -> list[dict[str, Any]]:
        per_slice, total = self.design_size()
        coker_min = self.config.coker_bounds[0]
        unit = self._select_design(per_slice)
        order = self._continuation_order(unit, per_slice)

        # Six decimals keep every stratum distinct; the narrowest (purity) is 0.15 / 3999 wide.
        points: list[dict[str, Any]] = []
        for idx in order:
            point: dict[str, Any] = {"coker_percent": coker_min + idx // per_slice}
            for (name, (lo, hi)), u in zip(self._axes().items(), unit[idx]):
                point[name] = round(float(lo + u * (hi - lo)), 6)
            points.append(point)
        assert len(points) == total
        return points

    # Stored with the resume index; a changed design, constant or cell map refuses the resume.
    def design_fingerprint(self, doe_points: list[dict[str, Any]]) -> str:
        payload = {
            "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(self.config).items()},
            "constants": asdict(self.constants),
            "extended_cells": {**ExtendedCells.per_run(), **ExtendedCells.charge_streams, **ExtendedCells.recorded},
            "design": doe_points,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()

    # Purity on the tee (I5 / J2); E4 behind the recycle block is the fallback when either is unread.
    @staticmethod
    def tee_purity(raw: dict[str, Any]) -> float | None:
        h2, gas = raw.get("purge_h2_kgmole_h"), raw.get("purge_gas_kgmole_h")
        if h2 is not None and gas:
            return h2 / gas
        return raw.get("y_h2_rec")

    # The purity odds p / (1 - p) rise with the split close to a power law, so the split is found by secant steps
    # on log odds against log split, kept inside the bracket of splits that gave too little and too much purity.
    # The first split scales the last good point's split to the new target; a retry starts from the safe split.
    def solve_point(self, hysys: HysysDirectController, inputs: dict[str, Any],
                    retry: bool = False) -> tuple[dict[str, Any], bool]:
        c = self.constants
        lo, hi = c.tail_split_bounds
        target = inputs["recycle_h2_purity_target"]
        target_odds = target / (1.0 - target)
        last = None if retry else getattr(self, "_last_odds", None)
        split = c.tail_split_start if last is None else min(max(last[0] * target_odds / last[1], lo), hi)
        tried: list[tuple[float, float]] = []
        below = above = None   # splits that gave a purity under and over the target
        raw: dict[str, Any] = {}
        converged, reached, purity, solves = False, False, None, 0
        for solves in range(1, c.max_purge_solves + 1):
            # The first solve of a point changes T, P, H2 and blend, so its results must move or HYSYS did not solve.
            # A J1 change alone may leave them as they are: a purge step smaller than the recycle tolerance does not
            # make HYSYS iterate the loop again, and that state is converged.
            fresh = solves == 1 and not (retry and split == getattr(self, "_last_split", None))
            raw, converged = hysys.execute_simulation(
                coker_flow_m3_h=inputs["coker_flow_m3_h"], temp_c=inputs["inlet_temp_c"],
                pressure_kpa=inputs["reactor_pressure_kpa"], h2_flow_kgmole_h=inputs["h2_flow_kgmole_h"],
                idle_timeout=self.config.idle_timeout_sec, stability_window=self.config.stability_window_sec,
                inconsistent_timeout=self.config.inconsistent_timeout_sec,
                heartbeat_interval=self.config.heartbeat_interval_sec,
                tail_split=split, require_change=fresh, stale_timeout=self.config.stale_timeout_sec)
            purity = self.tee_purity(raw)
            print(f"    purge solve {solves}: split {split:.5f} -> purity "
                  f"{'unread' if purity is None else f'{purity:.4f}'}{'' if converged else ' (not settled)'}",
                  flush=True)
            if not converged or purity is None or not 0.0 < purity < 1.0:
                # Too little purge can blow the loop up: reset and step back towards a split that settled.
                good = [t for t, _ in tried if t > split]
                if not good or solves == c.max_purge_solves:
                    break
                hysys.reset_solver()
                time.sleep(self.config.retry_pause_sec)   # let the reset solve finish before new set points
                below, split = split, math.sqrt(split * min(good))
                continue
            # Purity never goes below its lower bound. Less purge than the lowest split is impossible, so a purity
            # above the target there is accepted.
            if (abs(purity - target) <= c.purity_tolerance and purity >= self.config.purity_bounds[0]) or (
                    purity > target and split <= lo):
                reached = True
                break
            if solves == c.max_purge_solves:
                break
            tried.append((split, purity / (1.0 - purity)))
            if purity < target:
                below = split
            else:
                above = split
            s2, o2 = tried[-1]
            s1, o1 = tried[-2] if len(tried) > 1 else tried[-1]
            slope = 1.0
            if s1 != s2 and o1 != o2:
                slope = math.log(o2 / o1) / math.log(s2 / s1)
            slope = slope if slope > 0.0 else 1.0   # more purge always raises purity; noise gives the default
            log_nxt = math.log(s2) + math.log(target_odds / o2) / slope   # clamped before exp so it cannot overflow
            nxt = lo if log_nxt <= math.log(lo) else hi if log_nxt >= math.log(hi) else math.exp(log_nxt)
            # Light gas also leaves dissolved, so purity has a floor at zero purge. If the chord through the last two
            # solves puts that floor above the target, go straight to the lower bound.
            if purity > target and s1 != s2 and o2 + (o2 - o1) / (s2 - s1) * (lo - s2) > target_odds:
                nxt = lo
            if below is not None and above is not None and not below < nxt < above:
                nxt = math.sqrt(below * above)
            # Purge = split x separator gas, so a split step under the recycle closure limit does not make HYSYS
            # iterate the loop; such a step is lengthened unless a bound is closer.
            step = c.recycle_closure_limit
            if abs(nxt - split) < step:
                nxt = min(max(split + math.copysign(step, nxt - split), lo), hi)
            # Pinned at a bound, or back at a split already solved: the recycle cannot resolve the target finer.
            if nxt == split or any(abs(nxt - t) < 1e-12 for t, _ in tried):
                break
            split = nxt
        self._last_split = split
        # Only a good point seeds the next one; a split at the lower bound says nothing about the slope.
        if reached and split > lo:
            self._last_odds = (split, purity / (1.0 - purity))
        gas, y, purge = (raw.get("make_up_h2_molar_flow_kgmole_h"), raw.get("make_up_h2_mole_fraction"),
                         raw.get("purge_h2_kgmole_h"))
        ratio = purge / (gas * y) if None not in (gas, y, purge) and gas * y > 0.0 else None
        raw.update(tail_gas_split_fraction=round(split, 6), purge_iterations=solves, purge_converged=reached,
                   purge_to_make_up_h2_ratio=None if ratio is None else round(ratio, 6),
                   recycle_h2_purity_tee=None if purity is None else round(purity, 6),
                   solve_attempts=raw.get("solve_attempts", 1))
        return raw, converged

    RETRYABLE = ("did not converge", "unreadable", "could not be read", "did not reach its target")

    # Solves a point; a solver failure (not a physical rejection) is retried from a reset solver after a pause.
    def _solve_with_retries(self, hysys: HysysDirectController, inputs: dict[str, Any],
                            sample_id: int) -> tuple[SimulationRecord, dict[str, Any]]:
        attempts = self.config.max_solve_attempts
        for attempt in range(1, attempts + 1):
            raw, converged = self.solve_point(hysys, inputs, retry=attempt > 1)
            raw["solve_attempts"] = attempt
            record = self.auditor.evaluate_record(sample_id, inputs, raw, converged)
            if record.thermodynamic_validity_status or attempt == attempts or not any(
                    key in r for r in self.auditor.last_reasons for key in self.RETRYABLE):
                return record, raw
            print(f"  attempt {attempt}/{attempts} failed ({'; '.join(self.auditor.last_reasons)}); "
                  f"resetting and waiting {self.config.retry_pause_sec:.0f} s", flush=True)
            hysys.reset_solver()
            time.sleep(self.config.retry_pause_sec)
        return record, raw

    # Stops the campaign before the first point: coker naphtha must carry more N and S than straight run, the loop
    # must settle at the least purge and most gas, and both extreme blends must pass every gate. Highest blend
    # first, so the flowsheet is left where the design starts.
    def preflight(self, hysys: HysysDirectController) -> dict[str, Any]:
        problems: list[str] = []
        streams = hysys.read_cells(ExtendedCells.charge_streams)
        missing = [k for k, v in streams.items() if v is None]
        if missing and self.config.require_extended_cells:
            problems.append("charge-stream cells unreadable: " + ", ".join(missing))
        for prop in ("nitrogen", "sulfur"):
            sr, ck = streams.get(f"sr_naphtha_{prop}_ppm"), streams.get(f"coker_naphtha_{prop}_ppm")
            if sr is not None and ck is not None and ck <= sr:
                problems.append(f"coker naphtha {prop} {ck:g} ppm is not above straight-run {sr:g} ppm")

        def centre(bounds: tuple[float, float]) -> float:
            return 0.5 * (bounds[0] + bounds[1])

        cfg = self.config
        corner = self.auditor.calculate_inputs(cfg.coker_bounds[1], cfg.h2_hc_bounds[1], centre(cfg.temp_bounds),
                                               centre(cfg.pressure_bounds), cfg.purity_bounds[0])
        if not self._solve_with_retries(hysys, corner, 0)[0].thermodynamic_validity_status:
            problems.append(f"the loop cannot hold purity {cfg.purity_bounds[0]:g} with the most gas "
                            f"({'; '.join(self.auditor.last_reasons)}); raise purity_bounds[0]")

        solved: dict[int, SimulationRecord] = {}
        for blend in sorted(cfg.coker_bounds, reverse=True):
            inputs = self.auditor.calculate_inputs(blend, centre(cfg.h2_hc_bounds), centre(cfg.temp_bounds),
                                                   centre(cfg.pressure_bounds), centre(cfg.purity_bounds))
            record, raw = self._solve_with_retries(hysys, inputs, 0)
            # J2 / D5 must equal the split written, or J1 drives the other tee outlet.
            tail, sep = raw.get("purge_gas_kgmole_h"), raw.get("separator_gas_molar_flow_kgmole_h")
            split = raw.get("tail_gas_split_fraction")
            if (tail is not None and sep and split
                    and abs(tail / sep / split - 1.0) > self.constants.recycle_tolerance):
                problems.append(f"Tail gas / Sep_gas = {tail / sep:.4f} but J1 = {split:.4f}: J1 is not the "
                                "Tail gas flow ratio of TEE-100")
            if not record.thermodynamic_validity_status:
                problems.append(f"pre-flight point at {blend} % coker rejected: "
                                + "; ".join(self.auditor.last_reasons))
            solved[blend] = record
        fallback = sorted(getattr(hysys, "fallback_cells", set()))
        if fallback:
            problems.append("HYSYS refused the requested unit of " + ", ".join(fallback) + "; set the cell units")
        low, high = (solved[b] for b in cfg.coker_bounds)
        for label, attr in (("sulfur", "fresh_feed_sulfur_concentration_ppm"),
                            ("nitrogen", "fresh_feed_nitrogen_concentration_ppm")):
            a, b = getattr(low, attr), getattr(high, attr)
            if a is not None and b is not None and b <= a:
                problems.append(f"fresh-feed {label} does not rise with the blend ({a:g} -> {b:g} ppm)")
        if problems:
            raise RuntimeError("pre-flight failed:\n  " + "\n  ".join(problems))
        return {"charge_streams": streams,
                "preflight_points": {str(b): asdict(r) for b, r in solved.items()}}

    # Assay, HYSYS version, case-file hash, design fingerprint and pre-flight results, written once beside the CSV.
    def write_provenance(self, hysys: HysysDirectController, fingerprint: str, checks: dict[str, Any]) -> Path:
        def attribute(obj: Any, name: str) -> str | None:
            try:
                value = getattr(obj, name)
                return None if value is None else str(value)
            except COM_EXCEPTIONS:
                return None

        case_path = attribute(hysys.case, "FullName")
        case_sha = None
        if case_path and Path(case_path).is_file():
            case_sha = hashlib.sha256(Path(case_path).read_bytes()).hexdigest()
        record = {
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "assay": self.config.assay_name,
            "hysys_version": attribute(hysys.app, "Version"),
            "case_file": case_path,
            "case_file_sha256": case_sha,
            "design_fingerprint": fingerprint,
            "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(self.config).items()},
            "constants": asdict(self.constants),
            **checks,
        }
        path = self.config.output_path.with_name(f"{self.config.output_path.stem}_provenance.json")
        path.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
        return path

    # One design, visited once; a rejected point is recorded and not replaced.
    def run(self, hysys: HysysDirectController | None = None) -> None:
        doe_points = self.generate_doe_points()

        dummy_inputs = self.auditor.calculate_inputs(5, 75.0, 280.0, 2500.0, 0.8)
        fieldnames = list(asdict(self.auditor.evaluate_record(0, dummy_inputs, {}, False)).keys())

        progress_path = self.config.output_path.with_suffix(".progress")
        rejects_path = self.config.output_path.with_name(f"{self.config.output_path.stem}_rejects.csv")

        doe_idx = 0
        valid_count = 0
        resuming = False
        fingerprint = self.design_fingerprint(doe_points)
        if self.config.resume and progress_path.exists() and self.config.output_path.exists():
            try:
                fields = progress_path.read_text().strip().split(",")
                doe_idx, valid_count = int(fields[0]), int(fields[1])
                stored = fields[2] if len(fields) > 2 else None
            except (ValueError, OSError, IndexError):
                doe_idx, valid_count, stored = 0, 0, None
            if doe_idx > 0 and stored != fingerprint:
                raise RuntimeError(
                    f"{progress_path} belongs to a different design (fingerprint {stored} != {fingerprint}); "
                    f"move the old CSV, rejects and progress files away before starting a new campaign")
            resuming = doe_idx > 0
        mode = "a" if resuming else "w"
        # A new campaign never overwrites an existing corpus.
        if not resuming and self.config.output_path.exists():
            raise RuntimeError(f"{self.config.output_path} exists and is not being resumed; move it away first")
        if hysys is None:
            hysys = HysysDirectController(self.tags)

        if not resuming:
            checks = self.preflight(hysys) if self.config.preflight else {}
            provenance = self.write_provenance(hysys, fingerprint, checks)
            print(f"pre-flight passed; provenance written to {provenance}", flush=True)

        print(f"target={self.config.num_samples} file={self.config.output_path}"
              + (f" RESUMING at point {doe_idx} with {valid_count} accepted" if resuming else ""), flush=True)

        attempt_count = doe_idx

        reject_fields = ["doe_index", "coker_percent", "h2_hc_ratio_stdm3_m3", "inlet_temp_c",
                         "reactor_pressure_kpa", "recycle_h2_purity_target", "converged", "reasons"]

        with self.config.output_path.open(mode, newline="", encoding="utf-8") as file, \
                rejects_path.open(mode, newline="", encoding="utf-8") as reject_file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            reject_writer = csv.DictWriter(reject_file, fieldnames=reject_fields)
            if not resuming:
                writer.writeheader()
                reject_writer.writeheader()

            while doe_idx < len(doe_points):
                point = doe_points[doe_idx]
                doe_idx += 1
                attempt_count += 1

                inputs = self.auditor.calculate_inputs(
                    point["coker_percent"],
                    point["h2_hc_ratio_stdm3_m3"],
                    point["inlet_temp_c"],
                    point["reactor_pressure_kpa"],
                    point["recycle_h2_purity_target"],
                )
                try:
                    record, _ = self._solve_with_retries(hysys, inputs, valid_count + 1)

                    if record.thermodynamic_validity_status:
                        valid_count += 1
                        writer.writerow(asdict(record))
                        file.flush()

                        print(
                            f"[{valid_count:05d}/{self.config.num_samples}] "
                            f"coker={record.coker_blend_ratio_pct}% "
                            f"Tin={record.reactor_inlet_temperature_c:.1f}C "
                            f"P={record.reactor_operating_pressure_kpa:.0f}kPa "
                            f"dT={record.reactor_bed_temperature_rise_c or 0:.1f}C "
                            f"purity={record.recycle_h2_purity_tee} (target {record.recycle_h2_purity_target:.3f})",
                            flush=True,
                        )
                    else:
                        reasons = "; ".join(self.auditor.last_reasons) or "unknown"
                        reject_writer.writerow({
                            "doe_index": doe_idx - 1,
                            "coker_percent": point["coker_percent"],
                            "h2_hc_ratio_stdm3_m3": point["h2_hc_ratio_stdm3_m3"],
                            "inlet_temp_c": point["inlet_temp_c"],
                            "reactor_pressure_kpa": point["reactor_pressure_kpa"],
                            "recycle_h2_purity_target": point["recycle_h2_purity_target"],
                            "converged": record.simulation_converged_status,
                            "reasons": reasons,
                        })
                        reject_file.flush()
                        print(f"[REJECT #{attempt_count}] {reasons}", file=sys.stderr, flush=True)
                        hysys.reset_solver()   # the next point starts from a clean solver
                except (RuntimeError, *COM_EXCEPTIONS) as err:
                    # Stop before the progress file moves on, so a resume repeats this point.
                    if err.args and err.args[0] in HYSYS_LOST:
                        raise RuntimeError(f"HYSYS stopped responding at point {doe_idx - 1}; restart it with the "
                                           "case open and run again to resume") from err
                    logger.error("Error at #%d: %s", attempt_count, err)
                    reject_writer.writerow({
                        "doe_index": doe_idx - 1,
                        "coker_percent": point["coker_percent"],
                        "h2_hc_ratio_stdm3_m3": point["h2_hc_ratio_stdm3_m3"],
                        "inlet_temp_c": point["inlet_temp_c"],
                        "reactor_pressure_kpa": point["reactor_pressure_kpa"],
                        "recycle_h2_purity_target": point["recycle_h2_purity_target"],
                        "converged": False,
                        "reasons": f"exception: {err}",
                    })
                    reject_file.flush()
                    hysys.reset_solver()

                progress_path.write_text(f"{doe_idx},{valid_count},{fingerprint}")
                if attempt_count % 50 == 0:
                    gc.collect()

        print(f"done: {valid_count} accepted of {attempt_count} attempted; "
              f"rejections and their reasons are in {rejects_path}", flush=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s", stream=sys.stderr)
    tags = FlowsheetTags(
        spreadsheet_data="DATA",
        spreadsheet_calculations="CALCULATIONS",
    )
    constants = ProcessConstants(sr_flow_baseline_m3_h=160.0)
    config = SamplingConfig(num_samples=4000, output_path=Path("data/hysys_dataset.csv"))
    pipeline = DatasetGenerator(tags, constants, config)
    pipeline.run()


if __name__ == "__main__":
    main()
