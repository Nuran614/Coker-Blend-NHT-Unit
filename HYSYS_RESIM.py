# pyright: reportAttributeAccessIssue=false
# HYSYS re-simulation of the surrogate optima: every point of reports_methodology/optimum_points_for_hysys.csv
# (Cell 6, step 14) is written into the DATA spreadsheet and solved with the same controller, purge search, gates
# and retries as the corpus (WINCOM.py), so a re-simulated point and a corpus run are comparable. Runs on Windows with
# the case open in HYSYS; tests/test_hysys_resim.py checks it offline. The rows go to hysys_validation_raw.csv;
# analysis/hysys_validation_results.py turns them into reports_methodology/hysys_validation_results.csv.

from __future__ import annotations

import csv
import hashlib
import logging
import platform
import sys
import traceback
from dataclasses import asdict
from pathlib import Path

# Paths are taken from this file's folder, not from the folder the run starts in (Spyder, VS Code and a double click
# each start elsewhere), and WINCOM.py is imported from the same folder.
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from WINCOM import (  # noqa: E402
    COM_EXCEPTIONS,
    HYSYS_LOST,
    DatasetGenerator,
    ExtendedCells,
    FlowsheetTags,
    HysysDirectController,
    ProcessConstants,
    SamplingConfig,
)

POINTS_NAME = "optimum_points_for_hysys.csv"
OUTPUT = HERE / "data" / "hysys_validation_raw.csv"
# An optimum fixes the purity the purge reaches, so the purge search aims closer than for the corpus (0.03).
PURITY_TOLERANCE = 0.01
MAX_PURGE_SOLVES = 8
LEAD_FIELDS = ["point_id", "point_kind", "requested_h2_flow_kgmole_h", "requested_purity", "accepted", "reasons"]


def find_points() -> Path:
    """The point file in reports_methodology/ beside this script, or beside the script itself."""
    candidates = [HERE / "reports_methodology" / POINTS_NAME, HERE / POINTS_NAME]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"{POINTS_NAME} not found; put it in one of: " + ", ".join(str(c) for c in candidates))


def read_points(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        points = list(csv.DictReader(file))
    ids = [p["point_id"] for p in points]
    if len(set(ids)) != len(ids):
        raise RuntimeError(f"{path} repeats a point_id; the results could not be matched back")
    for p in points:
        if float(p["coker_percent"]) != round(float(p["coker_percent"])):
            raise RuntimeError(f"{p['point_id']}: the flowsheet takes whole-number blends, not {p['coker_percent']}")
    return points


def done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open(newline="", encoding="utf-8") as file:
        return {row["point_id"] for row in csv.DictReader(file)}


def run(hysys: HysysDirectController | None = None, points_path: Path | None = None, output: Path = OUTPUT,
        retry_pause_sec: float = 10.0) -> None:
    points_path = find_points() if points_path is None else points_path
    points = read_points(points_path)
    constants = ProcessConstants(sr_flow_baseline_m3_h=160.0, purity_tolerance=PURITY_TOLERANCE,
                                 max_purge_solves=MAX_PURGE_SOLVES)
    # Many optima sit on the purity bound 0.70; the purge search may land just under it, so the bound gate of the
    # corpus is widened by the tolerance here, or such an optimum would be rejected while within its tolerance.
    lower, upper = SamplingConfig.purity_bounds
    config = SamplingConfig(output_path=output, retry_pause_sec=retry_pause_sec,
                            purity_bounds=(lower - PURITY_TOLERANCE, upper))
    gen = DatasetGenerator(FlowsheetTags(), constants, config)
    record_fields = list(asdict(gen.auditor.evaluate_record(0, gen.auditor.calculate_inputs(5, 75.0, 280.0, 2500.0, 0.8),
                                                             {}, False)).keys())
    finished = done_ids(output)
    if hysys is None:
        hysys = HysysDirectController(gen.tags)
    if not finished:
        # The charge streams show that the case still holds the feed of the corpus (hysys_dataset_provenance.json).
        checks = {"points_file": str(points_path),
                  "points_sha256": hashlib.sha256(points_path.read_bytes()).hexdigest(),
                  "purity_tolerance": PURITY_TOLERANCE,
                  "charge_streams": hysys.read_cells(ExtendedCells.charge_streams)}
        print(f"provenance written to {gen.write_provenance(hysys, checks['points_sha256'], checks)}", flush=True)
    todo = [p for p in points if p["point_id"] not in finished]
    print(f"{len(points)} points, {len(finished)} already in {output}, {len(todo)} to solve", flush=True)

    with output.open("a" if finished else "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=LEAD_FIELDS + record_fields)
        if not finished:
            writer.writeheader()
        for k, p in enumerate(todo, 1):
            inputs = gen.auditor.calculate_inputs(round(float(p["coker_percent"])), float(p["h2_hc_ratio_sm3_m3"]),
                                                  float(p["inlet_temp_c"]), float(p["reactor_pressure_kpa"]),
                                                  float(p["recycle_h2_purity"]))
            print(f"[{k}/{len(todo)}] {p['point_id']}: coker {inputs['coker_percent']}%, T {inputs['inlet_temp_c']:.1f} C, "
                  f"P {inputs['reactor_pressure_kpa']:.0f} kPa, H2 {inputs['h2_flow_kgmole_h']:.1f} kmol/h, "
                  f"purity {inputs['recycle_h2_purity_target']:.3f}", flush=True)
            try:
                record, _ = gen._solve_with_retries(hysys, inputs, k)
                accepted, reasons = record.thermodynamic_validity_status, "; ".join(gen.auditor.last_reasons)
            except (RuntimeError, *COM_EXCEPTIONS) as err:
                # Stop before the point is written, so the next run repeats it.
                if err.args and err.args[0] in HYSYS_LOST:
                    raise RuntimeError(f"HYSYS stopped responding at {p['point_id']}; restart it with the case open "
                                       "and run again to resume") from err
                logging.getLogger("wincom").error("%s: %s", p["point_id"], err)
                hysys.reset_solver()
                continue
            writer.writerow({"point_id": p["point_id"], "point_kind": p["point_kind"],
                             "requested_h2_flow_kgmole_h": p["h2_flow_kgmole_h"], "requested_purity": p["recycle_h2_purity"],
                             "accepted": accepted, "reasons": reasons, **asdict(record)})
            file.flush()
            print(f"    {'accepted' if accepted else 'REJECTED: ' + reasons}; S {record.liquid_product_sulfur_concentration_ppm}"
                  f" ppm, N {record.liquid_product_nitrogen_concentration_ppm} ppm, T_out {record.reactor_outlet_temperature_c}"
                  f" C, purity {record.recycle_h2_purity_tee}", flush=True)
            if not accepted:
                hysys.reset_solver()
    print(f"done: results in {output}", flush=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s", stream=sys.stderr)
    print(f"Python {platform.python_version()} on {platform.system()}; script folder {HERE}", flush=True)
    try:
        run()
    except Exception:   # noqa: BLE001  show the error and keep the window open when the script was started by a double click
        traceback.print_exc()
        input("\nThe run stopped with the error above. Copy it, then press Enter to close.")
