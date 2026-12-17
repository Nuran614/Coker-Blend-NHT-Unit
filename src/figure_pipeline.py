"""Every figure of the article, drawn from the files Cells 1-6 of ML.ipynb have written. Nothing is trained or solved
here; a figure is changed by editing src/visualization.py and running notebook Cell 7 (or make_figures.py) again.
A figure whose input files do not exist yet is skipped. The keys and file names (Figure_1_..., Figure_S1_...) are fixed
labels that the manuscript includes; they are not the figure numbers of the published article.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

FIGURE_KEYS = {
    "1": "Figure 1, parity of every output", "2": "Figure 2, Sobol' indices by coker level", "3": "Figure 3, conformal coverage",
    "4": "Figure 4, optimal operation", "5": "Figure 5, optimal specifications", "6": "Figure 6, Pareto front",
    "7": "Figure 7, energy before and after optimisation", "8": "Figure 8, HYSYS validation",
    "S1": "Figure S1, input coverage", "S2": "Figure S2, correlation matrix", "S3": "Figure S3, learning curve",
    "S4": "Figure S4, ReLU network", "S5": "Figure S5, hyperparameter search", "S6": "Figure S6, extrapolation trade-off",
    "S7": "Figure S7, SHAP of every output"
}

def hysys_id(kind: str, network: str, form: str, w: float, delta: float = float("nan")) -> str:
    """Identifier of a point sent to HYSYS (Cell 6, step 14); the results come back under the same id."""
    return f"{kind}_{network}_{form}_{int(w)}" + ("" if np.isnan(delta) else f"_d{delta:.4f}")


def draw_figures(only: Iterable[str] | None = None, png_dir: str | Path | None = None) -> None:
    """Draw the figures with keys `only` (all when None); a figure whose input files are missing is skipped.
    With png_dir, a PNG copy of each figure goes there as well."""
    import matplotlib
    import matplotlib.pyplot as plt
    import scipy
    import sklearn
    import torch

    from src import visualization as viz
    from src.config import PipelinePaths, PlotStyleConfig, ProcessConfig
    from src.data import DesignAudit, file_sha256
    from src.models import predict
    from src.optimization import catalyst_life_years, decision_bounds, hydrogen_energy_kw
    from src.serialization import load_training_history, load_training_run

    wanted = set(FIGURE_KEYS if only is None else only)
    unknown = wanted - set(FIGURE_KEYS)
    if unknown:
        raise ValueError(f"Unknown figure keys {sorted(unknown)}; the keys are {list(FIGURE_KEYS)}.")
    config, paths, style = ProcessConfig(), PipelinePaths(), PlotStyleConfig()
    style.apply_publication_style()
    reports, models_dir = Path(paths.reports_dir), Path(paths.models_dir)
    raw_path = Path(paths.raw_data_path)
    environment = {"python": sys.version.split()[0],
                   **{m.__name__: m.__version__ for m in (np, pd, scipy, sklearn, torch, matplotlib)}}
    # A full redraw starts a fresh provenance record.
    figures = viz.FigureWriter(paths.figures_dir, reports / "figure_provenance.json", min_font_pt=style.font_size_pt,
                               base_provenance={"dataset": raw_path.name, "dataset_sha256": file_sha256(raw_path),
                                                "environment": environment},
                               fresh=only is None, png_dir=png_dir)
    width = style.text_width_mm
    in_cols, out_names = list(config.input_cols), list(config.output_cols)
    display_units = dict(viz.DISPLAY_UNITS)

    def has(*files: Path) -> bool:
        missing = [str(f) for f in files if not Path(f).exists()]
        if missing:
            print(f"  skipped: missing {', '.join(missing)}")
        return not missing

    def save(fig: plt.Figure, name: str, extra: dict[str, Any]) -> None:
        figures.save(fig, name, extra)
        plt.close(fig)

    # The validated corpus of Cell 2 and the split of Cell 4.
    if not has(Path(paths.clean_data_path), models_dir / "splits.npz"):
        print("Run Cells 1-4 first: the figures need the cleaned corpus and the saved split.")
        return
    df_clean = pd.read_csv(paths.clean_data_path)
    split = np.load(models_dir / "splits.npz")
    dev_idx, test_idx = split["dev_idx"], split["test_idx"]
    df_dev = df_clean.iloc[dev_idx]
    x_dev, y_dev = df_dev[in_cols].to_numpy(float), df_dev[out_names].to_numpy(float)
    x_test = df_clean.iloc[test_idx][in_cols].to_numpy(float)
    y_test = df_clean.iloc[test_idx][out_names].to_numpy(float)
    design = DesignAudit(config)
    run = load_training_run(models_dir) if has(models_dir / "training_manifest.json") else None
    output_labels = [viz.OUTPUT_SYMBOLS[c] + (f" ({viz.OUTPUT_UNITS[c]})" if viz.OUTPUT_UNITS[c] else "")
                     for c in out_names]

    if "S1" in wanted:
        coker_grid, h2_low, h2_high = design.support_lines()
        save(viz.draw_input_coverage(
            df_clean[in_cols], in_cols, expected=design.expected_histograms(df_clean, in_cols),
            support_lines={("coker_percent", "h2_flow_kgmole_h"): [(coker_grid, h2_low), (coker_grid, h2_high)]},
            width_mm=style.input_matrix_width_mm),
            "Figure_S1_Input_Coverage", {"n": len(df_clean), "panels": "every run in each pair of inputs"})
    if "S2" in wanted:
        cols = in_cols + out_names
        pearson, spearman = df_dev[cols].corr(method="pearson"), df_dev[cols].corr(method="spearman")
        save(viz.draw_correlation_bubbles(pearson, [viz.VARIABLE_SYMBOLS[c] for c in cols], spearman=spearman,
                                          n_inputs=len(in_cols), width_mm=width),
             "Figure_S2_Correlation_Matrix", {"n": len(df_dev), "partition": "development",
                                             "pearson": pearson.round(4).to_dict(),
                                             "spearman": spearman.round(4).to_dict()})

    if "S3" in wanted and has(models_dir / "training_history.json"):
        hist = load_training_history(str(models_dir / "training_history.json"))
        save(viz.draw_learning_curves(hist, width_mm=width), "Figure_S3_Learning_Curves",
             {"relu": {k: hist[k] for k in ("best_epoch", "epochs_run", "best_val_loss") if k in hist}})
    if {"1", "S7"} & wanted and run is not None:
        # The deployed surrogate, the mean of the seeds, as in the metrics table.
        p = {"dev": predict(run.ensemble, x_dev, run.scaler_x, run.scaler_y),
             "test": predict(run.ensemble, x_test, run.scaler_x, run.scaler_y)}

        def parity_panel(k: int, col: str) -> dict[str, Any]:
            factor, unit = display_units[col]
            return {"obs_dev": factor * y_dev[:, k], "pred_dev": factor * p["dev"][:, k], "obs_test": factor * y_test[:, k],
                    "pred_test": factor * p["test"][:, k], "symbol": viz.OUTPUT_SYMBOLS[col], "unit": unit}

        if "1" in wanted:
            panels = {c: parity_panel(k, c) for k, c in enumerate(out_names)}
            save(viz.draw_parity_grid(panels, width_mm=width), "Figure_1_Parity_All_Outputs",
                 {"targets": out_names, "model": "mean of the seeds", "metrics_table": "table_holdout_metrics.csv"})
        if "S7" in wanted and has(reports / "shap_values.npz"):
            # Shapley values over the design axes (w, H2/HC, T, P, purity), coloured by the axis value of the row.
            with np.load(reports / "shap_values.npz") as arrays:
                phi, axes, values = arrays["phi_ReLU"], [str(a) for a in arrays["axes"]], arrays["values"]
            labels = [viz.DESIGN_AXIS_UNIT_LABELS[a] for a in axes]

            def shap_panel(col: str) -> dict[str, Any]:
                factor, unit = display_units[col]
                return {"phi": factor * phi[:, :, out_names.index(col)], "values": values,
                        "x_label": f"SHAP value of {viz.OUTPUT_SYMBOLS[col]}" + (f" ({unit})" if unit else "")}

            save(viz.draw_shap_beeswarm({viz.OUTPUT_SYMBOLS[c]: shap_panel(c) for c in out_names}, labels, width_mm=width),
                 "Figure_S7_SHAP_All_Outputs",
                 {"targets": out_names, "explained_rows": "holdout", "axes": axes, "values": "shap_values.npz"})
    if "S4" in wanted and run is not None:
        save(viz.draw_relu_structure({"ReLU": list(run.config["arch"])},
                                     [viz.INPUT_AXIS_LABELS[c] for c in in_cols], output_labels),
             "Figure_S4_ReLU_Network", {"hidden_layers": {"ReLU": list(run.config["arch"])}})
    if "S5" in wanted and has(reports / "hpo_relu.csv"):
        save(viz.draw_hpo_selection(pd.read_csv(reports / "hpo_relu.csv"), width_mm=width),
             "Figure_S5_Hyperparameter_Search", {"table": "hpo_relu.csv"})

    if "2" in wanted and has(reports / "sobol_by_coker.csv"):
        by_level = pd.read_csv(reports / "sobol_by_coker.csv")
        save(viz.draw_sobol_by_level(by_level[by_level.network == "ReLU"], viz.OUTPUT_SYMBOLS, width_mm=width),
             "Figure_2_Sobol_by_Coker", {"drawn": "ReLU", "indices": "sobol_by_coker.csv"})
    if "3" in wanted and has(reports / "conformal_calibration.json", reports / "conformal_coverage.csv"):
        calib = json.loads((reports / "conformal_calibration.json").read_text(encoding="utf-8"))
        alpha_k = calib["ReLU"]["alpha_k"]
        save(viz.draw_conformal_coverage(pd.read_csv(reports / "conformal_coverage.csv"), 1 - alpha_k, width_mm=width),
             "Figure_3_Conformal_Coverage", {"alpha_k": alpha_k, "coverage": "conformal_coverage.csv"})

    hysys_file = reports / "hysys_validation_results.csv"
    hysys_results = pd.read_csv(hysys_file) if hysys_file.exists() else None
    if {"4", "5", "8"} & wanted and has(reports / "optimum_by_coker_checked.csv"):
        optima = pd.read_csv(reports / "optimum_by_coker_checked.csv")
        levels = [float(w) for w in range(int(config.phys_coker_bounds[0]), int(config.phys_coker_bounds[1]) + 1)]
        flow_bounds = pd.DataFrame([{"coker_percent": w, "f_low": decision_bounds(w, config)["h2_flow_kgmole_h"][0],
                                     "f_high": decision_bounds(w, config)["h2_flow_kgmole_h"][1]} for w in levels])
        if "4" in wanted:
            save(viz.draw_optimal_operation(optima, flow_bounds, width_mm=width, pressure_bounds=config.phys_pressure_bounds,
                                            t_out_limit=config.recombination_outlet_temp_c),
                 "Figure_4_Optimal_Operation",
                 {"n_levels": len(levels), "ron_loss": "reported, not constrained"})
        if "5" in wanted:
            save(viz.draw_optimal_specifications(optima, dict(config.spec_limits), width_mm=width),
                 "Figure_5_Optimal_Specifications", {"limits": dict(config.spec_limits)})
        if "8" in wanted and hysys_results is not None:
            validation = optima.assign(point_id=[hysys_id("min_energy", a, f, w) for a, f, w in
                                                 zip(optima.network, optima.formulation, optima.coker_percent)]
                                       )[optima.specs_met].merge(hysys_results, on="point_id")
            save(viz.draw_hysys_validation(validation, dict(config.spec_limits), width_mm=width),
                 "Figure_8_HYSYS_Validation", {"points": len(validation)})
        elif "8" in wanted:
            print(f"  skipped Figure 8: missing {hysys_file}")
    if "S6" in wanted and has(reports / "extrapolation_tradeoff.csv"):
        region_rows = pd.read_csv(reports / "extrapolation_tradeoff.csv")
        region_validation = None
        if hysys_results is not None:
            micl = region_rows[(region_rows.formulation == "MICL")
                               & region_rows.status.eq("optimal")]
            ids = [hysys_id("region", a, "MICL", w, d) for a, w, d in
                   zip(micl.network, micl.coker_percent, micl.region_delta)]
            region_validation = micl.assign(point_id=ids).merge(hysys_results, on="point_id")
        save(viz.draw_extrapolation_tradeoff(region_rows, region_validation, width_mm=width),
             "Figure_S6_Extrapolation_Tradeoff",
             {"hysys_points": 0 if region_validation is None else len(region_validation)})
    if "7" in wanted and has(reports / "optimum_by_coker_checked.csv"):
        runs = pd.read_csv(paths.clean_data_path)
        runs["e_real_kw"] = runs["e_total_kw"] + hydrogen_energy_kw(runs["make_up_h2_kmol_h"],
                                                                    runs["hydrogen_loss_kmol_h"], config)
        met = runs["outlet_temp_c"] <= config.recombination_outlet_temp_c
        # The optima keep the shortest accepted cycle, so the runs they are compared with must keep it too.
        met &= catalyst_life_years(config.recombination_outlet_temp_c - runs["outlet_temp_c"],
                                   runs["reactor_pressure_kpa"], runs["recycle_h2_purity_tee"],
                                   config) >= config.minimum_cycle_years
        for col, lim in config.spec_limits.items():
            met &= runs[col] <= lim
        save(viz.draw_energy_before_after(runs[met], pd.read_csv(reports / "optimum_by_coker_checked.csv"),
                                          width_mm=width),
             "Figure_7_Energy_Before_After",
             {"before": "median and range of the HYSYS runs meeting every limit and the cycle floor",
                                               "runs": int(met.sum())})
    if "6" in wanted and has(reports / "optimum_by_coker_checked.csv"):
        longest_file = reports / "catalyst_life_by_coker.csv"
        save(viz.draw_coker_energy_front(pd.read_csv(reports / "optimum_by_coker_checked.csv"),
                                         config.minimum_cycle_years, width_mm=width,
                                         longest=pd.read_csv(longest_file) if longest_file.exists() else None),
             "Figure_6_Pareto_Front", {"front": "least E_real per coker share, every limit and the cycle floor met"})
