# Builds report/REPORT.md: every figure as a PNG next to a short explanation of what it shows and how to read it.
# The numbers in the text are read from reports_methodology/ at build time, so the report follows the saved results.

from __future__ import annotations

from pathlib import Path

import shutil

import pandas as pd

from src.config import PipelinePaths, ProcessConfig
from src.figure_pipeline import hysys_id

REPORT_DIR = Path("report")
PNG_DIR = REPORT_DIR / "figures"

# (figure key, file name, title, explanation)
FIGURES = [
    ("S1", "Figure_S1_Input_Coverage", "Coverage of the design inputs",
     "The corpus holds 3,991 Aspen HYSYS runs, placed by sliced Latin hypercube sampling over five inputs: coker "
     "share w, inlet temperature T, pressure P, hydrogen flow F and recycle hydrogen purity y. Each panel plots one "
     "pair of inputs. The optimiser searches this whole window, so an empty region would force the network to "
     "extrapolate."),
    ("S2", "Figure_S2_Correlation_Matrix", "Correlation between inputs and outputs",
     "Pearson and Spearman coefficients on the development runs. Input-input coefficients near zero confirm the "
     "sampling plan; the input-output cells give a first ranking of the drivers of each output."),
    ("1", "Figure_1_Parity_All_Outputs", "Network accuracy on all seven outputs",
     "Network prediction against the HYSYS value for product sulfur, nitrogen, olefins, RON loss, total energy, "
     "make-up hydrogen and hydrogen loss. Points on the diagonal are exact predictions. The holdout runs took no part "
     "in training, and their spread gives the reported error."),
    ("S3", "Figure_S3_Learning_Curves", "Learning curves",
     "Training and validation loss of the selected network against the epoch count. Overfitting would appear as a "
     "rising validation loss while the training loss keeps falling."),
    ("S4", "Figure_S4_ReLU_Network", "ReLU network structure",
     "Layers of the network embedded in the optimisation problem. Each hidden ReLU unit adds one binary variable to "
     "the MILP, so the network size sets the CPLEX solve time."),
    ("S5", "Figure_S5_Hyperparameter_Search", "Hyperparameter search",
     "Cross-validated error of the candidate network settings. All later steps use the selected setting."),
    ("S7", "Figure_S7_SHAP_All_Outputs", "SHAP values of every output",
     "Contribution of each input to each holdout prediction. Distance from zero measures the size of the effect; "
     "colour marks whether a high or a low input value produced it."),
    ("2", "Figure_2_Sobol_by_Coker", "Sobol' sensitivity against coker share",
     "First-order (S_j) and total (S_Tj) Sobol' indices of H2/HC, inlet temperature, pressure and recycle purity at "
     "each coker share. S_j is the share of output variance due to the variable alone at that blend; S_Tj adds its "
     "interactions, so the total indices of one output can sum to more than 1."),
    ("3", "Figure_3_Conformal_Coverage", "Conformal coverage on the holdout runs",
     "Fraction of the 499 test-half holdout runs whose HYSYS value lies inside the conformal bound, for each "
     "constrained output, with 95% Clopper-Pearson intervals; the other 499 holdout runs calibrated the bound. The "
     "line marks the nominal level 1 - alpha_k = 0.975. Split conformal prediction guarantees this level on average "
     "for runs exchangeable with the holdout; the guarantee does not extend to points selected by the optimiser "
     "(Figure 8)."),
    ("4", "Figure_4_Optimal_Operation", "Least-energy operation against coker share",
     "E_real and the optimal T, P, F, y and outlet temperature at each blend for MICL (network alone) and C-MICL "
     "(network with conformal margins). Open markers are goal-programme points with relaxed limits; the grey band "
     "covers the blends where neither formulation finds a point inside the limits."),
    ("5", "Figure_5_Optimal_Specifications", "Product specifications at the optima",
     "Predicted sulfur, nitrogen and olefins at each optimum against the product limits. MICL places the binding "
     "output on its limit; C-MICL holds it below the limit by the conformal margin."),
    ("8", "Figure_8_HYSYS_Validation", "Check of the optima in Aspen HYSYS",
     "HYSYS_RESIM.py re-simulated each least-energy optimum in the flowsheet, and the panels compare the HYSYS "
     "result with the network prediction; the key numbers above give how many converged and how many exceed a limit. "
     "Points right of the vertical line exceed the 0.5 ppmw limit in HYSYS. MICL places the predicted value on the "
     "limit, so any positive prediction error crosses it; C-MICL places it below the limit by the conformal margin. "
     "Margins calibrated on the holdout are not fully preserved at points selected by the optimiser."),
    ("6", "Figure_6_Pareto_Front", "Coker share against energy",
     "Panel (a) gives the least E_real at each coker share, panel (b) the longest attainable catalyst cycle. A higher "
     "coker share costs energy and cycle length. The front ends at the largest blend that still allows a cycle of at "
     "least 3 years."),
    ("7", "Figure_7_Energy_Before_After", "Energy before and after optimisation",
     "E_real of the optima next to the HYSYS design runs of the same blend that meet every limit and the 3-year "
     "cycle. Panel (b) gives the MICL saving against two baselines: the median run and the best run of each blend."),
    ("S6", "Figure_S6_Extrapolation_Tradeoff", "Extrapolation trade-off",
     "Energy of the optimum as the search region grows beyond the sampled data. The network has no training data "
     "outside the sampled region, so the study does not rely on the small savings found there."),
]


def _numbers(reports: Path) -> dict[str, str]:
    """Key results for the summary; a missing file leaves its line out."""
    config = ProcessConfig()
    limits, floor = dict(config.spec_limits), config.minimum_cycle_years
    out: dict[str, str] = {}
    try:
        m = pd.read_csv(reports / "table_holdout_metrics.csv")
        out["Lowest holdout R2 over the seven outputs"] = f"{m['r2'].min():.4f}"
        s_row = m[m["target"] == "product_sulfur_ppm"].iloc[0]
        out["Holdout error, product sulfur"] = (f"RMSE {s_row['rmse']:.4f} ppmw, largest absolute error "
                                                f"{s_row['max_abs_error']:.3f} ppmw")
    except (FileNotFoundError, KeyError, IndexError):
        pass
    try:
        j = pd.read_csv(reports / "conformal_joint_coverage.csv").iloc[0]
        out["Joint coverage of the S, N, O and T_out bounds (holdout test half)"] = (
            f"{j['coverage']:.3f} (Bonferroni lower bound {j['target']:.2f}, 95% Clopper-Pearson CI "
            f"{j['ci_low']:.3f}-{j['ci_high']:.3f}, n = {int(j['n'])})")
    except (FileNotFoundError, KeyError, IndexError):
        pass
    try:
        o = pd.read_csv(reports / "optimum_by_coker_checked.csv")
        met = o[(o["case"] == "min_energy") & o["specs_met"].astype(bool)]
        for form, g in met.groupby("formulation"):
            out[f"Largest coker share meeting all limits in the network prediction (1 vol% grid), {form}"] = (
                f"{g['coker_percent'].max():.0f} vol%")
        h = pd.read_csv(reports / "hysys_validation_results.csv").set_index("point_id")
        met = met.assign(pid=[hysys_id("min_energy", r.network, r.formulation, r.coker_percent)
                              for r in met.itertuples()])
        both = met.join(h, on="pid", how="inner")
        for form, g in met.groupby("formulation"):
            hy = both[both["formulation"] == form]
            over_s = int((hy["hysys_product_sulfur_ppm"] > limits["product_sulfur_ppm"]).sum())
            short = int((hy["hysys_catalyst_life_years"] < floor).sum())
            err = ((hy["hysys_e_real_kw"] - hy["e_real_kw"]) / hy["e_real_kw"] * 100).abs().max()
            out[f"HYSYS check, {form}"] = (
                f"{len(hy)} of {len(g)} optima converged; {over_s} above the "
                f"{limits['product_sulfur_ppm']:g} ppmw sulfur limit, {short} below the {floor:g}-year cycle; "
                f"largest E_real deviation from the network {err:.2f}%")
            ok = hy["hysys_catalyst_life_years"] >= floor
            for col, lim in limits.items():
                ok &= hy[f"hysys_{col}"] <= lim
            if ok.any():
                out[f"Largest coker share meeting all limits in HYSYS, {form}"] = (
                    f"{hy.loc[ok, 'coker_percent'].max():.0f} vol%")
    except (FileNotFoundError, KeyError):
        pass
    return out


def build_report(draw: bool = True) -> Path:
    """Draw the figures (PDF and PNG) unless draw=False, then write report/REPORT.md."""
    if draw:
        from src.figure_pipeline import draw_figures
        shutil.rmtree(PNG_DIR, ignore_errors=True)   # a figure skipped this time must not show an old PNG
        draw_figures(png_dir=PNG_DIR)
    reports = Path(PipelinePaths().reports_dir)
    lines = ["# Coker-blend naphtha hydrotreater: results", "",
             "`python main.py 3` builds this page. The figures are PNG copies of the article figures; the key numbers "
             "are read from the CSV files in `reports_methodology/`.", "", "## Key numbers", ""]
    lines += [f"- {k}: {v}" for k, v in _numbers(reports).items()] or ["- No result tables found."]
    lines += ["", "## Figures", ""]
    for key, name, title, text in FIGURES:
        png = PNG_DIR / f"{name}.png"
        lines += [f"### Figure {key}: {title}", ""]
        lines += [f"![{title}](figures/{name}.png)", ""] if png.exists() else ["_No PNG: the input files for this figure are missing._", ""]
        lines += [text, ""]
    REPORT_DIR.mkdir(exist_ok=True)
    path = REPORT_DIR / "REPORT.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {path}")
    return path
