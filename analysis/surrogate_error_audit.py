# Error of the objective and evidence behind the optima, from the files of the last run (no HYSYS, no solver):
#   feasible_runs_by_level.csv   HYSYS runs meeting every limit per blend level, and the best E_real among them
#   objective_error_holdout.json E_real error of the deployed network on the holdout and the error of a difference
#                                between two holdout points by design-cube distance
#   seed_gap_at_optima.csv       deployed network minus the mean of the other four seeds at every optimum, and how
#                                many of the other seeds put S above its limit there
# METHODOLOGY.md sections 4.4 and 5.3 (steps 12 and 14) quote these files.
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from src.config import ProcessConfig  # noqa: E402
from src.models import predict  # noqa: E402
from src.optimization import hydrogen_energy_kw  # noqa: E402
from src.serialization import load_training_run  # noqa: E402

config = ProcessConfig()
reports = root / "reports_methodology"
limits = dict(config.spec_limits)


def e_real(y: np.ndarray) -> np.ndarray:  # columns in the order of scaling_params.json output_cols
    return y[:, 4] + hydrogen_energy_kw(y[:, 5], y[:, 6], config)


run = load_training_run(root / "exported_models")
sx, sy = run.scaler_x, run.scaler_y
params = json.loads((root / "exported_models" / "scaling_params.json").read_text())
in_cols, out_cols = params["input_cols"], params["output_cols"]
opt = pd.read_csv(reports / "optimum_by_coker_checked.csv")
# The network that chose the optima: the mean of the seeds since the run of 2026-10-29, the lowest-loss seed before.
ensemble = run.ensemble
chose_ensemble = np.allclose(predict(ensemble, opt[params["input_cols"]].to_numpy(float), sx, sy)[:, 4],
                             opt["e_total_kw"], atol=1e-3)
deployed = ensemble if chose_ensemble else run.models[run.selected]
others = list(range(len(run.models))) if chose_ensemble else [k for k in range(len(run.models)) if k != run.selected]
df = pd.read_csv(root / "data" / "hysys_cleaned_dataset.csv")
test = np.load(root / "exported_models" / "splits.npz")["test_idx"]
x, y = df[in_cols].to_numpy(float), df[out_cols].to_numpy(float)

# 1. Feasible HYSYS runs per level.
ok = np.ones(len(df), bool)
for col, lim in limits.items():
    ok &= df[col].to_numpy() <= lim
ok &= df["outlet_temp_c"].to_numpy() <= config.recombination_outlet_temp_c
df["e_real_kw"] = e_real(y)
levels = df.assign(feasible=ok).groupby("coker_percent")
feas = pd.DataFrame({"runs": levels.size(), "feasible_runs": levels.feasible.sum(),
                     "t_out_feasible_runs": levels.outlet_temp_c.apply(
                         lambda s: int((s <= config.recombination_outlet_temp_c).sum())),
                     "best_feasible_e_real_kw": df[ok].groupby("coker_percent").e_real_kw.min()}).reset_index()
feas.to_csv(reports / "feasible_runs_by_level.csv", index=False)

# 2. Error of the objective on the holdout.
xt, yt = x[test], y[test]
pt = predict(deployed, xt, sx, sy)
rmse_e_total = float(np.sqrt(np.mean((pt[:, 4] - yt[:, 4]) ** 2)))
table_rmse = pd.read_csv(reports / "holdout_metrics_relu.csv").set_index("target").loc["e_total_kw", "rmse"]
assert abs(rmse_e_total - table_rmse) < 1e-6
err = e_real(pt) - e_real(yt)
h_term = hydrogen_energy_kw(pt[:, 5] - yt[:, 5], pt[:, 6] - yt[:, 6], config)
rng = np.random.default_rng(0)
boot = [np.sqrt(np.mean(err[rng.integers(0, len(err), len(err))] ** 2)) for _ in range(2000)]
# Distance between two holdout points in the unit cube of the design axes T, P, H2/HC and purity at the same blend.
h2hc = df["h2_hc_ratio"].to_numpy()[test]
purity = xt[:, in_cols.index("recycle_h2_purity_tee")]
cube = np.column_stack([(xt[:, 1] - 280.0) / 30.0, (xt[:, 2] - 2500.0) / 1000.0, (h2hc - 50.0) / 175.0,
                        (purity - 0.70) / 0.15])
i, j = np.triu_indices(len(xt), 1)
same = xt[i, 0] == xt[j, 0]
dist = np.linalg.norm(cube[i] - cube[j], axis=1)
diff_rmse = {}
for lo, hi in [(0.0, 0.15), (0.15, 0.3), (0.3, 0.5), (0.5, 2.0)]:
    m = same & (dist >= lo) & (dist < hi)
    diff_rmse[f"{lo}-{hi}"] = {"pairs": int(m.sum()),
                               "e_real_kw": float(np.sqrt(np.mean((err[i[m]] - err[j[m]]) ** 2))),
                               "e_total_kw": float(np.sqrt(np.mean(((pt[i[m], 4] - yt[i[m], 4])
                                                                     - (pt[j[m], 4] - yt[j[m], 4])) ** 2)))}
summary = {"n_holdout": len(test), "e_real_rmse_kw": float(np.sqrt(np.mean(err ** 2))),
           "e_real_rmse_bootstrap_95_kw": [float(v) for v in np.percentile(boot, [2.5, 97.5])],
           "e_real_mae_kw": float(np.abs(err).mean()), "e_real_bias_kw": float(err.mean()),
           "e_real_q95_abs_kw": float(np.quantile(np.abs(err), 0.95)), "e_real_max_abs_kw": float(np.abs(err).max()),
           "e_total_rmse_kw": rmse_e_total, "hydrogen_term_rmse_kw": float(np.sqrt(np.mean(h_term ** 2))),
           "corr_h_mu_h_loss_residuals": float(np.corrcoef(pt[:, 5] - yt[:, 5], pt[:, 6] - yt[:, 6])[0, 1]),
           "e_real_rmse_per_seed_kw": [float(np.sqrt(np.mean((e_real(predict(m, xt, sx, sy)) - e_real(yt)) ** 2)))
                                       for m in run.models],
           "difference_rmse_same_blend_by_cube_distance": diff_rmse}
(reports / "objective_error_holdout.json").write_text(json.dumps(summary, indent=2))

# 3. Seed gap at the optima: the network that chose the points against the mean of the seeds that did not (all seeds
# when the mean of the seeds chose them, so the gap is zero and only the per-seed counts carry information).
xo = opt[in_cols].to_numpy(float)
preds = np.stack([predict(m, xo, sx, sy) for m in run.models])
chosen = predict(deployed, xo, sx, sy)
assert np.allclose(chosen[:, 4], opt["e_total_kw"], atol=1e-3)
s_col = out_cols.index("product_sulfur_ppm")
s_others = preds[others][:, :, s_col]
eo = np.stack([e_real(p) for p in preds])
gap = opt[["formulation", "coker_percent", "specs_met", "product_sulfur_ppm"]].assign(
    s_gap_ppmw=chosen[:, s_col] - s_others.mean(0),
    e_real_gap_kw=e_real(chosen) - eo[others].mean(0),
    s_other_seeds_max_ppmw=s_others.max(0),
    other_seeds_s_above_limit=(s_others > limits["product_sulfur_ppm"] + 1e-9).sum(0),
    # The record written before the HYSYS re-simulation: where the seeds, on average, put S above its limit.
    other_seeds_mean_s_ppmw=s_others.mean(0),
    other_seeds_mean_s_above_limit=s_others.mean(0) > limits["product_sulfur_ppm"] + 1e-9)
# The same gap on holdout rows near the limits (S 0.3-0.7 ppmw, T_out <= 343 C) is the reference.
pth = np.stack([predict(m, xt, sx, sy) for m in run.models])
near = ((yt[:, s_col] > 0.3) & (yt[:, s_col] < 0.7)
        & (df["outlet_temp_c"].to_numpy()[test] <= config.recombination_outlet_temp_c))
eh = np.stack([e_real(p) for p in pth])
ph = predict(deployed, xt, sx, sy)
gap.to_csv(reports / "seed_gap_at_optima.csv", index=False)
ref = {"near_limit_holdout_rows": int(near.sum()),
       "chosen_by": "mean of the seeds" if chose_ensemble else f"seed {run.seeds[run.selected]}",
       "s_gap_ppmw_mean": float((ph[near, s_col] - pth[others][:, near, s_col].mean(0)).mean()),
       "e_real_gap_kw_mean": float((e_real(ph)[near] - eh[others][:, near].mean(0)).mean())}
(reports / "seed_gap_reference.json").write_text(json.dumps(ref, indent=2))
print(feas.loc[feas.coker_percent.between(20, 31)].to_string(index=False))
print(json.dumps({k: summary[k] for k in ("e_real_rmse_kw", "hydrogen_term_rmse_kw", "corr_h_mu_h_loss_residuals")}))
print(gap[gap.specs_met].groupby("formulation")[["s_gap_ppmw", "e_real_gap_kw"]].mean().round(4))
print(gap[gap.specs_met].groupby("formulation").other_seeds_s_above_limit.apply(lambda s: (s > 0).sum()))
print(ref)
