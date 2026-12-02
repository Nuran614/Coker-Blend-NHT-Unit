# Is the pressure of the least-energy optimum identified at low and middle blends? Two checks, no solver and no HYSYS:
#   pressure_profile_by_level.csv  for every network seed, blend level and pressure on a grid, the least E_real over
#                                  T, hydrogen flow and purity that meets S, N, olefin <= limit and T_out <= 343 C
#                                  (the MICL constraints, network predictions; T_out from its linear response)
#   pressure_effect_hysys.csv      from the HYSYS runs of each level alone: the change of E_real per MPa when the
#                                  product sulfur is held constant by moving T (or the hydrogen flow) with the
#                                  pressure, from least-squares fits of E_real and ln S on T, P, F and purity
# METHODOLOGY.md section 5.3 (step 10) quotes these files.
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from src.config import ProcessConfig  # noqa: E402
from src.models import operating_features, predict  # noqa: E402
from src.optimization import decision_bounds, hydrogen_energy_kw  # noqa: E402
from src.serialization import load_training_run  # noqa: E402

config = ProcessConfig()
reports = root / "reports_methodology"
limits = dict(config.spec_limits)
t_out_max = config.recombination_outlet_temp_c
run = load_training_run(root / "exported_models")
params = json.loads((root / "exported_models" / "scaling_params.json").read_text())
out_cols = params["output_cols"]
tout = json.loads((reports / "process_responses.json").read_text())["responses"]["reactor_outlet_temp_c"]
levels = list(range(5, 21))
pressures = np.arange(2500.0, 3500.0 + 1e-9, 50.0)
purities = np.linspace(*config.design_purity_bounds, 7)


def e_real_of(y: np.ndarray) -> np.ndarray:
    return y[:, out_cols.index("e_total_kw")] + hydrogen_energy_kw(
        y[:, out_cols.index("make_up_h2_kmol_h")], y[:, out_cols.index("hydrogen_loss_kmol_h")], config)


rows = []
for w in levels:
    b = decision_bounds(float(w), config)
    t_grid = np.linspace(*b["inlet_temp_c"], 61)
    f_grid = np.linspace(*b["h2_flow_kgmole_h"], 81)
    tt, ff, pp, rr = np.meshgrid(t_grid, f_grid, pressures, purities, indexing="ij")
    x = np.column_stack([np.full(tt.size, float(w)), tt.ravel(), pp.ravel(), ff.ravel(), rr.ravel()])
    # einsum, not @: NumPy 2.0 with Accelerate raises false floating-point warnings in matmul on macOS.
    t_out = np.einsum("ij,j->i", operating_features(x, np.array(tout["center"])), np.array(tout["coef"]))
    for seed, model in zip(run.seeds, run.models):
        y = predict(model, x, run.scaler_x, run.scaler_y)
        ok = t_out <= t_out_max
        for col, lim in limits.items():
            ok &= y[:, out_cols.index(col)] <= lim
        e_real = e_real_of(y)
        for p in pressures:
            m = ok & (x[:, 2] == p)
            if not m.any():
                rows.append({"coker_percent": w, "seed": seed, "deployed": seed == run.seeds[run.selected],
                             "pressure_kpa": p, "least_e_real_kw": np.nan, "inlet_temp_c": np.nan,
                             "h2_flow_kgmole_h": np.nan})
                continue
            k = np.flatnonzero(m)[np.argmin(e_real[m])]
            rows.append({"coker_percent": w, "seed": seed, "deployed": seed == run.seeds[run.selected],
                         "pressure_kpa": p, "least_e_real_kw": e_real[k], "inlet_temp_c": x[k, 1],
                         "h2_flow_kgmole_h": x[k, 3]})
profile = pd.DataFrame(rows)
profile.to_csv(reports / "pressure_profile_by_level.csv", index=False)

# HYSYS: along a line of constant S, dE/dP = E_P - E_T * (lnS_P / lnS_T) when T compensates, and likewise with F.
df = pd.read_csv(root / "data" / "hysys_cleaned_dataset.csv")
df["e_real_kw"] = df["e_total_kw"] + hydrogen_energy_kw(df["make_up_h2_kmol_h"], df["hydrogen_loss_kmol_h"], config)
eff = []
for w, g in df.groupby("coker_percent"):
    xg = np.column_stack([np.ones(len(g)), g["inlet_temp_c"], g["reactor_pressure_kpa"] / 1000.0,
                          g["h2_flow_kgmole_h"] / 100.0, g["recycle_h2_purity_tee"]])
    be = np.linalg.lstsq(xg, g["e_real_kw"], rcond=None)[0]
    bs = np.linalg.lstsq(xg, np.log(g["product_sulfur_ppm"]), rcond=None)[0]
    eff.append({"coker_percent": w, "runs": len(g),
                "de_real_dp_kw_per_mpa": be[2], "de_real_dt_kw_per_c": be[1], "de_real_df_kw_per_100kmol_h": be[3],
                "dlns_dp_per_mpa": bs[2], "dlns_dt_per_c": bs[1], "dlns_df_per_100kmol_h": bs[3],
                "de_real_dp_at_const_s_via_t_kw_per_mpa": be[2] - be[1] * bs[2] / bs[1],
                "de_real_dp_at_const_s_via_f_kw_per_mpa": be[2] - be[3] * bs[2] / bs[3]})
pd.DataFrame(eff).to_csv(reports / "pressure_effect_hysys.csv", index=False)

# Summary on screen: where each seed puts the pressure, and how flat its profile is.
best = profile.dropna().loc[lambda d: d.groupby(["coker_percent", "seed"]).least_e_real_kw.idxmin()]
span = profile.groupby(["coker_percent", "seed"], as_index=False).least_e_real_kw.agg(lambda s: s.max() - s.min())
print(best.pivot_table(index="coker_percent", columns="seed", values="pressure_kpa").round(0).to_string())
print(span.pivot_table(index="coker_percent", columns="seed", values="least_e_real_kw").round(0).to_string())
print(pd.DataFrame(eff).set_index("coker_percent")[["de_real_dp_at_const_s_via_t_kw_per_mpa",
                                                     "de_real_dp_at_const_s_via_f_kw_per_mpa"]].round(0).to_string())

# The deployed surrogate (the mean of the seeds): per blend, the pressures at which the least E_real over T, F and
# purity, under the MICL constraints, lies within the resolution of the optimum (the error of an E_real difference
# between two nearby points, objective_error_holdout.json).
resolution_kw = json.loads((reports / "objective_error_holdout.json").read_text())[
    "difference_rmse_same_blend_by_cube_distance"]["0.0-0.15"]["e_real_kw"]
ensemble = run.ensemble
optima = pd.read_csv(reports / "optimum_by_coker_checked.csv")
micl = optima[(optima.formulation == "MICL") & optima.specs_met].set_index("coker_percent")
window = []
for w in micl.index:
    b = decision_bounds(float(w), config)
    tt, ff, pp, rr = np.meshgrid(np.linspace(*b["inlet_temp_c"], 61), np.linspace(*b["h2_flow_kgmole_h"], 81),
                                 pressures, purities, indexing="ij")
    x = np.column_stack([np.full(tt.size, float(w)), tt.ravel(), pp.ravel(), ff.ravel(), rr.ravel()])
    y = predict(ensemble, x, run.scaler_x, run.scaler_y)
    t_out = np.einsum("ij,j->i", operating_features(x, np.array(tout["center"])), np.array(tout["coef"]))
    ok = t_out <= t_out_max
    for c, lim in limits.items():
        ok &= y[:, out_cols.index(c)] <= lim
    e_real = e_real_of(y)
    least = np.array([e_real[ok & (x[:, 2] == p)].min() if (ok & (x[:, 2] == p)).any() else np.nan for p in pressures])
    inside = pressures[least <= micl.loc[w, "e_real_kw"] + resolution_kw]
    window.append({"coker_percent": w, "p_low_kpa": inside.min(), "p_high_kpa": inside.max(),
                   "optimum_pressure_kpa": micl.loc[w, "reactor_pressure_kpa"], "resolution_kw": resolution_kw,
                   "e_real_span_kw": float(np.nanmax(least) - np.nanmin(least))})
pd.DataFrame(window).to_csv(reports / "pressure_window_by_level.csv", index=False)
print(pd.DataFrame(window).round(0).to_string(index=False))
