"""End-to-end check of the extrapolation-aware optimisation (METHODOLOGY.md section 6.3).

Runs the real pipeline on the real corpus with a small ReLU network so it finishes in about a minute, and solves the
MILP locally with HiGHS instead of CPLEX on NEOS. It checks the properties the method rests on, not the numbers of the
paper:

1. the offset convex hull adds linear constraints and no binary variable, at every delta;
2. the optimal energy does not increase as delta grows (nested feasible sets, global MILP solutions);
3. every optimum satisfies its own region, and the Pyomo network output equals the PyTorch network at the optimum;
4. the linear process responses give the same value in Pyomo as ``LinearResponse.predict`` after centring, and
   centring leaves the holdout R^2 unchanged;
5. the conformal margin of the outlet temperature enters its constraint.

Run: ``python -m pytest tests/test_data_region.py -q`` (or ``python tests/test_data_region.py``).
"""

from __future__ import annotations

import json
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyomo.environ as pe

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from src.config import PipelinePaths, ProcessConfig  # noqa: E402
from src.data import DatasetPipeline, ExtrapolationDomain, split_indices  # noqa: E402
from src.models import (  # noqa: E402
    TrainingBudget,
    _fit_one,
    fit_linear_response,
    operating_features,
    predict,
)
from src.optimization import (  # noqa: E402
    DataRegion,
    ProcessResponses,
    Specification,
    _linear_expression,
    box_corners,
    build_operating_point_model,
    catalyst_life_years,
    decision_bounds,
    log_secants,
)
from src.serialization import (  # noqa: E402
    export_onnx,
    load_training_run,
    load_uncertainty_model,
    save_scaling_params,
    save_torch_weights,
    save_training_history,
    save_uncertainty_model,
    write_json,
)

W = 20.0


def _setup(tmp: Path) -> dict:
    cfg, paths = ProcessConfig(), PipelinePaths()
    in_cols, out_cols = list(cfg.input_cols), list(cfg.output_cols)
    raw = pd.read_csv(ROOT / paths.raw_data_path)
    clean, _ = DatasetPipeline(in_cols + out_cols, cfg).validate_and_clean(raw, expected_rows=cfg.expected_n_samples)
    dev, test = split_indices(len(clean))
    x, y = clean[in_cols].to_numpy(float), clean[out_cols].to_numpy(float)
    budget = TrainingBudget(max_epochs=150)
    cut = int(0.80 * len(dev))
    model, sx, sy, _ = _fit_one(x[dev][:cut], y[dev][:cut], x[dev][cut:], y[dev][cut:], [16, 8], "ReLU", 3e-3, 1e-4,
                                42, budget)
    onnx_path = tmp / "relu.onnx"
    export_onnx(model, str(onnx_path), sx.transform(x[test]))
    save_scaling_params(sx, sy, in_cols, out_cols, str(tmp / "scaling.json"))
    lower, upper = np.array(list(cfg.input_bounds().values())).T
    domain = ExtrapolationDomain(lower, upper).fit(x[dev])
    return {"cfg": cfg, "raw": raw, "dev": dev, "test": test, "x": x, "model": model, "sx": sx, "sy": sy,
            "onnx": str(onnx_path), "scaling": json.loads((tmp / "scaling.json").read_text()), "domain": domain,
            "out_cols": out_cols}


def _solve(s: dict, delta: float | None) -> tuple[pe.ConcreteModel, float]:
    region = None if delta is None else DataRegion.from_domain(s["domain"], delta)
    spec = Specification(dict(s["cfg"].spec_limits))
    m = build_operating_point_model(W, s["onnx"], s["scaling"], s["cfg"], spec, objective="e_total_kw",
                                    region=region)
    res = pe.SolverFactory("appsi_highs").solve(m)
    assert str(res.solver.termination_condition) == "optimal", res.solver.termination_condition
    return m, float(pe.value(m.obj))


def _n_binaries(m: pe.ConcreteModel) -> int:
    return sum(1 for v in m.component_data_objects(pe.Var) if v.is_binary())


def run_checks() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        s = _setup(Path(tmp))
        domain = s["domain"]
        # Offset that reaches every corner of the design box at this blend: beyond it the hull no longer binds.
        bounds = {**decision_bounds(W, s["cfg"]), "h2_flow_kgmole_h": s["cfg"].phys_h2_flow_bounds}
        corners = box_corners(W, bounds)
        delta_box = float(domain.hull_margin(corners).max())
        deltas = [0.0, 0.02, 0.05, delta_box]

        base, e_base = _solve(s, None)
        rows = []
        for d in deltas:
            m, e = _solve(s, d)
            x_opt = np.array([[W, pe.value(m.T), pe.value(m.P), pe.value(m.F), pe.value(m.R)]])
            pyomo_e = float(pe.value(m.y["e_total_kw"]))
            torch_e = float(predict(s["model"], x_opt, s["sx"], s["sy"])[0, s["out_cols"].index("e_total_kw")])
            margin = float(domain.hull_margin(x_opt)[0])
            rows.append({"delta": d, "facets": sum(1 for _ in m.data_region.values()), "e_total_kw": e, "hull_margin": margin, "knn": float(domain.knn_distance(x_opt)[0]),
                         "level": str(domain.level(x_opt)[0]), "binaries": _n_binaries(m),
                         "pyomo_minus_torch_kw": pyomo_e - torch_e})
            # (1) no binary variable is added by the region, and facets that cannot bind in the box are left out
            assert _n_binaries(m) == _n_binaries(base), (_n_binaries(m), _n_binaries(base))
            n_facets = sum(1 for _ in m.data_region.values())
            assert n_facets < len(domain.facet_offsets), n_facets
            # (3) the optimum lies in its own region and Pyomo reproduces the network
            assert margin <= d + 1e-6, (d, margin)
            assert abs(pyomo_e - torch_e) < 1e-3, (pyomo_e, torch_e)   # the Pyomo-PyTorch check of Cell 6 (METHODOLOGY 6.4, item 3)
        table = pd.DataFrame(rows)
        # (2) energy does not rise as the region grows (tolerance for the MIP gap)
        assert np.all(np.diff(table.e_total_kw) <= 1e-3 * table.e_total_kw.abs().max()), table
        # at the box offset the hull no longer binds, so the region-free optimum is recovered
        assert abs(table.e_total_kw.iloc[-1] - e_base) <= 1e-3 * abs(e_base), (table.e_total_kw.iloc[-1], e_base)
        print(table.round(4).to_string(index=False))
        print(f"region-free optimum {e_base:.2f} kW; delta at which the box is reached {delta_box:.4f}")

        # (4) centred linear responses: Pyomo expression equals predict, and R^2 does not depend on centring
        x, dev, test, raw = s["x"], s["dev"], s["test"], s["raw"]
        y_aux = raw["inlet_hydrogen_partial_pressure_kpa"].to_numpy(float)
        resp = fit_linear_response("inlet_p_h2_kpa", x[dev], y_aux[dev], x[test], y_aux[test])
        probe = x[test][:25]
        m = pe.ConcreteModel()
        m.d = pe.Var(range(4))
        for row, expected in zip(probe, resp.predict(probe)):
            for i in range(4):
                m.d[i].set_value(row[1 + i])
            assert abs(pe.value(_linear_expression(resp, row[0], [m.d[i] for i in range(4)])) - expected) < 1e-6
        coef_u = np.linalg.lstsq(operating_features(x[dev]), y_aux[dev], rcond=None)[0]
        r_u = y_aux[test] - operating_features(x[test]) @ coef_u
        r2_u = 1 - np.sum(r_u**2) / np.sum((y_aux[test] - y_aux[test].mean()) ** 2)
        assert abs(r2_u - resp.holdout_r2) < 1e-8, (r2_u, resp.holdout_r2)
        print(f"centred response: R2 {resp.holdout_r2:.6f} (uncentred {r2_u:.6f}), cond {resp.condition_number:.2e}, "
              f"max |z*| {np.abs(resp.studentized).max():.2f}")

        # (5) the outlet-temperature margin enters the constraint: a positive margin tightens it
        t_resp = fit_linear_response("reactor_outlet_temp_c", x[dev], raw["reactor_outlet_temperature_c"].to_numpy(float)[dev],
                                     x[test], raw["reactor_outlet_temperature_c"].to_numpy(float)[test])
        spec = Specification(dict(s["cfg"].spec_limits))
        for margin in (0.0, 1.0):
            m = build_operating_point_model(W, s["onnx"], s["scaling"], s["cfg"], spec,
                                            responses=ProcessResponses({"reactor_outlet_temp_c": t_resp},
                                                                       t_out_limit=343.0, t_out_margin=margin))
            assert abs(pe.value(m.t_out_limit.upper) - 343.0) < 1e-12
            assert abs(pe.value(m.t_out_limit.body) - pe.value(m.aux["reactor_outlet_temp_c"]) - margin) < 1e-9

        # (6) the objective is E_total plus the energy of the hydrogen, computed by hand from the sourced constants;
        # make-up hydrogen and hydrogen loss are network outputs, not linear responses
        cfg = s["cfg"]
        assert "make_up_h2_kmol_h" not in m.aux and "hydrogen_loss_kmol_h" not in m.aux
        make_up, loss = pe.value(m.y["make_up_h2_kmol_h"]), pe.value(m.y["hydrogen_loss_kmol_h"])
        by_hand = pe.value(m.y["e_total_kw"]) + (make_up * 0.18e6 * 2.01588 - loss * 241826.0) / 3600.0
        assert abs(cfg.hydrogen_production_energy_kj_per_kmol - 0.18e6 * 2.01588) < 1e-6
        assert abs(pe.value(m.e_real) - by_hand) < 1e-6 * abs(by_hand)

        # (7) catalyst life: the longest cycle, then least E_real with half of it as a floor; no binary is added and
        # the secants never overstate the life
        life_resp = ProcessResponses({"reactor_outlet_temp_c": t_resp}, t_out_limit=343.0)

        def life_of(m: pe.ConcreteModel) -> float:
            return float(catalyst_life_years(343.0 - pe.value(m.aux["reactor_outlet_temp_c"]), pe.value(m.P),
                                             pe.value(m.R), cfg))

        plain = build_operating_point_model(W, s["onnx"], s["scaling"], cfg, spec, responses=life_resp)
        longest = build_operating_point_model(W, s["onnx"], s["scaling"], cfg, spec, objective="catalyst_life_years",
                                              responses=life_resp)
        assert str(pe.SolverFactory("appsi_highs").solve(longest).solver.termination_condition) == "optimal"
        l_max = life_of(longest)
        assert 0.995 * l_max <= np.exp(pe.value(longest.ln_life)) <= l_max * (1 + 1e-9)
        floored = build_operating_point_model(W, s["onnx"], s["scaling"], cfg, spec, responses=life_resp,
                                              life_floor=0.5 * l_max)
        assert str(pe.SolverFactory("appsi_highs").solve(floored).solver.termination_condition) == "optimal"
        assert life_of(floored) >= 0.5 * l_max * (1 - 1e-6), (life_of(floored), l_max)
        assert _n_binaries(floored) == _n_binaries(plain)
        print(f"longest cycle {l_max:.2f} y; at a floor of half of it {life_of(floored):.2f} y")
        print("all checks passed")


def test_data_region() -> None:
    run_checks()


def test_catalyst_life_is_the_design_life_at_the_design_point() -> None:
    cfg = ProcessConfig()
    p = cfg.phys_pressure_bounds[1]
    life = catalyst_life_years(cfg.cycle_temperature_rise_c, p, cfg.design_h2_partial_pressure_kpa / p, cfg)
    assert abs(life - cfg.catalyst_design_life_years) < 1e-12


def test_log_secants_stay_below_ln_within_the_stated_gap() -> None:
    z = np.linspace(2500.0, 3500.0, 2001)
    s = np.min([a * z + b for a, b in log_secants(2500.0, 3500.0)], axis=0)
    assert np.all(s <= np.log(z) + 1e-12)
    assert np.max(np.log(z) - s) <= np.log(1.0012)


if __name__ == "__main__":
    run_checks()


def test_sobol_ishigami() -> None:
    """The Sobol' estimator recovers the analytic indices of the Ishigami function (a = 7, b = 0.1)."""
    from src.explainability import sobol_indices

    def ishigami(x: np.ndarray) -> np.ndarray:
        return (np.sin(x[:, 0]) + 7 * np.sin(x[:, 1]) ** 2 + 0.1 * x[:, 2] ** 4 * np.sin(x[:, 0]))[:, None]

    bounds = {f"x{i}": (-np.pi, np.pi) for i in range(3)}
    t = sobol_indices(ishigami, bounds, lambda u: u, ["y"], n=2**15, n_boot=100)
    ref_s1, ref_st = (0.3139, 0.4424, 0.0), (0.5576, 0.4424, 0.2437)
    for row, s1, st in zip(t.itertuples(), ref_s1, ref_st):
        assert row.S1_low - 0.01 <= s1 <= row.S1_high + 0.01, (row.axis, row.S1, s1)
        assert row.ST_low - 0.01 <= st <= row.ST_high + 0.01, (row.axis, row.ST, st)


def test_kkt_multipliers_known_problem() -> None:
    """min (x1 - 2)^2 + (x2 - 1)^2 s.t. x1 <= 1, x2 <= 3: optimum (1, 1), multiplier of x1 <= 1 is 2, x2 <= 3 inactive."""
    from src.optimization import kkt_multipliers

    x = np.array([1.0, 1.0])
    grad_f = np.array([2 * (x[0] - 2.0), 2 * (x[1] - 1.0)])
    cons = [{"name": "x1_upper", "value": x[0] - 1.0, "gradient": np.array([1.0, 0.0])},
            {"name": "x2_upper", "value": x[1] - 3.0, "gradient": np.array([0.0, 1.0])}]
    res = kkt_multipliers(grad_f, cons)
    assert set(res.multipliers) == {"x1_upper"}
    assert abs(res.multipliers["x1_upper"] - 2.0) < 1e-12
    assert res.residual_norm < 1e-12


def test_kkt_equality_multiplier_has_free_sign() -> None:
    """min x1 + x2 s.t. x2 - x1 = 0, 1 - x1 <= 0: optimum (1, 1), mu = -1 on the equality, lambda = 2 on the bound."""
    from src.optimization import kkt_multipliers

    cons = [{"name": "h", "value": 0.0, "gradient": np.array([-1.0, 1.0]), "equality": True},
            {"name": "x1_lower", "value": 0.0, "gradient": np.array([-1.0, 0.0])}]
    res = kkt_multipliers(np.array([1.0, 1.0]), cons)
    assert abs(res.multipliers["h"] + 1.0) < 1e-12 and abs(res.multipliers["x1_lower"] - 2.0) < 1e-12
    assert res.residual_norm < 1e-12


def test_relu_kink_gradients_find_zero_preactivation() -> None:
    """Only the neuron with z = 0 is reported, with gradient W_j / x_scale in physical units."""
    import torch

    from src.models import SurrogateFNN, relu_kink_gradients

    net = SurrogateFNN(2, 1, [2])
    with torch.no_grad():
        net.network[0].weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0]]))
        net.network[0].bias.copy_(torch.tensor([-0.5, 0.0]))
    kinks = relu_kink_gradients(net, np.zeros(2), np.array([2.0, 1.0]), np.array([1.0, 0.3]), 1e-6)
    assert [n for n, _ in kinks] == ["kink_layer0_neuron0"]
    assert np.allclose(kinks[0][1], [0.5, 0.0])


def test_uncertainty_file_roundtrip() -> None:
    """u(x) reads back from its file identically, with its targets, floor and the hash of its surrogate."""
    from sklearn.preprocessing import StandardScaler

    from src.models import UncertaintyModel, build_uncertainty_net, set_seed

    mean, scale, y_scale = np.array([1.0, 2.0, 3.0, 4.0]), np.array([0.5, 1.0, 2.0, 4.0]), np.arange(1.0, 6.0)
    sx = StandardScaler().fit(np.random.default_rng(0).normal(mean, scale, (500, 4)))
    x = np.random.default_rng(4).normal(mean, scale, (30, 4))
    names = ["o0", "o1", "o2", "o3", "o4"]
    set_seed(3)
    unc = UncertaintyModel(build_uncertainty_net(4, 2, [5, 5]), np.array([0.3, 2.0]), [1, 3], "ReLU",
                           {"best_epoch": 7}, np.array([0.05, 0.4]))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "u.npz"
        save_uncertainty_model(unc, path, sx.mean_, sx.scale_, y_scale, names, "abc")
        assert load_uncertainty_model(path, "other") is None
        back = load_uncertainty_model(path, "abc")
    ref = unc.scaled(x, sx)
    assert back.activation == "ReLU" and back.target_idx == [1, 3] and back.history["best_epoch"] == 7
    assert np.array_equal(back.floor, unc.floor)
    assert np.array_equal(back.scaled(x, sx), ref) and np.all(ref >= 0.0)


def test_training_run_reloads_from_files() -> None:
    """load_training_run rebuilds the seeds, scalers, split and selection that Cell 4 saved."""
    from sklearn.preprocessing import StandardScaler

    from src.models import SurrogateFNN, TrainingRun, predict, set_seed

    rng = np.random.default_rng(5)
    x, y = rng.random((40, 4)), rng.random((40, 2))
    models = []
    for seed in (1, 2):
        set_seed(seed)
        models.append(SurrogateFNN(4, 2, [6]))
    run = TrainingRun("ReLU", {"arch": [6], "lr": 1e-3, "wd": 1e-4}, [1, 2], models,
                      [{"best_val_loss": 0.5, "best_epoch": 3}, {"best_val_loss": 0.2, "best_epoch": 9, "val": [1.0]}],
                      StandardScaler().fit(x), StandardScaler().fit(y), np.arange(30), np.arange(30, 40))
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        for seed, m in zip(run.seeds, run.models):
            save_torch_weights(m, str(d / f"surrogate_relu_seed_{seed}.pt"))
        save_scaling_params(run.scaler_x, run.scaler_y, ["a", "b", "c", "d"], ["p", "q"], str(d / "scaling_params.json"))
        save_training_history(run.history, str(d / "training_history.json"))
        np.savez(d / "splits.npz", train_idx=run.train_idx, val_idx=run.val_idx)
        write_json({"architectures": {"ReLU": {
            "config": run.config, "seeds": run.seeds, "selected_seed": run.selected_seed,
            "best_val_loss_per_seed": [h["best_val_loss"] for h in run.histories],
            "best_epoch_per_seed": [h["best_epoch"] for h in run.histories]}}}, str(d / "training_manifest.json"))
        back = load_training_run(d)
    assert back.selected_seed == 2 and back.history["val"] == [1.0]
    assert np.array_equal(back.train_idx, run.train_idx)
    assert np.array_equal(predict(back.model, x, back.scaler_x, back.scaler_y),
                          predict(run.model, x, run.scaler_x, run.scaler_y))


def test_uncertainty_floor_is_half_the_training_median() -> None:
    """floor = 0.5 x median of the absolute training residuals (Papadopoulos et al., 2011, eq. 24, with the median of
    the residuals as the typical difficulty), and the score divides by u + floor."""
    from sklearn.preprocessing import StandardScaler

    from src.models import NORMALIZATION_GAMMA, TrainingBudget, fit_uncertainty_net

    rng = np.random.default_rng(6)
    x = rng.random((200, 4))
    resid = np.column_stack([0.1 + x[:, 0], 1e-6 + 1e-3 * (x[:, 1] > 0.9)])
    sx = StandardScaler().fit(x)
    train, val = np.arange(160), np.arange(160, 200)
    unc = fit_uncertainty_net(resid, x, sx, train, val, [0, 1], "ReLU", budget=TrainingBudget(max_epochs=20))
    assert np.allclose(unc.floor, NORMALIZATION_GAMMA * np.median(resid[train], axis=0))
    assert np.all(unc.floor > 0.0)
    assert np.allclose(unc.denominator(x, sx), unc.scaled(x, sx) + unc.floor)


def test_hpo_one_standard_error_rule() -> None:
    """The selected network is the smallest whose mean CV error is within one standard error of the best
    (Hastie et al., 2009, section 7.10); the lowest-error configuration is reported beside it."""
    import tempfile as _tf

    from src.models import CrossValidationHPO

    hpo = CrossValidationHPO(4, 2, "ReLU", n_splits=5)
    records = []
    # [100]x2: lowest mean 0.100, SE 0.002 (fold sd 0.0045); [50]x1: mean 0.101, inside the band; [100]x1: 0.110, outside.
    for (w, d), base in {(100, 2): 0.100, (50, 1): 0.101, (100, 1): 0.110}.items():
        for f, e in enumerate([-0.005, -0.0025, 0.0, 0.0025, 0.005]):
            records.append({"width": w, "depth": d, "lr": 1e-3, "wd": 1e-4, "fold": f, "macro_nrmse": base + e,
                            "macro_r2": 0.99, "nrmse_0": base + e, "nrmse_1": base + e, "best_epoch": 10,
                            "epochs_run": 20})
    with _tf.TemporaryDirectory() as tmp:
        result = hpo._summarise(records, Path(tmp))
    assert result["lowest_error"]["arch"] == [100, 100]
    assert result["arch"] == [50]
    assert abs(result["one_se_threshold"] - (0.100 + np.std([-0.005, -0.0025, 0, 0.0025, 0.005], ddof=1) / np.sqrt(5))) < 1e-12


def _shapley_by_permutations(fn, x: np.ndarray, background: np.ndarray) -> np.ndarray:
    """Shapley values from their definition: the mean marginal contribution over every order of the inputs."""
    from itertools import permutations

    d = x.shape[1]
    phi = np.zeros((len(x), d, fn(x[:1]).shape[1]))

    def value(rows: np.ndarray, coalition: set[int]) -> np.ndarray:
        hybrid = np.repeat(background[None], len(rows), axis=0)
        for j in coalition:
            hybrid[:, :, j] = rows[:, None, j]
        return fn(hybrid.reshape(-1, d)).reshape(len(rows), len(background), -1).mean(axis=1)

    orders = list(permutations(range(d)))
    for order in orders:
        seen: set[int] = set()
        for j in order:
            phi[:, j] += value(x, seen | {j}) - value(x, seen)
            seen.add(j)
    return phi / len(orders)


def test_shapley_values_match_their_definition_and_add_up() -> None:
    """exact_shapley_values_fn equals the permutation definition of the Shapley value and adds up to f(x)."""
    from src.explainability import exact_shapley_values_fn

    rng = np.random.default_rng(8)
    x = rng.random((60, 3))

    def fn(z: np.ndarray) -> np.ndarray:
        return np.column_stack([z[:, 0] * z[:, 1] + np.sin(z[:, 2]), z[:, 0] ** 2 - z[:, 2]])

    new = exact_shapley_values_fn(fn, x[:10], x[20:60], n_jobs=2, rows_per_task=3)
    assert np.allclose(new["phi"], _shapley_by_permutations(fn, x[:10], x[20:60]), rtol=0, atol=1e-12)
    assert new["additivity_error"] < 1e-12


def test_design_axis_predictor_inverts_the_flow_mapping() -> None:
    """(w, H2/HC, T, P) -> (w, T, P, F) uses F = H2/HC x V_SR / (1 - w/100) / 23.64434."""
    from src.explainability import DesignAxisPredictor

    cfg = ProcessConfig()
    pred = DesignAxisPredictor(lambda z: z, cfg.sr_flow_baseline_m3_h, cfg.molar_to_stdm3)
    out = pred(np.array([[20.0, 100.0, 300.0, 3000.0]]))
    assert np.allclose(out, [[20.0, 300.0, 3000.0, 100.0 * 160.0 / 0.8 / cfg.molar_to_stdm3]], rtol=0, atol=1e-12)


def test_sobol_levels_draw_only_the_given_values() -> None:
    """An axis given as levels is sampled from those values only; the index of a step function is still recovered."""
    from src.explainability import sobol_indices

    seen: list[np.ndarray] = []

    def fn(u: np.ndarray) -> np.ndarray:
        seen.append(u[:, 0].copy())
        return (u[:, 0] + 0.0 * u[:, 1])[:, None]

    t = sobol_indices(fn, {"w": (5.0, 35.0), "x": (0.0, 1.0)}, lambda u: u, ["y"], n=2**12, n_boot=50,
                      levels={"w": [5.0, 20.0, 35.0]})
    assert set(np.unique(np.concatenate(seen))) == {5.0, 20.0, 35.0}
    assert abs(t.set_index("axis").loc["w", "S1"] - 1.0) < 0.02


def test_least_over_box_is_the_smallest_corner() -> None:
    """least_over_box returns the minimum of a linear response over the decision box, checked on a dense grid."""
    import itertools

    from src.models import LinearResponse
    from src.optimization import DECISIONS, decision_bounds, least_over_box

    cfg = ProcessConfig()
    rng = np.random.default_rng(3)
    resp = LinearResponse("t", rng.normal(size=11), 1.0, 0.0, center=np.array([20.0, 295.0, 3000.0, 1000.0, 0.78]))
    w = 24.0
    b = decision_bounds(w, cfg)
    grid = np.array([[w, *c] for c in itertools.product(*(np.linspace(*b[d], 5) for d in DECISIONS))])
    assert abs(least_over_box(resp, w, cfg) - resp.predict(grid).min()) < 1e-9


def test_combined_network_is_the_mean_of_its_members() -> None:
    """combine_networks returns one network whose output equals the mean of the members, and refuses deep networks."""
    import torch

    from src.models import SurrogateFNN, combine_networks

    torch.manual_seed(0)
    members = [SurrogateFNN(4, 3, [6]) for _ in range(5)]
    for m in members:
        with torch.no_grad():
            for p in m.parameters():
                p.normal_()
    x = torch.randn(200, 4, dtype=torch.float64)
    merged = combine_networks(members)
    with torch.no_grad():
        mean = torch.stack([m(x) for m in members]).mean(dim=0)
        assert merged.hidden_layers == [30]
        assert torch.max(torch.abs(merged(x) - mean)).item() < 1e-12
    try:
        combine_networks([SurrogateFNN(4, 3, [6, 6])])
    except ValueError:
        return
    raise AssertionError("a network with two hidden layers was accepted")


def test_budget_snapshot_equals_a_run_with_that_budget() -> None:
    from src.models import TrainingBudget, _fit_one

    rng = np.random.default_rng(0)
    x = rng.uniform(size=(120, 5))
    y = np.column_stack([x.sum(axis=1), x[:, 0] * x[:, 1]])
    args = (x[:80], y[:80], x[80:100], y[80:100], [8], "ReLU", 1e-3, 1e-5, 42)
    long_model, sx, sy, hist = _fit_one(*args, TrainingBudget(max_epochs=40, batch_size=16), snapshots=(20,))
    long_model.load_state_dict(hist["snapshots"][20])
    short_model, *_ = _fit_one(*args, TrainingBudget(max_epochs=20, batch_size=16))
    assert np.allclose(predict(long_model, x[100:], sx, sy), predict(short_model, x[100:], sx, sy), atol=1e-12)


def test_life_floor_and_make_up_cap_build_together() -> None:
    from src.models import fit_linear_response

    cfg = ProcessConfig()
    raw = pd.read_csv(ROOT / PipelinePaths().raw_data_path)
    clean, _ = DatasetPipeline(list(cfg.input_cols) + list(cfg.output_cols), cfg).validate_and_clean(
        raw, expected_rows=cfg.expected_n_samples)
    x = clean[list(cfg.input_cols)].to_numpy(float)
    t_resp = fit_linear_response("reactor_outlet_temp_c", x, clean["outlet_temp_c"].to_numpy(float), x,
                                 clean["outlet_temp_c"].to_numpy(float))
    with tempfile.TemporaryDirectory() as tmp:
        s = _setup(Path(tmp))
        m = build_operating_point_model(W, s["onnx"], s["scaling"], cfg, Specification(dict(cfg.spec_limits)),
                                        responses=ProcessResponses({"reactor_outlet_temp_c": t_resp}, 343.0),
                                        make_up_cap=500.0, life_floor=1.0, augmecon_delta=1e-3)
    assert m.life_floor.equality is False and m.make_up_cap.equality
