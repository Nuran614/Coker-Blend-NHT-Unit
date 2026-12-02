"""Exact interventional Shapley values and Sobol' indices of the surrogate outputs. With five axes all 2^5 = 32
coalitions are enumerated, so no sampling is needed. The value of a coalition S for a row x is the mean prediction
with the axes in S fixed at x and the others taken from background rows.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from itertools import combinations
from math import factorial

import numpy as np
import pandas as pd


def _coalitions(n_features: int) -> list[tuple[int, ...]]:
    return [s for k in range(n_features + 1) for s in combinations(range(n_features), k)]


def _coalition_value_fn(predict_fn: Callable[[np.ndarray], np.ndarray], rows: np.ndarray, background: np.ndarray,
                        coalition: tuple[int, ...]) -> np.ndarray:
    hybrid = np.broadcast_to(background, (len(rows), len(background), background.shape[1])).copy()
    if coalition:
        hybrid[:, :, list(coalition)] = rows[:, None, list(coalition)]
    pred = np.asarray(predict_fn(hybrid.reshape(-1, background.shape[1])), dtype=float)
    return pred.reshape(len(rows), len(background), -1).mean(axis=1)


class NoPurgePurity:
    """Recycle purity with the purge closed, as a quadratic least-squares fit in (w, H2/HC, T, P) to the runs solved at
    the smallest purge split. A purge can only raise the purity, so a target below this value cannot be reached: the
    loop settles at it, as the corpus runs above their target show.
    """
    def __init__(self, coef: np.ndarray, center: np.ndarray, scale: np.ndarray):
        self.coef, self.center, self.scale = coef, center, scale

    @staticmethod
    def _features(z: np.ndarray) -> np.ndarray:
        i, j = np.triu_indices(z.shape[1])
        return np.column_stack([np.ones(len(z)), z, z[:, i] * z[:, j]])

    @classmethod
    def fit(cls, axes: np.ndarray, purity: np.ndarray) -> NoPurgePurity:
        """axes: (w, H2/HC, T, P) rows at the smallest split; purity: the purity they reached."""
        axes = np.asarray(axes, dtype=float)
        center, scale = axes.mean(axis=0), axes.std(axis=0)
        coef = np.linalg.lstsq(cls._features((axes - center) / scale), np.asarray(purity, dtype=float), rcond=None)[0]
        return cls(coef, center, scale)

    def __call__(self, axes: np.ndarray) -> np.ndarray:
        return self._features((np.asarray(axes, dtype=float) - self.center) / self.scale) @ self.coef


class DesignAxisPredictor:
    """The surrogate as a function of the design axes (w, H2/HC, T, P, purity): F = H2/HC x V(w) / 23.64 with V(w) =
    V_SR / (1 - w/100). The design axes were sampled independently, so mixing the axes of two rows stays inside the
    sampled region; on the model inputs it would not, because F follows from H2/HC and w. Picklable, for the worker
    processes. With purity_floor the purity axis is a target and the input is the purity reached, max(target, floor);
    without it the purity passes through unchanged.
    """
    def __init__(self, predict_fn: Callable[[np.ndarray], np.ndarray], sr_flow_m3_h: float, molar_to_stdm3: float,
                 purity_floor: NoPurgePurity | None = None):
        self.predict_fn, self.sr_flow_m3_h, self.molar_to_stdm3 = predict_fn, sr_flow_m3_h, molar_to_stdm3
        self.purity_floor = purity_floor

    def to_inputs(self, u: np.ndarray) -> np.ndarray:
        """Model inputs (w, T, P, F, purity) of design-axis rows."""
        u = np.asarray(u, dtype=float)
        w, ratio, t, p = u[:, 0], u[:, 1], u[:, 2], u[:, 3]
        f = ratio * self.sr_flow_m3_h / (1.0 - w / 100.0) / self.molar_to_stdm3
        purity = u[:, 4:]
        if self.purity_floor is not None:
            purity = np.maximum(purity[:, 0], self.purity_floor(u[:, :4]))[:, None]
        return np.column_stack([w, t, p, f, purity])

    def __call__(self, u: np.ndarray) -> np.ndarray:
        return np.asarray(self.predict_fn(self.to_inputs(u)), dtype=float)


def exact_shapley_values_fn(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    x_explain: np.ndarray,
    x_background: np.ndarray,
    n_jobs: int | None = None,
    rows_per_task: int = 8,
) -> dict[str, np.ndarray | float]:
    """Exact interventional Shapley values of a prediction function in physical units. Coalitions x rows x background
    rows predictions, so coalitions and row blocks run on worker processes; predict_fn must be picklable.
    additivity_error compares base + sum phi with predict_fn(x) evaluated on its own.
    """
    import os

    from joblib import Parallel, delayed

    x_explain, x_background = np.asarray(x_explain, dtype=float), np.asarray(x_background, dtype=float)
    n_features = x_explain.shape[1]
    coalitions = _coalitions(n_features)
    blocks = [x_explain[i:i + rows_per_task] for i in range(0, len(x_explain), rows_per_task)]
    n_jobs = n_jobs or max(1, (os.cpu_count() or 2) - 2)
    parts = Parallel(n_jobs=n_jobs)(delayed(_coalition_value_fn)(predict_fn, b, x_background, s)
                                    for s in coalitions for b in blocks)
    value = {s: np.concatenate(parts[i * len(blocks):(i + 1) * len(blocks)]) for i, s in enumerate(coalitions)}
    phi = np.zeros((len(x_explain), n_features, value[()].shape[1]))
    for j in range(n_features):
        for s, v_without_j in value.items():
            if j in s:
                continue
            weight = factorial(len(s)) * factorial(n_features - len(s) - 1) / factorial(n_features)
            phi[:, j] += weight * (value[tuple(sorted((*s, j)))] - v_without_j)
    base = value[()][0]
    full = np.asarray(predict_fn(x_explain), dtype=float)
    additivity = float(np.max(np.abs(phi.sum(axis=1) + base - full)))
    return {"phi": phi, "base": base, "additivity_error": additivity}


def sobol_indices(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    axis_bounds: dict[str, tuple[float, float]],
    to_model_inputs: Callable[[np.ndarray], np.ndarray],
    output_names: list[str],
    n: int = 2**16,
    n_boot: int = 1000,
    seed: int = 42,
    levels: Mapping[str, Sequence[float]] | None = None,
) -> pd.DataFrame:
    """First-order S_j and total S_Tj Sobol' indices of every output over independently and uniformly sampled axes; S_Tj
    - S_j is the share of the variance due to interactions. to_model_inputs maps an axis sample to the model inputs.
    Saltelli's estimator for S_j and Jansen's for S_Tj, N (d + 2) evaluations. Plain Monte Carlo rows, so they are
    independent for the bootstrap (95 % percentile intervals over 1,000 resamples). N = 2^16: at 2^12 the energy
    index broke S_j <= S_Tj by 0.10.
    """
    rng = np.random.default_rng(seed)
    names = list(axis_bounds)
    lo = np.array([axis_bounds[a][0] for a in names], dtype=float)
    hi = np.array([axis_bounds[a][1] for a in names], dtype=float)
    d = len(names)
    a_mat = lo + rng.random((n, d)) * (hi - lo)
    b_mat = lo + rng.random((n, d)) * (hi - lo)
    # An axis given as levels is drawn uniformly from them (the 31 sampled blends), so the indices rest on the blends
    # the design simulated and not on interpolation between them; the estimators need independent axes only.
    for j, a in enumerate(names):
        if levels and a in levels:
            values = np.asarray(levels[a], dtype=float)
            a_mat[:, j], b_mat[:, j] = rng.choice(values, n), rng.choice(values, n)

    def f(u: np.ndarray) -> np.ndarray:
        return np.asarray(predict_fn(to_model_inputs(u)), dtype=float)

    f_a, f_b = f(a_mat), f(b_mat)
    f_ab = np.empty((d, n, f_a.shape[1]))
    for j in range(d):
        hybrid = a_mat.copy()
        hybrid[:, j] = b_mat[:, j]
        f_ab[j] = f(hybrid)

    def estimate(idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        fa, fb, fab = f_a[idx], f_b[idx], f_ab[:, idx]
        both = np.concatenate([fa, fb])
        var = np.var(both, axis=0)
        # f_B is centred: E[f_AB - f_A] = 0, so the mean of the estimator is unchanged and its variance loses the
        # mean(f)^2 term, large when an output's mean is large next to its spread (RON loss).
        s1 = np.mean((fb - both.mean(axis=0))[None] * (fab - fa[None]), axis=1) / var
        st = 0.5 * np.mean((fa[None] - fab) ** 2, axis=1) / var
        return s1, st

    s1, st = estimate(np.arange(n))
    boot = [estimate(rng.integers(0, n, n)) for _ in range(n_boot)]
    s1_b, st_b = np.array([b[0] for b in boot]), np.array([b[1] for b in boot])
    rows = []
    for k, out in enumerate(output_names):
        for j, axis in enumerate(names):
            rows.append({
                "output": out, "axis": axis,
                "S1": s1[j, k], "S1_low": np.percentile(s1_b[:, j, k], 2.5), "S1_high": np.percentile(s1_b[:, j, k], 97.5),
                "ST": st[j, k], "ST_low": np.percentile(st_b[:, j, k], 2.5), "ST_high": np.percentile(st_b[:, j, k], 97.5),
                "interaction_share": st[j, k] - s1[j, k],
            })
    return pd.DataFrame(rows)
