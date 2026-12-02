"""Stage 1: cleaning rules, design audit, development/holdout split, outlier scores, leverage and the extrapolation
domain (METHODOLOGY.md section 2).
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split

from src.config import ProcessConfig


class DataIntegrityError(ValueError):
    """The dataset breaks a rule the pipeline relies on (columns, row count, flags, identities)."""


def file_sha256(path: str | Path) -> str:
    """SHA-256 of a file, read in 1 MiB blocks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _as_bool(series: pd.Series, name: str) -> pd.Series:
    """Parse a flag column; the string "False" must map to False, not to a truthy non-empty string."""
    if series.dtype == bool:
        return series
    lookup = {"true": True, "false": False, "1": True, "0": False}
    mapped = series.astype(str).str.strip().str.lower().map(lookup)
    if mapped.isna().any():
        raise DataIntegrityError(f"Column '{name}' contains values that are not boolean flags.")
    return mapped.astype(bool)


_MAKE_UP_SOURCES = ("make_up_h2_contained_kgmole_h", "separator_gas_molar_flow_kgmole_h", "recycle_h2_purity_tee",
                    "purge_h2_molar_flow_kgmole_h", "rcy_inlet_h2_kgmole_h")


def add_make_up_hydrogen(df: pd.DataFrame) -> pd.DataFrame:
    """Add make_up_h2_kmol_h, the make-up hydrogen corrected for the stream cutter.

    The cutter RH -> RH/REF in the HYSYS case loses hydrogen (28 % of the make-up in the median run). The make-up a
    hydrogen-conserving loop needs is the make-up read (D3 x I1) less that loss: H2 leaving the tee towards the
    compressor (Sep_gas x tee purity - tail gas H2) minus H2 entering the recycle block (J3). With it the loop balance
    closes to the recycle tolerance. The frame is returned unchanged when the column exists or a source is missing.
    """
    if "make_up_h2_kmol_h" in df.columns or not set(_MAKE_UP_SOURCES) <= set(df.columns):
        return df
    cutter_loss = (df["separator_gas_molar_flow_kgmole_h"] * df["recycle_h2_purity_tee"]
                   - df["purge_h2_molar_flow_kgmole_h"] - df["rcy_inlet_h2_kgmole_h"])
    make_up = df["make_up_h2_contained_kgmole_h"] - cutter_loss
    if not (make_up > 0).all():
        raise DataIntegrityError("The cutter-corrected make-up hydrogen is not positive in every row.")
    return df.assign(make_up_h2_kmol_h=make_up)


class DatasetPipeline:
    """Column renaming, integrity audit and deterministic validity rules; every removed row is counted in the report."""
    _FLAG_COLUMNS = ("is_converged", "is_physically_valid")

    def __init__(self, required_cols: Sequence[str], config: ProcessConfig):
        self.required_cols = list(required_cols)
        self.config = config
        self.rename_map = dict(config.scientific_to_legacy_cols)
        self.half_unit = 0.5 * 10.0 ** (-config.recorded_decimals)

    def apply_column_mapping(self, df: pd.DataFrame) -> pd.DataFrame:
        """Rename the CSV headers to internal names, add the make-up hydrogen and require numeric required columns."""
        present = {old: new for old, new in self.rename_map.items() if old in df.columns}
        mapped = df.rename(columns=present).copy()
        mapped = add_make_up_hydrogen(mapped)
        missing = [c for c in self.required_cols if c not in mapped.columns]
        if missing:
            raise DataIntegrityError(f"Required columns are missing after header mapping: {missing}")
        before = mapped[self.required_cols].isna().sum()
        for col in self.required_cols:
            mapped[col] = pd.to_numeric(mapped[col], errors="coerce")
        created = mapped[self.required_cols].isna().sum() - before
        if (created > 0).any():
            raise DataIntegrityError(f"Non-numeric entries found in required columns: {created[created > 0].to_dict()}")
        return mapped

    def audit_integrity(self, df: pd.DataFrame) -> dict[str, Any]:
        """Count raw rows, flags and missing or infinite values; absent flag columns are reported as None."""
        mapped = self.apply_column_mapping(df)
        flags = {
            name: int(_as_bool(mapped[name], name).sum()) if name in mapped.columns else None
            for name in self._FLAG_COLUMNS
        }
        numeric = mapped[self.required_cols].to_numpy(dtype=float)
        return {
            "total_raw_samples": len(mapped),
            "converged_samples": flags["is_converged"],
            "physically_valid_samples": flags["is_physically_valid"],
            "missing_values": int(np.isnan(numeric).sum()),
            "infinite_values": int(np.isinf(numeric).sum()),
        }

    def _check_identities(self, df: pd.DataFrame) -> dict[str, dict[str, float | bool]]:
        """Check the energy identities of the stored columns; they are reported, never used to drop rows."""
        checks: dict[str, dict[str, float | bool]] = {}

        def record(name: str, lhs: pd.Series, rhs: pd.Series, tol: float | pd.Series) -> None:
            """Store one identity check; the sides may differ by the rounding of their terms (half a last decimal each)."""
            excess = (lhs - rhs).abs() - tol
            checks[name] = {"max_abs_diff_kw": float((lhs - rhs).abs().max()),
                            "max_excess_over_rounding_kw": float(excess.max()),
                            "within_tolerance": bool((excess <= 1e-9).all())}

        if {"e_total_kw", "q_furnace_fuel_kw", "w_elec_total_kw"} <= set(df.columns):
            record("e_total = q_furnace_fuel + w_elec", df["e_total_kw"], df["q_furnace_fuel_kw"] + df["w_elec_total_kw"],
                   self.half_unit)
        parts = ["q_coker_kw", "q_sr_kw", "q_wash_water_kw", "ac100_fan_kw", "qc1_kw", "make_up_compressor_kw"]
        if {"w_elec_total_kw", *parts} <= set(df.columns):
            # w_elec and the fan are rounded; the pump and compressor powers are stored as read.
            record("w_elec = pumps + fan + compressor", df["w_elec_total_kw"], df[parts].sum(axis=1), 2 * self.half_unit)
        if {"q_furnace_fuel_kw", "fuel_gas_mass_flow_kg_h", "fuel_gas_mass_lhv_kj_kg"} <= set(df.columns):
            record(
                "q_furnace_fuel = fuel * LHV / 3600",
                df["q_furnace_fuel_kw"],
                df["fuel_gas_mass_flow_kg_h"] * df["fuel_gas_mass_lhv_kj_kg"] / 3600.0,
                self.half_unit * (1.0 + df["fuel_gas_mass_lhv_kj_kg"] / 3600.0),
            )
        return checks

    def validate_and_clean(
        self, df: pd.DataFrame, expected_rows: int | None = None
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Apply the validity rules and return the cleaned rows and a report of every removal.

        The simulator is deterministic: a row is wrong only if the flowsheet did not converge or breaks physics, so
        nothing is trimmed by density or distance. A row count other than expected_rows raises.
        """
        mapped = self.apply_column_mapping(df)
        if expected_rows is not None and len(mapped) != expected_rows:
            raise DataIntegrityError(f"Expected {expected_rows} rows, found {len(mapped)}.")
        physics_cols = ("delta_t_c", "outlet_temp_c", "ron_loss")
        cfg = self.config
        design = DesignAudit(cfg)
        axes = design.design_axes(mapped)
        outside = pd.Series(False, index=mapped.index)
        for col, (lo, hi) in design.design_bounds().items():
            outside |= (axes[col] < lo - DesignAudit.BOUND_TOL[col]) | (axes[col] > hi + DesignAudit.BOUND_TOL[col])
        rules = {
            "missing_values": mapped[[*self.required_cols, "mass_balance_error", *physics_cols]].isna().any(axis=1),
            # sample_id differs between rows, so a repeated design point is found on the inputs.
            "duplicate_rows": mapped.duplicated(subset=list(cfg.input_cols), keep="first"),
            "not_converged": ~_as_bool(mapped["is_converged"], "is_converged"),
            "not_physically_valid": ~_as_bool(mapped["is_physically_valid"], "is_physically_valid"),
            "bed_temperature_rise_negative": mapped["delta_t_c"] < 0.0,
            "outlet_temperature_above_limit": mapped["outlet_temp_c"] > cfg.max_outlet_temp_c,
            "input_outside_design_range": outside,
        }
        keep = pd.Series(True, index=mapped.index)
        report: dict[str, Any] = {"n_input": len(mapped)}
        for name, violated in rules.items():
            report[f"removed_{name}"] = int(violated.sum())
            keep &= ~violated
        report["mass_balance_max_fraction"] = float(mapped["mass_balance_error"].max())
        report["identity_checks"] = self._check_identities(mapped)
        cleaned = mapped.loc[keep].reset_index(drop=True)
        report["n_output"] = len(cleaned)
        if expected_rows is not None and len(cleaned) != expected_rows:
            raise DataIntegrityError(f"Cleaning retained {len(cleaned)} of {expected_rows} rows: {report}")
        return cleaned, report


class DesignAudit:
    """Checks of the sampling design. A Latin hypercube puts one point in each of n equal strata of every axis. The
    design axes are w, H2/HC, T, P and the purity target; the gas flow F and the purity reached follow from them.
    """
    # Admissible overshoot of a bound: 0.01 for H2/HC (recomputed from rounded flows), 1e-6 for round-off elsewhere.
    BOUND_TOL: Mapping[str, float] = MappingProxyType(
        {"coker_percent": 1e-6, "h2_hc_ratio": 0.01, "inlet_temp_c": 1e-6, "reactor_pressure_kpa": 1e-6,
         "recycle_h2_purity_target": 1e-6, "recycle_h2_purity_tee": 1e-6}
    )

    def __init__(self, config: ProcessConfig):
        self.config = config

    def design_axes(self, df: pd.DataFrame) -> pd.DataFrame:
        """The sampled axes (w, H2/HC, T, P, purity target) of every row; H2/HC is recomputed from F and the feed."""
        ratio = df["h2_flow_kgmole_h"] * self.config.molar_to_stdm3 / df["total_feed_m3_h"]
        return pd.DataFrame({
            "coker_percent": df["coker_percent"],
            "h2_hc_ratio": ratio,
            "inlet_temp_c": df["inlet_temp_c"],
            "reactor_pressure_kpa": df["reactor_pressure_kpa"],
            "recycle_h2_purity_target": df["recycle_h2_purity_target"],
        })

    def design_bounds(self) -> dict[str, tuple[float, float]]:
        """Sampling ranges of the design axes (WINCOM.py SamplingConfig)."""
        cfg = self.config
        return {
            "coker_percent": cfg.phys_coker_bounds,
            "h2_hc_ratio": cfg.design_ratio_bounds,
            "inlet_temp_c": cfg.phys_temp_bounds,
            "reactor_pressure_kpa": cfg.phys_pressure_bounds,
            "recycle_h2_purity_target": cfg.design_purity_bounds,
        }

    def _feed_flow(self, coker: np.ndarray) -> np.ndarray:
        return self.config.sr_flow_baseline_m3_h / (1.0 - np.asarray(coker, dtype=float) / 100.0)

    def audit(self, df: pd.DataFrame) -> dict[str, Any]:
        """Stratum occupancy over the corpus and inside each blend level (a sliced Latin hypercube; optima are read per
        blend). Strata are those of the 31 x 129 design, so an empty stratum is a rejected run.
        """
        axes = self.design_axes(df)
        lo_w, hi_w = self.config.phys_coker_bounds
        n = (int(hi_w) - int(lo_w) + 1) * self.config.design_runs_per_level
        report: dict[str, Any] = {"n": len(axes), "n_design": n, "axes": {}}
        for col, (lo, hi) in self.design_bounds().items():
            values = axes[col].to_numpy(dtype=float)
            entry: dict[str, Any] = {"unique_values": int(pd.Series(values).nunique())}
            if col == "coker_percent":  # integer-valued: strata at n are undefined, report the count per level instead
                observed = np.array([(values == level).sum() for level in np.arange(int(lo), int(hi) + 1)])
                entry.update(points_per_level_min=int(observed.min()), points_per_level_max=int(observed.max()))
            else:
                stratum = np.clip(np.floor((values - lo) / (hi - lo) * n).astype(int), 0, n - 1)
                counts = np.bincount(stratum, minlength=n)
                entry.update(
                    empty_strata_fraction_at_n=float((counts == 0).mean()),
                    max_points_per_stratum_at_n=int(counts.max()),
                )
            report["axes"][col] = entry
        continuous = [c for c in report["axes"] if c != "coker_percent"]
        report["is_latin_hypercube_at_n"] = all(
            report["axes"][c]["empty_strata_fraction_at_n"] == 0.0 and report["axes"][c]["max_points_per_stratum_at_n"] <= 1
            for c in continuous
        )
        report["slices"] = self._slice_audit(axes, continuous)
        return report

    def _slice_audit(self, axes: pd.DataFrame, continuous: Sequence[str]) -> dict[str, Any]:
        blend = axes["coker_percent"].to_numpy(dtype=float)
        bounds = self.design_bounds()
        empty, gaps, sizes = [], [], []
        for level in np.unique(blend):
            rows = axes.loc[blend == level, list(continuous)].to_numpy(dtype=float)
            sizes.append(len(rows))
            m = self.config.design_runs_per_level
            if len(rows) < 2:
                continue
            for k, col in enumerate(continuous):
                lo, hi = bounds[col]
                u = np.sort(np.clip((rows[:, k] - lo) / (hi - lo), 0.0, 1.0))
                stratum = np.clip(np.floor(u * m).astype(int), 0, m - 1)
                empty.append(float((np.bincount(stratum, minlength=m) == 0).mean()))
                gaps.append(float(np.diff(u).max() * m))
        if not empty:
            return {"n_slices": len(sizes), "checked": False}
        return {
            "n_slices": len(sizes),
            "points_per_slice_min": int(min(sizes)),
            "points_per_slice_max": int(max(sizes)),
            "empty_strata_fraction_mean": float(np.mean(empty)),
            "empty_strata_fraction_max": float(np.max(empty)),
            # In units of the mean spacing; an exact Latin hypercube on m levels cannot exceed 2.
            "largest_gap_mean": float(np.mean(gaps)),
            "largest_gap_max": float(np.max(gaps)),
            "every_slice_is_latin_hypercube": bool(np.max(empty) == 0.0),
        }

    def expected_histograms(self, df: pd.DataFrame, columns: Sequence[str]) -> dict[str, dict[str, np.ndarray]]:
        """Bin edges and the counts uniform sampling of the documented ranges predicts."""
        n = len(df)
        cfg = self.config
        c_lo, c_hi = cfg.phys_coker_bounds
        levels = np.arange(int(c_lo), int(c_hi) + 1)
        r_lo, r_hi = cfg.design_ratio_bounds
        out: dict[str, dict[str, np.ndarray]] = {}
        for col in columns:
            if col == "coker_percent":
                edges = np.arange(c_lo - 0.5, c_hi + 1.5, 1.0)
                prob = np.full(len(levels), 1.0 / len(levels))
            elif col in ("inlet_temp_c", "reactor_pressure_kpa", "h2_hc_ratio", "recycle_h2_purity_target"):
                lo, hi = self.design_bounds()[col]
                edges = np.linspace(lo, hi, 21)
                prob = np.full(20, 1.0 / 20)
            elif col == "h2_flow_kgmole_h":
                edges = np.linspace(*cfg.phys_h2_flow_bounds, 21)
                lower = r_lo * self._feed_flow(levels) / cfg.molar_to_stdm3
                upper = r_hi * self._feed_flow(levels) / cfg.molar_to_stdm3
                prob = np.zeros(20)
                for a, b in zip(lower, upper):
                    overlap = np.clip(np.minimum(edges[1:], b) - np.maximum(edges[:-1], a), 0.0, None)
                    prob += overlap / (b - a)
                prob /= len(levels)
            else:
                continue
            out[col] = {"edges": edges, "expected": n * prob}
        return out

    def support_lines(self, coker_grid: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """H2/HC limits of the sampled region in the (w, F) plane."""
        cfg = self.config
        grid = np.linspace(*cfg.phys_coker_bounds, 200) if coker_grid is None else np.asarray(coker_grid, dtype=float)
        flow = self._feed_flow(grid) / cfg.molar_to_stdm3
        return grid, cfg.design_ratio_bounds[0] * flow, cfg.design_ratio_bounds[1] * flow

    def to_unit_cube(self, df: pd.DataFrame) -> np.ndarray:
        """Design axes scaled to [0, 1] by their sampling ranges."""
        axes = self.design_axes(df)
        cols = list(self.design_bounds())
        lo = np.array([self.design_bounds()[c][0] for c in cols])
        hi = np.array([self.design_bounds()[c][1] for c in cols])
        return np.clip((axes[cols].to_numpy(dtype=float) - lo) / (hi - lo), 0.0, 1.0)

    def space_filling_metrics(self, df: pd.DataFrame, n_reference: int = 20, seed: int = 42) -> dict[str, Any]:
        """Smallest pairwise distance (the criterion the design was chosen on) and centred L2 discrepancy on the design
        axes, next to the median of n_reference independent uniform samples of the same size.
        """
        from scipy.spatial.distance import pdist
        from scipy.stats import qmc

        unit = self.to_unit_cube(df)
        c_lo, c_hi = self.config.phys_coker_bounds
        n_levels = int(c_hi - c_lo) + 1
        rng = np.random.default_rng(seed)
        ref_cd, ref_cd3, ref_md = [], [], []
        for _ in range(n_reference):
            sample = rng.random(unit.shape)
            sample[:, 0] = rng.integers(0, n_levels, len(unit)) / (n_levels - 1)
            ref_cd.append(qmc.discrepancy(sample, method="CD"))
            ref_cd3.append(qmc.discrepancy(sample[:, 1:], method="CD"))
            ref_md.append(pdist(sample).min())
        return {
            "n": len(unit),
            "centred_l2_discrepancy": float(qmc.discrepancy(unit, method="CD")),
            "centred_l2_discrepancy_iid_median": float(np.median(ref_cd)),
            "centred_l2_discrepancy_continuous": float(qmc.discrepancy(unit[:, 1:], method="CD")),
            "centred_l2_discrepancy_continuous_iid_median": float(np.median(ref_cd3)),
            "min_pairwise_distance": float(pdist(unit).min()),
            "min_pairwise_distance_iid_median": float(np.median(ref_md)),
            "n_reference_samples": n_reference,
            "blend_levels": n_levels,
        }

    def in_design_domain(self, x_inputs: np.ndarray) -> np.ndarray:
        """True where a row of network inputs lies in the sampled region: w, T, P and the purity reached in range, and F
        between the H2/HC limits at the feed flow of its blend.
        """
        cfg = self.config
        x = np.asarray(x_inputs, dtype=float)
        col = {c: x[:, i] for i, c in enumerate(cfg.input_cols)}
        ratio = col["h2_flow_kgmole_h"] * cfg.molar_to_stdm3 / self._feed_flow(np.clip(col["coker_percent"], None, 99.0))
        checks = {"coker_percent": (col["coker_percent"], cfg.phys_coker_bounds),
                  "h2_hc_ratio": (ratio, cfg.design_ratio_bounds),
                  "inlet_temp_c": (col["inlet_temp_c"], cfg.phys_temp_bounds),
                  "reactor_pressure_kpa": (col["reactor_pressure_kpa"], cfg.phys_pressure_bounds),
                  "recycle_h2_purity_tee": (col["recycle_h2_purity_tee"], cfg.phys_purity_bounds)}
        inside = np.ones(len(x), dtype=bool)
        for name, (values, (lo, hi)) in checks.items():
            inside &= (values >= lo - self.BOUND_TOL[name]) & (values <= hi + self.BOUND_TOL[name])
        return inside

    def holdout_coverage(self, df: pd.DataFrame, dev_idx: np.ndarray, test_idx: np.ndarray) -> dict[str, float]:
        """Nearest-neighbour distances on the unit design cube, holdout to development against within development: a
        holdout row much farther out would test the surrogate where it extrapolates.
        """
        from scipy.spatial import cKDTree

        unit = self.to_unit_cube(df)
        tree = cKDTree(unit[dev_idx])
        d_dev = tree.query(unit[dev_idx], k=2)[0][:, 1]
        d_test = tree.query(unit[test_idx], k=1)[0]
        return {
            "dev_nn_median": float(np.median(d_dev)),
            "dev_nn_p99": float(np.percentile(d_dev, 99)),
            "dev_nn_max": float(d_dev.max()),
            "test_to_dev_nn_median": float(np.median(d_test)),
            "test_to_dev_nn_max": float(d_test.max()),
            "test_beyond_dev_nn_max_fraction": float(np.mean(d_test > d_dev.max())),
        }


class MahalanobisLeverage:
    """Mahalanobis distance D of the inputs from the development centroid, a leverage diagnostic: h = 1/n + D^2/(n - 1)
    is the hat-matrix diagonal of a linear fit with intercept. Not the applicability domain: its level sets are
    ellipsoids and the sampled region is not (ellipsoid_box_mismatch).
    """
    def fit(self, x_dev: np.ndarray) -> MahalanobisLeverage:
        """Mean, covariance and its Cholesky factor of the development inputs."""
        x = np.asarray(x_dev, dtype=float)
        self.n_dev = len(x)
        self.mu = x.mean(axis=0)
        self.cov = np.cov(x, rowvar=False)
        self._chol = np.linalg.cholesky(self.cov)  # raises if S is not positive definite; no ridge is added
        self.d_max_dev = float(self.distance(x).max())
        return self

    def distance(self, x: np.ndarray) -> np.ndarray:
        """Mahalanobis distance D of each row."""
        from scipy.linalg import solve_triangular

        z = solve_triangular(self._chol, (np.asarray(x, dtype=float) - self.mu).T, lower=True)
        return np.sqrt(np.einsum("ij,ij->j", z, z))

    def leverage(self, x: np.ndarray) -> np.ndarray:
        """Leverage h of each row; exact for development rows, extrapolated elsewhere."""
        return 1.0 / self.n_dev + self.distance(x) ** 2 / (self.n_dev - 1)

    def ellipsoid_box_mismatch(self, design: DesignAudit, n_draws: int = 400_000, seed: int = 42) -> dict[str, float]:
        """Monte Carlo volume shares of the ellipsoid outside the sampled region and of the region outside the
        ellipsoid, and the reach of the ellipsoid along each input.
        """
        rng = np.random.default_rng(seed)
        half = self.d_max_dev * np.sqrt(np.diag(self.cov))
        draws = self.mu - half + rng.random((n_draws, len(self.mu))) * 2.0 * half
        in_ell = self.distance(draws) <= self.d_max_dev
        in_region = design.in_design_domain(draws)
        cfg = design.config
        lo, hi = np.array(list(cfg.input_bounds().values()), dtype=float).T
        box = lo + rng.random((n_draws, len(self.mu))) * (hi - lo)
        box = box[design.in_design_domain(box)]
        reach = self.d_max_dev / np.sqrt(np.diag(np.linalg.inv(self.cov)))
        return {
            "d_max_dev": self.d_max_dev,
            "ellipsoid_share_outside_region": float(np.mean(~in_region[in_ell])),
            "region_share_outside_ellipsoid": float(np.mean(self.distance(box) > self.d_max_dev)),
            **{f"axis_reach_{c}": [float(m - r), float(m + r)] for c, m, r in zip(cfg.input_cols, self.mu, reach)},
        }


class ExtrapolationDomain:
    """How far an operating point lies from the training runs, on inputs scaled to the unit cube. Two measures: the
    distance to the nearest development run, labelled I (within the threshold), II (up to twice it) or III (beyond);
    and the convex hull of the development inputs as facets A u + b <= 0, which the optimisation may offset outward
    by delta. The threshold is the 0.95 quantile of the development nearest-neighbour distances. Offset facets bound
    only the distance along each face normal, so claims rest on the nearest-neighbour distance.
    """
    def __init__(self, lower: Sequence[float], upper: Sequence[float], k: int = 1, quantile: float = 0.95):
        self.lower = np.asarray(lower, dtype=float)
        self.upper = np.asarray(upper, dtype=float)
        self.k, self.quantile = k, quantile

    def to_unit(self, x: np.ndarray) -> np.ndarray:
        """Inputs scaled to the unit cube of the input bounds."""
        return (np.asarray(x, dtype=float) - self.lower) / (self.upper - self.lower)

    def fit(self, x_dev: np.ndarray) -> ExtrapolationDomain:
        """Nearest-neighbour tree, threshold and hull facets of the development inputs."""
        from scipy.spatial import ConvexHull, cKDTree

        unit = self.to_unit(x_dev)
        self._tree = cKDTree(unit)
        # k + 1 neighbours for the development rows: the nearest one is the row itself.
        self.train_distance = self._tree.query(unit, k=self.k + 1)[0][:, self.k]
        self.threshold = float(np.quantile(self.train_distance, self.quantile))
        hull = ConvexHull(unit)
        self.facet_normals, self.facet_offsets = hull.equations[:, :-1], hull.equations[:, -1]
        return self

    def knn_distance(self, x: np.ndarray) -> np.ndarray:
        """Distance of each row to its k-th nearest development run, on the unit cube."""
        return self._tree.query(self.to_unit(x), k=self.k)[0].reshape(len(np.atleast_2d(x)), -1)[:, -1]

    def level(self, x: np.ndarray) -> np.ndarray:
        """Extrapolation level I, II or III of each row."""
        d = self.knn_distance(x)
        return np.where(d <= self.threshold, "I", np.where(d <= 2.0 * self.threshold, "II", "III"))

    def hull_margin(self, x: np.ndarray) -> np.ndarray:
        """max_k (A_k u + b_k) of each row: <= 0 inside the hull, the offset needed outside it."""
        # einsum, not @: numpy with Apple Accelerate raises false floating-point warnings from matmul.
        return (np.einsum("ij,kj->ik", self.to_unit(x), self.facet_normals) + self.facet_offsets).max(axis=1)

    def knee_threshold(self) -> float:
        """Knee of the sorted nearest-neighbour distances, for comparison only: the point farthest below the chord."""
        d = np.sort(self.train_distance)
        x = np.linspace(0.0, 1.0, len(d))
        y = (d - d[0]) / (d[-1] - d[0])
        return float(d[int(np.argmax(x - y))])

    def summary(self, x_test: np.ndarray) -> dict[str, float]:
        """Threshold, knee and the share of holdout rows within each measure."""
        d_test = self.knn_distance(x_test)
        knee = self.knee_threshold()
        return {
            "knee_threshold": knee,
            "development_within_knee": float(np.mean(self.train_distance <= knee)),
            "holdout_within_knee": float(np.mean(d_test <= knee)),
            "k": self.k, "quantile": self.quantile, "threshold": self.threshold,
            "train_distance_median": float(np.median(self.train_distance)),
            "train_distance_max": float(np.max(self.train_distance)),
            "holdout_within_threshold": float(np.mean(d_test <= self.threshold)),
            "holdout_inside_hull": float(np.mean(self.hull_margin(x_test) <= 0.0)),
            "n_facets": len(self.facet_offsets),
        }


def split_indices(n_samples: int, test_size: float = 0.25, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Random 75/25 development/holdout split. The ratio is a convention: the sqrt(p):1 rule holds for a model linear in
    p parameters, and no such p exists for the network (METHODOLOGY.md 2.3).
    """
    return train_test_split(np.arange(n_samples), test_size=test_size, random_state=seed, shuffle=True)


class IsolationForestScores:
    """Isolation Forest scores s on (inputs, responses), fitted on development rows: s near 1 marks a distinct anomaly,
    s <= 0.5 everywhere means none. Diagnostic only: in simulator data low density marks the design edges, not
    faults.
    """
    def __init__(self, n_estimators: int = 100, seed: int = 42):
        self.model = IsolationForest(n_estimators=n_estimators, contamination="auto", random_state=seed)

    def fit(self, x_dev: np.ndarray, y_dev: np.ndarray) -> IsolationForestScores:
        """Fit the forest on the development inputs and responses."""
        self.model.fit(np.hstack([x_dev, y_dev]))
        return self

    def score(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Anomaly score s of each row (scikit-learn's score_samples returns -s)."""
        return -self.model.score_samples(np.hstack([x, y]))

    @staticmethod
    def summary(scores: np.ndarray) -> dict[str, float]:
        """Maximum, 95th percentile, median and share above 0.5 of the scores."""
        return {
            "n": len(scores),
            "s_max": float(scores.max()),
            "s_p95": float(np.percentile(scores, 95)),
            "s_median": float(np.median(scores)),
            "fraction_s_above_0_5": float(np.mean(scores > 0.5)),
        }
