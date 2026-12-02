"""Stages 2-3: training, hyperparameter search, seeds, the C-MICL uncertainty model and linear process responses
(METHODOLOGY.md section 5). One TrainingBudget serves the search and the final models; early stopping always uses
rows taken from that fit's own training data; all seeds share one split and one pair of scalers; metrics use
unclipped predictions, as the ONNX graph returns them.
"""

from __future__ import annotations

import copy
import hashlib
import random
import time
from dataclasses import dataclass, field, replace
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import max_error, mean_absolute_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy and PyTorch and make float64 the PyTorch default."""
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002  (libraries such as scikit-learn draw from the legacy global generator)
    torch.manual_seed(seed)
    torch.set_default_dtype(torch.float64)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


@dataclass(frozen=True)
class TrainingBudget:
    """AdamW with the Adam defaults, batch 32, 20 % of the training rows for early stopping.

    Every fit runs all max_epochs and keeps the checkpoint with the lowest early-stopping loss; there is no patience and
    no learning-rate schedule. The grid search uses the 3,000-epoch default; the final models use the budget chosen by
    CrossValidationHPO.search_epoch_budget.
    """
    max_epochs: int = 3000
    batch_size: int = 32
    val_fraction: float = 0.20
    adam_betas: tuple[float, float] = (0.9, 0.999)
    adam_eps: float = 1e-8


def macro_nrmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean over targets of RMSE / SD of the target, so kW and ppmw count equally (NRMSE_k = sqrt(1 - R^2_k))."""
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2, axis=0))
    return float(np.mean(rmse / np.std(y_true, axis=0)))


def per_target_metrics(y_true: np.ndarray, y_pred: np.ndarray, names: list[str]) -> pd.DataFrame:
    """R^2, MAE, RMSE, NRMSE (RMSE / SD) and maximum absolute error of each target."""
    rows = []
    for k, name in enumerate(names):
        t, p = y_true[:, k], y_pred[:, k]
        rmse = float(np.sqrt(np.mean((t - p) ** 2)))
        rows.append({
            "target": name, "r2": float(r2_score(t, p)), "mae": float(mean_absolute_error(t, p)), "rmse": rmse,
            "nrmse": rmse / float(np.std(t)), "max_abs_error": float(max_error(t, p)),
        })
    return pd.DataFrame(rows)


class SurrogateFNN(nn.Module):
    """Float64 ReLU network: piecewise linear, so it has an exact MILP form; He initialisation."""
    def __init__(self, input_dim: int, output_dim: int, hidden_layers: list[int], activation_type: str = "ReLU"):
        super().__init__()
        if activation_type != "ReLU":
            raise ValueError(f"Unsupported activation '{activation_type}'; the surrogate network is ReLU.")
        self.input_dim, self.output_dim = input_dim, output_dim
        self.hidden_layers = list(hidden_layers)
        self.activation_type = activation_type

        layers: list[nn.Module] = []
        in_dim = input_dim
        for hidden_dim in hidden_layers:
            linear = nn.Linear(in_dim, hidden_dim, dtype=torch.float64)
            nn.init.kaiming_normal_(linear.weight, mode="fan_in", nonlinearity="relu")
            layers += [linear, nn.ReLU()]
            nn.init.zeros_(linear.bias)
            in_dim = hidden_dim
        output_layer = nn.Linear(in_dim, output_dim, dtype=torch.float64)
        nn.init.kaiming_normal_(output_layer.weight, mode="fan_in", nonlinearity="linear")
        nn.init.zeros_(output_layer.bias)
        layers.append(output_layer)
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def combine_networks(models: list[nn.Module]) -> SurrogateFNN:
    """The mean of single-hidden-layer networks that share the scalers is itself one such network: hidden layers
    stacked, output weights and biases averaged. Exact, so the ensemble enters ONNX, OMLT and the MILP as one
    network.
    """
    linears = [[m for m in model.network if isinstance(m, nn.Linear)] for model in models]
    if any(len(layers) != 2 for layers in linears):
        raise ValueError("combine_networks needs networks with exactly one hidden layer.")
    first, out = [layers[0] for layers in linears], [layers[1] for layers in linears]
    merged = SurrogateFNN(first[0].in_features, out[0].out_features, [sum(lin.out_features for lin in first)])
    hidden, output = merged.network[0], merged.network[2]
    with torch.no_grad():
        hidden.weight.copy_(torch.cat([lin.weight for lin in first]))
        hidden.bias.copy_(torch.cat([lin.bias for lin in first]))
        output.weight.copy_(torch.cat([lin.weight for lin in out], dim=1) / len(models))
        output.bias.copy_(torch.stack([lin.bias for lin in out]).mean(dim=0))
    return merged


def predict(model: nn.Module, x: np.ndarray, scaler_x: StandardScaler, scaler_y: StandardScaler) -> np.ndarray:
    """Unclipped predictions in physical units, the numbers the ONNX graph returns."""
    model.eval()
    with torch.inference_mode():
        out = model(torch.tensor(scaler_x.transform(x), dtype=torch.float64)).cpu().numpy()
    return scaler_y.inverse_transform(out)


def network_value_and_gradient(model: nn.Module, scaler_x: StandardScaler, scaler_y: StandardScaler, x: np.ndarray,
                               out_idx: int) -> tuple[float, np.ndarray]:
    """One output at one point and its exact gradient by automatic differentiation through scalers and network; for a
    ReLU network the gradient of the linear piece that contains x.
    """
    model.eval()
    xs = torch.tensor(np.asarray(x, dtype=float).reshape(1, -1), dtype=torch.float64, requires_grad=True)
    mean_x = torch.tensor(scaler_x.mean_, dtype=torch.float64)
    scale_x = torch.tensor(scaler_x.scale_, dtype=torch.float64)
    y = model((xs - mean_x) / scale_x)[0, out_idx] * float(scaler_y.scale_[out_idx]) + float(scaler_y.mean_[out_idx])
    (grad,) = torch.autograd.grad(y, xs)
    return float(y.detach()), grad.numpy().ravel()


def ensemble_spread(
    models: list[nn.Module], x: np.ndarray, scaler_x: StandardScaler, scaler_y: StandardScaler, y_scale: np.ndarray,
) -> np.ndarray:
    """Per row: between-member SD of each output divided by y_scale, averaged over outputs."""
    preds = np.stack([predict(m, x, scaler_x, scaler_y) for m in models])
    return np.mean(preds.std(axis=0) / np.asarray(y_scale).reshape(1, -1), axis=1)


class EarlyStoppingTrainer:
    """Mini-batch AdamW for the full budget, returning the checkpoint with the lowest early-stopping loss.
    history["best_epoch"] is 1-based.
    """
    def __init__(self, model: nn.Module, lr: float, weight_decay: float, budget: TrainingBudget | None = None):
        self.model = model
        self.budget = budget or TrainingBudget()
        self.optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay,
                                     betas=self.budget.adam_betas, eps=self.budget.adam_eps)
        self.criterion = nn.MSELoss()

    def fit(
        self, x_tr: np.ndarray, y_tr: np.ndarray, x_val: np.ndarray, y_val: np.ndarray, snapshots: tuple[int, ...] = ()
    ) -> tuple[nn.Module, dict[str, Any]]:
        """Inputs are already scaled. snapshots: epochs at which the best checkpoint so far is kept, so shorter budgets
        are scored from one run.
        """
        loader = DataLoader(
            TensorDataset(torch.tensor(x_tr, dtype=torch.float64), torch.tensor(y_tr, dtype=torch.float64)),
            batch_size=self.budget.batch_size, shuffle=True,
        )
        x_val_t, y_val_t = torch.tensor(x_val, dtype=torch.float64), torch.tensor(y_val, dtype=torch.float64)
        history: dict[str, Any] = {"train": [], "val": [], "snapshots": {}}
        best_loss, best_state = float("inf"), None
        for epoch in range(1, self.budget.max_epochs + 1):
            self.model.train()
            batch_losses = []
            for batch_x, batch_y in loader:
                self.optimizer.zero_grad()
                loss = self.criterion(self.model(batch_x), batch_y)
                loss.backward()
                self.optimizer.step()
                batch_losses.append(loss.item())
            self.model.eval()
            with torch.inference_mode():
                val_loss = float(self.criterion(self.model(x_val_t), y_val_t).item())
            history["train"].append(float(np.mean(batch_losses)))
            history["val"].append(val_loss)
            if val_loss < best_loss:
                best_loss, best_state = val_loss, copy.deepcopy(self.model.state_dict())
            if epoch in snapshots:
                history["snapshots"][epoch] = best_state
        if best_state is not None:
            self.model.load_state_dict(best_state)
        history["best_epoch"] = int(np.argmin(history["val"])) + 1
        history["epochs_run"] = len(history["val"])
        history["best_val_loss"] = best_loss
        return self.model, history


def _fit_one(
    x_tr: np.ndarray, y_tr: np.ndarray, x_val: np.ndarray, y_val: np.ndarray,
    arch: list[int], activation: str, lr: float, wd: float, seed: int, budget: TrainingBudget,
    snapshots: tuple[int, ...] = (),
) -> tuple[nn.Module, StandardScaler, StandardScaler, dict[str, Any]]:
    """Scalers are fitted on the training rows only."""
    scaler_x, scaler_y = StandardScaler().fit(x_tr), StandardScaler().fit(y_tr)
    set_seed(seed)
    model = SurrogateFNN(x_tr.shape[1], y_tr.shape[1], arch, activation)
    model, history = EarlyStoppingTrainer(model, lr=lr, weight_decay=wd, budget=budget).fit(
        scaler_x.transform(x_tr), scaler_y.transform(y_tr), scaler_x.transform(x_val), scaler_y.transform(y_val),
        snapshots)
    return model, scaler_x, scaler_y, history


DEFAULT_GRID: dict[str, list[Any]] = {
    # Widths on a logarithmic scale, one or two layers. The grid is fixed: every ReLU unit adds a binary to the MILP,
    # and on noise-free data a wider network keeps gaining a little; the 1-SE rule picks among these.
    "width": [50, 100],
    "depth": [1, 2],
    # Decades around 1e-3, the usual Adam step and the weight decay of the uncertainty network.
    "lr": [1e-4, 1e-3, 1e-2],
    "wd": [1e-5, 1e-4, 1e-3],
}
HPO_KEYS = ("width", "depth", "lr", "wd")


def _score_fold(x_fit: np.ndarray, y_fit: np.ndarray, x_stop: np.ndarray, y_stop: np.ndarray, x_sc: np.ndarray,
                y_sc: np.ndarray, width: int, depth: int, lr: float, wd: float, fold: int, activation: str, seed: int,
                budget: TrainingBudget) -> dict[str, Any]:
    """One configuration on one fold, in a worker process. One thread per worker: steps this small gain nothing from
    intra-op threads.
    """
    torch.set_num_threads(1)
    model, sx, sy, hist = _fit_one(x_fit, y_fit, x_stop, y_stop, [width] * depth, activation, lr, wd, seed, budget)
    pred = predict(model, x_sc, sx, sy)
    nrmse = np.sqrt(np.mean((y_sc - pred) ** 2, axis=0)) / np.std(y_sc, axis=0)
    return {"width": width, "depth": depth, "lr": lr, "wd": wd, "fold": fold, "macro_nrmse": float(nrmse.mean()),
            "macro_r2": float(np.mean([r2_score(y_sc[:, k], pred[:, k]) for k in range(y_sc.shape[1])])),
            **{f"nrmse_{k}": float(v) for k, v in enumerate(nrmse)},
            "best_epoch": hist["best_epoch"], "epochs_run": hist["epochs_run"]}


def _score_budgets(x_fit: np.ndarray, y_fit: np.ndarray, x_stop: np.ndarray, y_stop: np.ndarray, x_sc: np.ndarray,
                   y_sc: np.ndarray, arch: list[int], lr: float, wd: float, fold: int, activation: str, seed: int,
                   budget: TrainingBudget, epochs: tuple[int, ...]) -> list[dict[str, Any]]:
    """One fold of the selected configuration trained to the largest budget; the best checkpoint up to each budget is
    scored, which is what a run with that budget returns (same seed, same trajectory up to that epoch).
    """
    torch.set_num_threads(1)
    model, sx, sy, hist = _fit_one(x_fit, y_fit, x_stop, y_stop, arch, activation, lr, wd, seed,
                                   replace(budget, max_epochs=max(epochs)), snapshots=epochs)
    rows = []
    for e in epochs:
        model.load_state_dict(hist["snapshots"][e])
        pred = predict(model, x_sc, sx, sy)
        rows.append({"max_epochs": e, "fold": fold, "best_epoch": int(np.argmin(hist["val"][:e])) + 1,
                     "macro_nrmse": float(np.mean(np.sqrt(np.mean((y_sc - pred) ** 2, axis=0)) / np.std(y_sc, axis=0)))})
    return rows


class CrossValidationHPO:
    """Grid search scored by 5-fold cross-validation on the development rows; early stopping inside a fold uses that
    fold's training rows only. Selection by the one-standard-error rule with the number of ReLU units (= MILP
    binaries) as parsimony; among the fewest units inside the threshold the lowest CV error wins. A learning rate or
    weight decay that wins on its grid edge by more than one SE extends the grid by a decade. Finished folds are
    appended to hpo_<activation>_folds.partial.csv, so an interrupted search resumes.
    """
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        activation: str,
        n_splits: int = 5,
        seed: int = 42,
        grid: dict[str, list[Any]] | None = None,
        budget: TrainingBudget | None = None,
        output_names: list[str] | None = None,
        n_jobs: int | None = None,
    ):
        import os

        self.input_dim, self.output_dim = input_dim, output_dim
        self.activation = activation
        self.n_splits, self.seed = n_splits, seed
        self.grid = {k: list(v) for k, v in (grid or DEFAULT_GRID).items()}
        self.budget = budget or TrainingBudget()
        self.output_names = list(output_names) if output_names else [f"out{k}" for k in range(output_dim)]
        self.n_jobs = n_jobs or max(1, (os.cpu_count() or 2) - 2)

    def _settings(self) -> dict[str, Any]:
        b = self.budget
        return {"seed": self.seed, "n_splits": self.n_splits, "max_epochs": b.max_epochs, "batch_size": b.batch_size,
                "val_fraction": b.val_fraction}

    def search_best_configuration(self, x_dev: np.ndarray, y_dev: np.ndarray, reports_dir: str,
                                  max_extensions: int = 4) -> dict[str, Any]:
        """max_extensions only stops a grid that keeps moving; reaching it raises."""
        from joblib import Parallel, delayed

        out = Path(reports_dir)
        out.mkdir(parents=True, exist_ok=True)
        partial = out / f"hpo_{self.activation.lower()}_folds.partial.csv"
        # Folds scored on other data (another corpus, split or output set) are never resumed.
        digest = hashlib.sha256(np.ascontiguousarray(x_dev, dtype=float).tobytes())
        digest.update(np.ascontiguousarray(y_dev, dtype=float).tobytes())
        digest.update(",".join(self.output_names).encode())
        settings = {**self._settings(), "data_sha256": digest.hexdigest()}
        records: list[dict[str, Any]] = []
        # A file written under other resume keys (an older header) is set aside, not appended to.
        if partial.exists() and not set(settings) <= set(pd.read_csv(partial, nrows=0).columns):
            partial.replace(partial.with_suffix(".stale.csv"))
        if partial.exists():
            old = pd.read_csv(partial)
            same = np.ones(len(old), dtype=bool)
            for k, v in settings.items():
                same &= (old[k] == v).to_numpy() if k in old else False
            records = old[same].drop(columns=[c for c in settings if c in old]).to_dict("records")
            print(f"resuming: {len(records)} scored folds read from {partial.name}", flush=True)
            for key in ("lr", "wd"):       # a resumed search continues on the grid it had reached
                self.grid[key] = sorted({float(v) for v in self.grid[key]} | {float(r[key]) for r in records})
        splits = self._splits(x_dev, y_dev)
        steps = {"lr": 10.0, "wd": 10.0}
        t0 = time.time()
        for _ in range(max_extensions + 1):
            done = {(int(r["width"]), int(r["depth"]), float(r["lr"]), float(r["wd"]), int(r["fold"])) for r in records}
            tasks = [(w, d, lr, wd, f) for w, d, lr, wd in product(*(self.grid[k] for k in HPO_KEYS))
                     for f in range(self.n_splits) if (w, d, float(lr), float(wd), f) not in done]
            if tasks:
                print(f"{len(tasks)} fits on {self.n_jobs} workers; grid {self.grid}", flush=True)
            jobs = (delayed(_score_fold)(*splits[f], w, d, lr, wd, f, self.activation, self.seed, self.budget)
                    for w, d, lr, wd, f in tasks)
            every = max(1, len(tasks) // 10)   # progress about every 10 % of the fits
            for i, rec in enumerate(Parallel(n_jobs=self.n_jobs, return_as="generator_unordered")(jobs), start=1):
                records.append(rec)
                pd.DataFrame([{**rec, **settings}]).to_csv(partial, mode="a", header=not partial.exists(), index=False)
                if i % every == 0 or i == len(tasks):
                    print(f"  [{i}/{len(tasks)}] [{rec['width']}]x{rec['depth']} lr={rec['lr']:g} wd={rec['wd']:g} "
                          f"fold {rec['fold']}: NRMSE {rec['macro_nrmse']:.4f}, best epoch {rec['best_epoch']} "
                          f"({(time.time() - t0) / 60:.1f} min)", flush=True)
            table = self._table(records)
            best = table.iloc[0]
            moved = False
            for key, step in steps.items():
                values = sorted(self.grid[key])
                for edge, new in ((values[-1], values[-1] * step), (values[0], values[0] / step)):
                    away = table[~np.isclose(table[key], edge)]
                    if np.isclose(best[key], edge) and (
                            away.empty or away.macro_nrmse_mean.min() - best.macro_nrmse_mean > best.macro_nrmse_se):
                        self.grid[key] = sorted([*values, float(f"{new:.0e}")])
                        moved = True
                        break
            if not moved:
                break
        else:
            raise RuntimeError(f"{self.activation}: the best learning rate or weight decay is still on the grid edge "
                               f"after {max_extensions} extensions: {self.grid}")
        return self._summarise(records, out)

    def _splits(self, x_dev: np.ndarray, y_dev: np.ndarray) -> list[tuple[np.ndarray, ...]]:
        """Per fold: fitting rows, early-stopping rows (from the fold's training rows) and scoring rows."""
        splits = []
        for tr_idx, sc_idx in KFold(n_splits=self.n_splits, shuffle=True, random_state=self.seed).split(x_dev):
            x_fit, x_stop, y_fit, y_stop = train_test_split(
                x_dev[tr_idx], y_dev[tr_idx], test_size=self.budget.val_fraction, random_state=self.seed)
            splits.append((x_fit, y_fit, x_stop, y_stop, x_dev[sc_idx], y_dev[sc_idx]))
        return splits

    def search_epoch_budget(self, x_dev: np.ndarray, y_dev: np.ndarray, chosen: dict[str, Any], reports_dir: str,
                            step: int = 1000, max_doublings: int = 4) -> dict[str, Any]:
        """The epoch budget of the selected configuration as a hyperparameter scored by the same folds, as Ovalle et al.
        (2025, appendix D.1) chose the epochs of their networks: budgets in steps of 1,000 epochs, the fewest epochs
        within one SE of the lowest error (one-standard-error rule). A choice on the upper edge doubles the largest
        budget, the grid extension used for the learning rate and weight decay.
        """
        from joblib import Parallel, delayed

        splits, top = self._splits(x_dev, y_dev), self.budget.max_epochs
        for _ in range(max_doublings + 1):
            epochs = tuple(range(step, top + 1, step))
            jobs = (delayed(_score_budgets)(*splits[f], chosen["arch"], chosen["lr"], chosen["wd"], f, self.activation,
                                            self.seed, self.budget, epochs) for f in range(self.n_splits))
            rows = [r for fold in Parallel(n_jobs=min(self.n_jobs, self.n_splits))(jobs) for r in fold]
            table = pd.DataFrame(rows).groupby("max_epochs").agg(
                macro_nrmse_mean=("macro_nrmse", "mean"), macro_nrmse_sd=("macro_nrmse", "std"),
                best_epoch_max=("best_epoch", "max")).reset_index()
            table["macro_nrmse_se"] = table.macro_nrmse_sd / np.sqrt(self.n_splits)
            best = table.loc[table.macro_nrmse_mean.idxmin()]
            pick = int(table[table.macro_nrmse_mean <= best.macro_nrmse_mean + best.macro_nrmse_se].max_epochs.min())
            print(f"epoch budgets up to {top}: one-SE choice {pick}", flush=True)
            if pick < top:
                break
            top *= 2
        else:
            raise RuntimeError(f"{self.activation}: the epoch budget is still on the grid edge at {top // 2} epochs.")
        table["selected"] = table.max_epochs == pick
        table.to_csv(Path(reports_dir) / f"hpo_{self.activation.lower()}_epochs.csv", index=False)
        return {"max_epochs": pick, "epoch_grid": list(epochs)}

    def _table(self, records: list[dict[str, Any]]) -> pd.DataFrame:
        """Mean, SD and SE over folds of every fully scored configuration."""
        df = pd.DataFrame(records)
        nrmse_cols = [f"nrmse_{k}" for k in range(self.output_dim)]
        g = df.groupby(list(HPO_KEYS))
        table = g.agg(n_folds=("fold", "nunique"), macro_nrmse_mean=("macro_nrmse", "mean"),
                      macro_nrmse_sd=("macro_nrmse", "std"), macro_r2_mean=("macro_r2", "mean"),
                      best_epoch_max=("best_epoch", "max"), **{c: (c, "mean") for c in nrmse_cols}).reset_index()
        table = table[table.n_folds == self.n_splits].copy()
        table["macro_nrmse_se"] = table.macro_nrmse_sd / np.sqrt(self.n_splits)
        table["relu_units"] = table.width * table.depth
        table = table.rename(columns={c: f"nrmse_{n}" for c, n in zip(nrmse_cols, self.output_names)})
        return table.sort_values("macro_nrmse_mean").reset_index(drop=True)

    def _summarise(self, records: list[dict[str, Any]], out: Path) -> dict[str, Any]:
        table = self._table(records)
        best = table.iloc[0]
        threshold = best.macro_nrmse_mean + best.macro_nrmse_se
        chosen = table[table.macro_nrmse_mean <= threshold].sort_values(["relu_units", "macro_nrmse_mean"]).iloc[0]
        table["selected"] = (table[list(HPO_KEYS)] == chosen[list(HPO_KEYS)]).all(axis=1)
        pd.DataFrame(records).sort_values(["width", "depth", "lr", "wd", "fold"]).to_csv(
            out / f"hpo_{self.activation.lower()}_folds.csv", index=False)
        table.to_csv(out / f"hpo_{self.activation.lower()}.csv", index=False)
        return {
            "arch": [int(chosen.width)] * int(chosen.depth), "lr": float(chosen.lr), "wd": float(chosen.wd),
            "cv_macro_nrmse_mean": float(chosen.macro_nrmse_mean), "cv_macro_nrmse_sd": float(chosen.macro_nrmse_sd),
            "cv_macro_r2_mean": float(chosen.macro_r2_mean), "cv_best_epoch_max": int(chosen.best_epoch_max),
            "selection": "one-standard-error rule (Hastie et al., 2009, section 7.10)",
            "lowest_error": {"arch": [int(best.width)] * int(best.depth), "lr": float(best.lr), "wd": float(best.wd),
                             "cv_macro_nrmse_mean": float(best.macro_nrmse_mean),
                             "cv_macro_nrmse_se": float(best.macro_nrmse_se)},
            "one_se_threshold": float(threshold),
            "grid_searched": {k: [str(v) for v in vals] for k, vals in self.grid.items()},
        }


def development_split(n_dev: int, val_fraction: float = 0.20, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Internal train / early-stopping split shared by all final models."""
    return train_test_split(np.arange(n_dev), test_size=val_fraction, random_state=seed, shuffle=True)


@dataclass
class TrainingRun:
    """Seeds of one configuration with their histories, shared scalers and internal train/early-stopping split."""

    activation: str
    config: dict[str, Any]
    seeds: list[int]
    models: list[nn.Module]
    histories: list[dict[str, Any]]
    scaler_x: StandardScaler
    scaler_y: StandardScaler
    train_idx: np.ndarray
    val_idx: np.ndarray
    selected: int = field(init=False)

    def __post_init__(self) -> None:
        self.selected = int(np.argmin([h["best_val_loss"] for h in self.histories]))

    @property
    def model(self) -> nn.Module:
        """The seed with the lowest early-stopping loss; its history is the learning curve shown."""
        return self.models[self.selected]

    @property
    def ensemble(self) -> SurrogateFNN:
        """The deployed surrogate: the mean of all seeds, as one network."""
        return combine_networks(self.models)

    @property
    def history(self) -> dict[str, Any]:
        """Learning curve of the selected seed."""
        return self.histories[self.selected]

    @property
    def selected_seed(self) -> int:
        """Seed with the lowest early-stopping loss."""
        return self.seeds[self.selected]


class MultiSeedTrainer:
    """One configuration from several seeds on a common split and scalers; only initial weights and batch order differ,
    so losses are comparable. The members form the ensemble.
    """
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        config: dict[str, Any],
        activation: str,
        seeds: list[int] | None = None,
        budget: TrainingBudget | None = None,
        split_seed: int = 42,
    ):
        self.input_dim, self.output_dim = input_dim, output_dim
        self.config, self.activation = config, activation
        self.seeds = seeds or [42, 101, 202, 303, 404]
        self.budget = budget or TrainingBudget()
        self.split_seed = split_seed

    def train_multi_seed(self, x_dev: np.ndarray, y_dev: np.ndarray) -> TrainingRun:
        """Train every seed on the same split and scalers."""
        train_idx, val_idx = development_split(len(x_dev), self.budget.val_fraction, self.split_seed)
        models, histories, scalers = [], [], None
        for seed in self.seeds:
            model, sx, sy, hist = _fit_one(
                x_dev[train_idx], y_dev[train_idx], x_dev[val_idx], y_dev[val_idx],
                self.config["arch"], self.activation, self.config["lr"], self.config["wd"], seed, self.budget,
            )
            models.append(model)
            histories.append(hist)
            scalers = scalers or (sx, sy)
        return TrainingRun(
            self.activation, dict(self.config), list(self.seeds), models, histories, scalers[0], scalers[1],
            np.asarray(train_idx), np.asarray(val_idx),
        )


def holdout_report(run: TrainingRun, x_test: np.ndarray, y_test: np.ndarray, names: list[str],
                   lower: np.ndarray, upper: np.ndarray) -> dict[str, Any]:
    """Metrics of the deployed surrogate (the mean of the seeds) and of each seed.

    lower and upper are the range of the development outputs; predictions outside it are counted per output.
    """
    per_seed = []
    for seed, model in zip(run.seeds, run.models):
        pred = predict(model, x_test, run.scaler_x, run.scaler_y)
        m = per_target_metrics(y_test, pred, names).assign(seed=seed)
        per_seed.append(m)
    seeds_df = pd.concat(per_seed, ignore_index=True)
    pred_dep = predict(run.ensemble, x_test, run.scaler_x, run.scaler_y)
    deployed = per_target_metrics(y_test, pred_dep, names)
    outside = (pred_dep < lower) | (pred_dep > upper)
    spread = seeds_df.groupby("target", sort=False)[["r2", "mae", "rmse", "nrmse"]].agg(["mean", "std"])
    return {
        "selected_seed": run.selected_seed,
        "deployed": deployed,
        "seed_spread": spread,
        "macro_r2_deployed": float(deployed["r2"].mean()),
        "macro_nrmse_deployed": float(deployed["nrmse"].mean()),
        "macro_r2_seed_mean": float(seeds_df.groupby("seed")["r2"].mean().mean()),
        "macro_r2_seed_sd": float(seeds_df.groupby("seed")["r2"].mean().std()),
        "predictions_outside_physical_bounds": {n: int(outside[:, k].sum()) for k, n in enumerate(names)},
        "per_seed": seeds_df,
    }


# C-MICL uncertainty model and conformal calibration. Score |h(x) - y| / (u(x) + gamma m), gamma = 0.5, m the median
# absolute training residual. m comes from the residuals, not from u, because a ReLU u can be exactly zero. gamma and
# m change the margin width, not its coverage.
NORMALIZATION_GAMMA = 0.5
# Stored in every u file; a file made under another rule is refitted.
FLOOR_RULE = "0.5 x median absolute training residual"


@dataclass
class UncertaintyModel:
    """u(x) >= 0, the predicted absolute error in scaled output units, a ReLU network so that it enters the MILP. norm
    rescales the targets to order one; the C-MICL margin is q (u(x) + floor), floor = gamma x median absolute
    training residual.
    """
    net: nn.Module
    norm: np.ndarray
    target_idx: list[int]
    activation: str
    history: dict[str, Any]
    floor: np.ndarray

    def scaled(self, x: np.ndarray, scaler_x: StandardScaler) -> np.ndarray:
        """u(x) in scaled output units."""
        self.net.eval()
        with torch.inference_mode():
            out = self.net(torch.tensor(scaler_x.transform(x), dtype=torch.float64)).numpy()
        return out * self.norm[None, :]

    def denominator(self, x: np.ndarray, scaler_x: StandardScaler) -> np.ndarray:
        """u(x) + floor."""
        return self.scaled(x, scaler_x) + self.floor[None, :]


def uncertainty_value_and_gradient(unc: UncertaintyModel, scaler_x: StandardScaler, x: np.ndarray,
                                   out_pos: int) -> tuple[float, np.ndarray]:
    """u(x) of one constrained output at one point and its gradient in physical input units."""
    unc.net.eval()
    xs = torch.tensor(np.asarray(x, dtype=float).reshape(1, -1), dtype=torch.float64, requires_grad=True)
    mean_x = torch.tensor(scaler_x.mean_, dtype=torch.float64)
    scale_x = torch.tensor(scaler_x.scale_, dtype=torch.float64)
    u = unc.net((xs - mean_x) / scale_x)[0, out_pos] * float(unc.norm[out_pos])
    (grad,) = torch.autograd.grad(u, xs)
    return float(u.detach()), grad.numpy().ravel()


def fit_uncertainty_model(
    surrogate: nn.Module, scaler_x: StandardScaler, scaler_y: StandardScaler,
    x_dev: np.ndarray, y_dev: np.ndarray, train_idx: np.ndarray, val_idx: np.ndarray, target_idx: list[int],
    activation: str, arch: tuple[int, ...] = (32, 32), lr: float = 1e-3, weight_decay: float = 1e-3, seed: int = 42,
    budget: TrainingBudget | None = None,
) -> UncertaintyModel:
    """Two-step C-MICL: u is regressed on |h(x) - y| / scale_y of the training rows, 2 x 32, weight decay 1e-3."""
    resid = np.abs(predict(surrogate, x_dev, scaler_x, scaler_y) - y_dev)[:, target_idx] / scaler_y.scale_[target_idx]
    return fit_uncertainty_net(resid, x_dev, scaler_x, train_idx, val_idx, target_idx, activation, arch, lr,
                               weight_decay, seed, budget)


def build_uncertainty_net(n_in: int, n_out: int, arch: list[int], activation: str = "ReLU") -> nn.Module:
    """The surrogate's architecture with a ReLU after the output, so u >= 0 and it stays in the MILP."""
    if activation != "ReLU":
        raise ValueError(f"Unsupported uncertainty activation '{activation}'; the MILP needs ReLU.")
    net = SurrogateFNN(n_in, n_out, list(arch), "ReLU")
    net.network.append(nn.ReLU())
    return net


def fit_uncertainty_net(
    abs_resid: np.ndarray, x_dev: np.ndarray, scaler_x: StandardScaler, train_idx: np.ndarray, val_idx: np.ndarray,
    target_idx: list[int], activation: str = "ReLU", arch: tuple[int, ...] = (32, 32), lr: float = 1e-3,
    weight_decay: float = 1e-3, seed: int = 42, budget: TrainingBudget | None = None,
) -> UncertaintyModel:
    """Fits u to abs_resid (development rows x constrained outputs, scaled units), divided by the training mean per
    output.
    """
    abs_resid = np.abs(np.asarray(abs_resid, dtype=float))
    norm = abs_resid[train_idx].mean(axis=0)
    set_seed(seed)
    net = build_uncertainty_net(x_dev.shape[1], len(target_idx), list(arch), activation)
    net, history = EarlyStoppingTrainer(net, lr=lr, weight_decay=weight_decay, budget=budget).fit(
        scaler_x.transform(x_dev[train_idx]), abs_resid[train_idx] / norm,
        scaler_x.transform(x_dev[val_idx]), abs_resid[val_idx] / norm,
    )
    floor = NORMALIZATION_GAMMA * np.median(abs_resid[train_idx], axis=0)
    if not np.all(floor > 0.0):
        raise ValueError(f"The median training residual is zero for outputs {target_idx}; it cannot set the floor of "
                         "the normalised score.")
    return UncertaintyModel(net, norm, list(target_idx), activation, history, floor)


def relu_kink_gradients(net: nn.Module, x_mean: np.ndarray, x_scale: np.ndarray, x: np.ndarray,
                        tol: float) -> list[tuple[str, np.ndarray]]:
    """Gradients of every ReLU pre-activation with |z| <= tol at x. A MILP optimum often lies on such a kink, where the
    network gradient jumps by a multiple of grad z_j; kkt_multipliers gives these neurons free-sign multipliers.
    """
    net.eval()
    xs = torch.tensor(np.asarray(x, dtype=float).reshape(1, -1), dtype=torch.float64, requires_grad=True)
    h = (xs - torch.tensor(x_mean, dtype=torch.float64)) / torch.tensor(x_scale, dtype=torch.float64)
    layers = list(net.network) if hasattr(net, "network") else list(net)
    found = []
    for i, layer in enumerate(layers):
        h = layer(h)
        if isinstance(layer, nn.Linear) and i + 1 < len(layers) and isinstance(layers[i + 1], nn.ReLU):
            for j in np.flatnonzero(np.abs(h.detach().numpy()[0]) <= tol):
                (g,) = torch.autograd.grad(h[0, int(j)], xs, retain_graph=True)
                found.append((f"kink_layer{i}_neuron{int(j)}", g.numpy().ravel()))
    return found


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """The ceil((N + 1)(1 - alpha))-th smallest score; inf when N is too small, so the constraint cannot be met."""
    s = np.sort(np.asarray(scores, dtype=float))
    k = int(np.ceil((len(s) + 1) * (1.0 - alpha)))
    return float(s[k - 1]) if k <= len(s) else float("inf")


def conformal_scores(
    surrogate: nn.Module, unc: UncertaintyModel, scaler_x: StandardScaler, scaler_y: StandardScaler,
    x: np.ndarray, y: np.ndarray,
) -> np.ndarray:
    """Normalised conformity scores |h(x) - y| / scale_y / (u(x) + floor) of the constrained outputs."""
    k = unc.target_idx
    err = np.abs(predict(surrogate, x, scaler_x, scaler_y) - y)[:, k] / scaler_y.scale_[k]
    return err / unc.denominator(x, scaler_x)


def operating_features(x: np.ndarray, center: np.ndarray | None = None) -> np.ndarray:
    """Features [1, w, w^2, d, w d] of the linear process responses.

    The responses outside the network (outlet temperature, inlet H2 partial pressure) are least squares on the same
    HYSYS rows. Features [1, w, w^2, d, w d] with d the other inputs (T, P, F, purity), about center: linear in d at
    fixed w, so the response enters the MILP exactly. Centring lowers the condition number without changing the fit.
    """
    z = np.asarray(x, dtype=float) - (0.0 if center is None else np.asarray(center, dtype=float))
    w, d = z[:, :1], z[:, 1:]
    return np.hstack([np.ones_like(w), w, w**2, d, w * d])


@dataclass
class LinearResponse:
    """y = operating_features(x, center) @ coef, with the leverage, studentized residuals and parameter correlations of
    the development rows.
    """
    name: str
    coef: np.ndarray
    holdout_r2: float
    holdout_max_abs_error: float
    center: np.ndarray | None = None
    hat_diag: np.ndarray = field(default_factory=lambda: np.zeros(0))
    studentized: np.ndarray = field(default_factory=lambda: np.zeros(0))
    param_corr: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    condition_number: float = float("nan")

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Response at each input row."""
        return _dot(operating_features(x, self.center), self.coef)


def _dot(features: np.ndarray, coef: np.ndarray) -> np.ndarray:
    # einsum, not matmul: numpy with Apple Accelerate raises false warnings from matmul.
    return np.einsum("ij,j->i", features, coef)


def fit_linear_response(name: str, x_dev: np.ndarray, y_dev: np.ndarray, x_test: np.ndarray,
                        y_test: np.ndarray) -> LinearResponse:
    """Least-squares fit of one response on the development rows, scored on the holdout.

    Holdout R^2 is 1 - SS_res / SS_tot, which counts a bias of the fit on new rows; 1 - var(resid) / var(y) would
    not.
    """
    center = np.asarray(x_dev, dtype=float).mean(axis=0)
    x_mat = operating_features(x_dev, center)
    coef = np.linalg.lstsq(x_mat, y_dev, rcond=None)[0]
    resid = y_test - _dot(operating_features(x_test, center), coef)
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y_test - y_test.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else float("nan")

    # Degrees of freedom n - p, p the number of features.
    xtx_inv = np.linalg.inv(np.einsum("ij,ik->jk", x_mat, x_mat))
    hat = np.einsum("ij,jk,ik->i", x_mat, xtx_inv, x_mat)
    e_dev = y_dev - _dot(x_mat, coef)
    s = float(np.sqrt(np.sum(e_dev ** 2) / (len(y_dev) - x_mat.shape[1])))
    studentized = e_dev / (s * np.sqrt(np.clip(1.0 - hat, 1e-12, None)))
    d = np.sqrt(np.diag(xtx_inv))
    return LinearResponse(name, coef, r2, float(np.abs(resid).max()), center=center, hat_diag=hat,
                          studentized=studentized, param_corr=xtx_inv / np.outer(d, d),
                          condition_number=float(np.linalg.cond(np.einsum("ij,ik->jk", x_mat, x_mat))))
