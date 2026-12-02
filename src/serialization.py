"""Saving and loading of weights, scalers, histories, the manifest, u(x) and the result cache; float64 ONNX export."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn


def write_json(data: Any, filepath: str | Path, indent: int = 2) -> None:
    """Write data as JSON, numpy scalars and arrays included (both have tolist())."""
    target = Path(filepath)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, indent=indent, default=lambda v: v.tolist()), encoding="utf-8")


def _read_json(filepath: str | Path) -> Any:
    return json.loads(Path(filepath).read_text(encoding="utf-8"))


class ResultCache:
    """Record of the inputs each saved result was computed from. The key is the SHA-256 of the files the result depends
    on and of its settings; a result is reused only when its file exists and was recorded under the same key.
    enabled=False recomputes everything.
    """
    def __init__(self, index_file: str | Path, enabled: bool = True) -> None:
        self.index_file = Path(index_file)
        self.enabled = enabled
        self.index = json.loads(self.index_file.read_text(encoding="utf-8")) if self.index_file.exists() else {}

    @staticmethod
    def key(*files: str | Path, **settings: Any) -> str:
        """SHA-256 over the contents of files and the JSON of settings."""
        from src.data import file_sha256

        digest = hashlib.sha256()
        for f in files:
            digest.update(file_sha256(f).encode())
        digest.update(json.dumps(settings, sort_keys=True, default=lambda v: v.tolist()).encode())
        return digest.hexdigest()

    def valid(self, result: str | Path, key: str) -> bool:
        """True when result exists and was recorded under key."""
        result = Path(result)
        reuse = self.enabled and result.exists() and self.index.get(result.name) == key
        print(f"{result.name}: {'reused (inputs unchanged)' if reuse else 'computed'}")
        return reuse

    def record(self, result: str | Path, key: str) -> None:
        """Record result under key in the index file."""
        self.index[Path(result).name] = key
        write_json(self.index, self.index_file)


def save_scaling_params(
    scaler_x: StandardScaler, scaler_y: StandardScaler, input_cols: list[str], output_cols: list[str], filepath: str
) -> None:
    """Means and scales of the input and output scalers, with the column names, as JSON."""
    write_json({
        "x_mean": scaler_x.mean_.tolist(), "x_scale": scaler_x.scale_.tolist(),
        "y_mean": scaler_y.mean_.tolist(), "y_scale": scaler_y.scale_.tolist(),
        "input_cols": list(input_cols), "output_cols": list(output_cols),
    }, filepath, indent=4)


def load_scaling_params(filepath: str) -> tuple[StandardScaler, StandardScaler, dict[str, Any]]:
    """The scalers written by save_scaling_params and the raw file contents."""
    params = _read_json(filepath)
    scaler_x, scaler_y = StandardScaler(), StandardScaler()
    scaler_x.mean_, scaler_x.scale_ = np.array(params["x_mean"]), np.array(params["x_scale"])
    scaler_y.mean_, scaler_y.scale_ = np.array(params["y_mean"]), np.array(params["y_scale"])
    return scaler_x, scaler_y, params


def save_training_history(hist_relu: dict[str, Any], filepath: str) -> None:
    """Write the per-epoch training and validation losses of the selected network."""
    write_json({"relu": hist_relu}, filepath, indent=4)


def load_training_history(filepath: str) -> dict[str, Any]:
    """Read the losses written by save_training_history."""
    return _read_json(filepath)["relu"]


def save_torch_weights(model: nn.Module, filepath: str) -> None:
    """Write the state dict of model."""
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), filepath)


def load_torch_weights(model: nn.Module, filepath: str) -> nn.Module:
    """Load a state dict into model and set it to evaluation mode; weights_only=True never unpickles code."""
    model.load_state_dict(torch.load(filepath, map_location="cpu", weights_only=True))
    model.eval()
    return model


def load_training_run(models_dir: str | Path, activation: str = "ReLU") -> Any:
    """Rebuild the TrainingRun of Cell 4 from its files, so later cells do not depend on the Cell 4 session."""
    from src.models import SurrogateFNN, TrainingRun

    d = Path(models_dir)
    manifest = _read_json(d / "training_manifest.json")
    arch = manifest["architectures"][activation]
    scaler_x, scaler_y, params = load_scaling_params(str(d / "scaling_params.json"))
    splits = np.load(d / "splits.npz")
    models = [load_torch_weights(
        SurrogateFNN(len(params["input_cols"]), len(params["output_cols"]), list(arch["config"]["arch"]), activation),
        str(d / f"surrogate_{activation.lower()}_seed_{s}.pt")) for s in arch["seeds"]]
    histories = [{"best_val_loss": v, "best_epoch": e}
                 for v, e in zip(arch["best_val_loss_per_seed"], arch["best_epoch_per_seed"])]
    run = TrainingRun(activation, dict(arch["config"]), list(arch["seeds"]), models, histories, scaler_x, scaler_y,
                      np.asarray(splits["train_idx"]), np.asarray(splits["val_idx"]))
    if run.selected_seed != arch["selected_seed"]:
        raise ValueError(f"{d}: the manifest selects seed {arch['selected_seed']}, the losses select "
                         f"{run.selected_seed}.")
    histories[run.selected] = load_training_history(str(d / "training_history.json"))
    return run


def save_uncertainty_model(unc: Any, filepath: str | Path, x_mean: np.ndarray, x_scale: np.ndarray,
                           y_scale: np.ndarray, names: list[str], source_sha256: str) -> None:
    """Write u(x) as plain arrays (layer weights, target normalisation, scalers), read by Cell 6. source_sha256 is the hash of
    the surrogate whose residuals u was fitted to; u is not reused once that file changes.
    """
    from src.models import FLOOR_RULE

    linear = [m for m in unc.net.network if isinstance(m, nn.Linear)]
    arrays = {f"W{i}": m.weight.detach().numpy() for i, m in enumerate(linear)}
    arrays.update({f"b{i}": m.bias.detach().numpy() for i, m in enumerate(linear)})
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    np.savez(filepath, **arrays, n_layers=len(linear), norm=unc.norm, target_idx=np.asarray(unc.target_idx),
             x_mean=x_mean, x_scale=x_scale, y_scale=np.asarray(y_scale)[unc.target_idx],
             output_names=np.array(names), best_epoch=int(unc.history["best_epoch"]),
             source_sha256=source_sha256, activation=unc.activation, floor=unc.floor, floor_rule=FLOOR_RULE)


def load_uncertainty_model(filepath: str | Path, source_sha256: str) -> Any | None:
    """Read u(x) written by save_uncertainty_model; None when the file is missing or its surrogate has changed."""
    from src.models import FLOOR_RULE, UncertaintyModel, build_uncertainty_net

    if not Path(filepath).exists():
        return None
    f = np.load(filepath)
    if (str(f["source_sha256"]) != source_sha256 or "floor_rule" not in f.files
            or str(f["floor_rule"]) != FLOOR_RULE):
        return None
    n = int(f["n_layers"])
    activation = str(f["activation"])
    hidden = [int(f[f"W{i}"].shape[0]) for i in range(n - 1)]
    net = build_uncertainty_net(f["W0"].shape[1], f[f"W{n - 1}"].shape[0], hidden, activation)
    linear = [m for m in net.network if isinstance(m, nn.Linear)]
    with torch.no_grad():
        for i, m in enumerate(linear):
            m.weight.copy_(torch.tensor(f[f"W{i}"]))
            m.bias.copy_(torch.tensor(f[f"b{i}"]))
    net.eval()
    return UncertaintyModel(net, np.asarray(f["norm"]), [int(i) for i in f["target_idx"]], activation,
                            {"best_epoch": int(f["best_epoch"])}, np.asarray(f["floor"]))


def export_onnx(model: nn.Module, output_path: str, x_check_scaled: np.ndarray, opset_version: int = 14,
                atol: float = 1e-10) -> dict[str, Any]:
    """Float64 ONNX export of a trained network. The graph may hold only operators OMLT reads (omlt.io.onnx_parser) and
    must agree with PyTorch on x_check_scaled (scaled holdout rows) within atol, run with the float64 ONNX reference
    evaluator.
    """
    from onnx.reference import ReferenceEvaluator

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    model = copy.deepcopy(model).double().eval()
    dummy = torch.zeros(1, x_check_scaled.shape[1], dtype=torch.float64)
    torch.onnx.export(
        model, dummy, output_path, input_names=["input"], output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}}, opset_version=opset_version,
    )
    graph = onnx.load(output_path)
    onnx.checker.check_model(graph)
    ops = sorted({node.op_type for node in graph.graph.node})
    if not set(ops) <= {"Gemm", "Relu"}:
        raise ValueError(f"{output_path}: operators {ops} are not all readable by OMLT.")
    onnx_out = ReferenceEvaluator(graph).run(None, {"input": x_check_scaled.astype(np.float64)})[0]
    with torch.inference_mode():
        torch_out = model(torch.tensor(x_check_scaled, dtype=torch.float64)).numpy()
    max_diff = float(np.max(np.abs(onnx_out - torch_out)))
    if onnx_out.dtype != np.float64 or max_diff > atol:
        raise ValueError(f"{output_path}: ONNX ({onnx_out.dtype}) and PyTorch differ by {max_diff:.3e} (> {atol:.0e}).")
    return {"path": output_path, "opset": opset_version, "operators": ops, "dtype": str(onnx_out.dtype),
            "n_checked": len(x_check_scaled), "max_abs_diff_scaled_units": max_diff}
