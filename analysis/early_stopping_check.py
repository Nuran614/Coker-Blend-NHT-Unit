# The stopping criteria of Prechelt (1998, section 2.1) applied to the recorded learning curve of the deployed seed's
# history (training_history.json): strips of k = 5 epochs, generalization loss GL, progress P_k, the quotient PQ and
# the UP_s rule, and his termination rule (progress below 0.1 or at most 3,000 epochs). Writes
# reports_methodology/early_stopping_criteria.csv with the epoch each criterion would stop at and the validation loss of
# the best checkpoint up to that epoch against the best of the full budget (METHODOLOGY.md section 4.1).
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
hist = json.loads((root / "exported_models" / "training_history.json").read_text())["relu"]
train, val = np.asarray(hist["train"]), np.asarray(hist["val"])
k = 5
ends = np.arange(k, len(train) + 1, k)
e_va = val[ends - 1]
gl = 100.0 * (e_va / np.minimum.accumulate(e_va) - 1.0)
progress = np.array([1000.0 * (train[t - k:t].mean() / train[t - k:t].min() - 1.0) for t in ends])
rises = np.concatenate([[False], e_va[1:] > e_va[:-1]])


def first(mask: np.ndarray) -> int | None:
    hit = np.flatnonzero(mask)
    return int(ends[hit[0]]) if len(hit) else None


def up(s: int) -> int | None:
    run = 0
    for i, r in enumerate(rises):
        run = run + 1 if r else 0
        if run >= s:
            return int(ends[i])
    return None


criteria = {**{f"GL{a}": first(gl > a) for a in (1, 2, 3, 5)},
            **{f"PQ{a}": first(gl / np.maximum(progress, 1e-12) > a) for a in (0.5, 0.75, 1, 2, 3)},
            **{f"UP{s}": up(s) for s in (2, 3, 4, 6, 8)},
            "progress < 0.1": first(progress < 0.1)}
best_full = float(val.min())
rows = []
for name, stop in criteria.items():
    epoch = stop if stop is not None else len(val)
    rows.append({"criterion": name, "stops_at_epoch": stop, "best_val_loss_until_stop": float(val[:epoch].min()),
                 "relative_to_full_budget": float(val[:epoch].min() / best_full)})
table = pd.DataFrame(rows)
table.to_csv(root / "reports_methodology" / "early_stopping_criteria.csv", index=False)
print(table.round(4).to_string(index=False))
print(f"progress P_5 over the last 100 epochs: median {np.median(progress[-20:]):.1f}, minimum {progress[-20:].min():.1f}")
