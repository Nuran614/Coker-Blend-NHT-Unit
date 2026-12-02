# Recomputes the statistics of the 200 candidate designs WINCOM.py drew for the fourth campaign (maximin distance of the
# three continuous axes and the worst within-slice column correlation) with WINCOM's own construction and seeds, and
# writes them to reports_methodology/design_candidates.csv (METHODOLOGY.md section 2.2). Needs no HYSYS.
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from WINCOM import DatasetGenerator, FlowsheetTags, ProcessConstants, SamplingConfig

config = SamplingConfig()
gen = DatasetGenerator(FlowsheetTags(), ProcessConstants(), config)
n_slices = config.coker_bounds[1] - config.coker_bounds[0] + 1
per_slice = 129
pair = np.triu_indices(3, 1)
rows = []
for trial in range(config.design_candidates):
    unit = gen._sliced_latin_hypercube(per_slice, np.random.default_rng(config.random_seed + trial))
    rows.append({"candidate": trial, "maximin": float(pdist(unit).min()),
                 "worst_within_slice_correlation": max(
                     float(np.abs(np.corrcoef(unit[i * per_slice:(i + 1) * per_slice].T)[pair]).max())
                     for i in range(n_slices))})
table = pd.DataFrame(rows)
table["meets_cap"] = table.worst_within_slice_correlation <= config.max_within_slice_correlation
table.to_csv(Path(__file__).resolve().parents[1] / "reports_methodology" / "design_candidates.csv", index=False)
chosen = table[table.meets_cap].sort_values("maximin").iloc[-1]
print(table.describe().round(5).to_string())
print("r(maximin, correlation) =", round(float(table.maximin.corr(table.worst_within_slice_correlation)), 3))
print("chosen:", chosen.to_dict())
