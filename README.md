# Least-energy operation of a coker-blended naphtha hydrotreater

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24748338.svg)](https://doi.org/10.5281/zenodo.24748338)

Data and code for a study of an existing naphtha hydrotreater that takes coker naphtha into its feed. For each coker
share, a neural-network surrogate of an Aspen HYSYS flowsheet finds the inlet temperature, pressure, hydrogen flow and
recycle purity that use the least energy while the reformer feed stays within its sulfur, nitrogen and olefin limits and
the catalyst lasts at least three years.

![Workflow of the study](docs/workflow.png)

## Contents

| Path | Content |
|---|---|
| `data/` | 3,991 converged HYSYS steady states (`hysys_dataset.csv`), the same runs after cleaning (`hysys_cleaned_dataset.csv`), the 8 runs that did not converge, the HYSYS re-simulation of the optima, and the provenance files |
| `hysys_case/` | the Aspen HYSYS 12.1 case of the unit |
| `exported_models/` | the five trained networks, their mean as one network (PyTorch and ONNX), the error network, the scaling and the data split |
| `reports_methodology/` | the result tables: accuracy, coverage, sensitivity, optima, fronts, re-simulation |
| `ML.ipynb` | the pipeline: Cells 1 to 6 compute, Cell 7 draws the figures |
| `src/`, `analysis/`, `tests/` | the code the notebook calls, the checks run after it, and the tests |
| `WINCOM.py`, `HYSYS_RESIM.py` | the scripts that drove HYSYS to make the dataset and to re-simulate the optima |
| `main.py`, `make_figures.py` | the task menu and the figure script (see Running) |

## Running

Python 3.9 with [uv](https://docs.astral.sh/uv/), which also downloads Python 3.9 when the machine has another
version. Install uv once with the official installer below. With `python3 -m pip install --user uv` instead, uv may
land outside PATH; then write `python3 -m uv` in place of `uv`.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh                        # macOS, Linux
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"   # Windows
```

Then, in the repository folder:

```bash
uv venv --python 3.9
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1   cmd: .venv\Scripts\activate.bat
uv pip install -r requirements.txt
```

`python main.py` shows a menu. `python main.py <number>` runs one task without the menu:

| Task | What it does | Needs |
|---|---|---|
| 1 | Run the tests | |
| 2 | Draw the article figures (PDF) into `manuscript/figures/`; rewrites `reports_methodology/figure_provenance.json` | saved results |
| 3 | Task 2, plus PNG copies and `report/REPORT.md` with an explanation of each figure | saved results |
| 4 | Turn `data/hysys_validation_raw.csv` into `reports_methodology/hysys_validation_results.csv` | |
| 5 | Generate the HYSYS dataset (`WINCOM.py`); overwrites `data/hysys_dataset.csv` | Windows, Aspen HYSYS, pywin32 |
| 6 | Re-simulate the optima in HYSYS (`HYSYS_RESIM.py`); overwrites `data/hysys_validation_raw.csv` | Windows, Aspen HYSYS, pywin32 |

Tasks 5 and 6 drive HYSYS through pywin32, which exists only on Windows. The menu starts them in a separate process
and refuses them on macOS and Linux, so the other tasks never load pywin32. Their output is already in `data/` and
`reports_methodology/`, and the results can be checked without them.

The full pipeline is `ML.ipynb`, Cells 1 to 7. Install Jupyter with `uv pip install jupyterlab` and open the notebook
with `jupyter lab ML.ipynb`. Saved networks and results are reused while the data and code are unchanged. Cell 6 sends
the optimisation problems to CPLEX on the NEOS server, which needs a contact e-mail set before Jupyter starts:
`export NEOS_EMAIL=you@example.org` (macOS, Linux), `$env:NEOS_EMAIL="you@example.org"` (PowerShell) or
`set NEOS_EMAIL=you@example.org` (cmd). The NEOS time-out in Cell 6 uses a Unix signal, so Cell 6 runs on macOS and
Linux.

## Licence

Code (`*.py`, `ML.ipynb`, `src/`, `analysis/`, `tests/`): MIT, see `LICENSE`. Data, HYSYS case, networks and
result tables (`data/`, `hysys_case/`, `exported_models/`, `reports_methodology/`): CC BY 4.0, see `LICENSE-DATA`.
Use of the data requires citation of this repository.
