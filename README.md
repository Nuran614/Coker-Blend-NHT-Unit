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

## Running

Python 3.9:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests/ -q
```

Then open `ML.ipynb` and run Cells 1 to 7. Saved networks and results are reused while the data and code are unchanged.
Cell 6 sends the optimisation problems to CPLEX on the NEOS server, which needs a contact e-mail: run
`export NEOS_EMAIL=you@example.org` before starting Jupyter. The analysis needs no HYSYS licence. Only `WINCOM.py` and
`HYSYS_RESIM.py` do, and they run on Windows.

## Licence

Code (`*.py`, `ML.ipynb`, `src/`, `analysis/`, `tests/`): MIT, see `LICENSE`. Data, HYSYS case, networks and
result tables (`data/`, `hysys_case/`, `exported_models/`, `reports_methodology/`): CC BY 4.0, see `LICENSE-DATA`.
Use of the data requires citation of this repository.
