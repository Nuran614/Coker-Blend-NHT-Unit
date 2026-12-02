# Data and code: least-energy operation of a coker-blended naphtha hydrotreater

This repository holds the data, trained networks, code and results of the article "Optimisation of Straight-Run and
Coker-Blended Naphtha Hydrotreating with Machine-Learning Surrogates: Mixed-Integer and Conformal Constraint Learning"
(N. Huseynov and N. Salmanova, Data-Centric Engineering). Releases are archived on Zenodo, which gives each release a DOI. The
folder has the layout the code expects, so the notebook runs from here without changes.

## Contents

| Path | Content |
|---|---|
| `hysys_dataset.csv` | 3,991 converged Aspen HYSYS 12.1 steady states (sliced Latin hypercube, 31 blends of 5–35 vol% coker) |
| `hysys_cleaned_dataset.csv` | the same runs after the deterministic checks, with the corrected make-up hydrogen |
| `hysys_dataset_rejects.csv` | the 8 design points that did not converge |
| `hysys_dataset_provenance.json` | design settings, HYSYS version and file hashes |
| `hysys_validation_raw.csv`, `hysys_validation_raw_provenance.json` | HYSYS re-simulation of the optima |
| `hysys_case/` | the Aspen HYSYS case of the unit |
| `exported_models/` | the five trained networks, their mean as one network (PyTorch and ONNX), the error network, scaling and data split |
| `reports_methodology/` | every result table the article quotes |
| `ML.ipynb` | the pipeline: Cells 1–6 compute, Cell 7 draws the figures |
| `src/`, `analysis/`, `tests/` | the code the notebook calls, the checks run after it, and the tests |
| `WINCOM.py`, `HYSYS_RESIM.py` | scripts that ran HYSYS through COM to make the dataset and to re-simulate the optima (Windows, HYSYS licence) |

## Running

Python 3.9:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests/ -q
```

Open `ML.ipynb` and run Cells 1–7. Saved networks and results are reused while data and code are unchanged. Cell 6
sends the optimisation problems to CPLEX on the NEOS server and needs a contact e-mail:
`export NEOS_EMAIL=you@example.org` before starting Jupyter. Reproducing the analysis needs no HYSYS licence; only
`WINCOM.py` and `HYSYS_RESIM.py` do.

## Licence

To be chosen by the authors before upload.
