# Notebooks: evidence you can rerun

Four self-contained notebooks. Each carries its own copy of the code (gzip + base64, checked by sha256),
so a notebook runs on its own: no clone, no data download, nothing but `torch`, `numpy` and `matplotlib`.
CUDA is used when present; otherwise everything runs on CPU.

| Notebook | What it proves | smoke (CPU, 4 cores) |
|---|---|---|
| `01_crossing_jepa.ipynb` | An X3D scene trains and grades a JEPA: label efficiency against direct supervision, violation-of-expectation tests tied to a Lean theorem, the X3D mutation test, and the SIGReg and inverse-dynamics ablations. | about 5 min |
| `02_exact_vs_estimated_identity.ipynb` | What exact scene-graph identity is worth against a SAM-style tracker with perfect or realistic masks, in a crowd of look-alikes. | about 1 min |
| `03_closed_loop_planning.ipynb` | The JEPA drives the agent by model-predictive control, against always-continue, a reactive rule, direct supervision and the exact-branch oracle. | about 1 min |
| `04_model_families.ipynb` | JEPA against a generative (pixel-reconstruction) world model, a contrastive one and direct supervision, on the same X3D bench. | about 1 min |

## Run

**Colab.** File → Upload notebook (or, once this is on `main` and the repository is public,
`https://colab.research.google.com/github/hagopjay/x3d.jepa/blob/main/notebooks/<name>.ipynb`).
Runtime → Change runtime type → GPU. Pick a profile in the form, then Runtime → Run all. Results, plots and a
`meta.json` (GPU, torch version, time) are saved to `MyDrive/x3d.io/x3d-jepa-runs/` when `SAVE_TO_DRIVE` is on.

**An RTX 6000 server.** `pip install torch numpy matplotlib jupyter`, then
`jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 01_crossing_jepa.ipynb`
(edit the `PROFILE` line first for core or full). Results go to `./x3d_jepa_run/runs/`.

## Profiles

- `smoke`: proves the pipeline end to end. The numbers are too small to mean anything.
- `core`: the report's setting (3 seeds, 2,000 decision groups, 16 epochs).
- `full`: 5 seeds and 4× the data, for a large GPU. This is the run that settles whether the differences
  separate beyond seed noise.

Every notebook was executed end to end on the smoke profile before it was committed. To regenerate them after
changing the code: `python3 -I notebooks/build_notebooks.py` from the repository root.
