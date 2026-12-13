# x3d.jepa

**X3D scenes as the world that trains and grades JEPA world models.** A JEPA learns by predicting the
embedding of what comes next. It can't read rules, but it can learn from worlds and be tested by them. A
declarative X3D scene gives it three things video doesn't have: object identity (DEF names), one-field
counterfactuals with exact labels, and written runtime laws, some of them proved in Lean (the x3d-spec
package; see `lean/`).

The evaluation that motivates this repo is [`docs/index.html`](docs/index.html).

## What's here

| Path | What |
|---|---|
| `poc/crossing/crossing.x3d` | The scene, the source of truth: a corridor, an occluder, a pedestrian lane and a TimeSensor. |
| `poc/crossing/x3d_jepa_poc.py` | Strict X3D loader, 2D runtime, counterfactual branches, two scene directors, an action-conditioned JEPA with X3D-identity slots, a direct-supervision baseline, label-efficiency curves, violation-of-expectation (VoE) tests, and the X3D mutation test. One file, PyTorch, CPU. |
| `poc/crossing/results.json` | The run the report is built from. |
| `poc/crossing/estimated_slots.py` | Exact X3D identity vs identity estimated from pixels: a crowd of look-alikes, a SAM-style tracker with perfect or realistic masks, and a concept-mask-only arm. Results in `estimated_slots_results.json`. |
| `poc/crossing/closed_loop.py` | The JEPA drives: model-predictive control through the Crossing against always-continue, a reactive rule, a directly supervised model and the exact-branch oracle. Results in `closed_loop_results.json`. |
| `poc/crossing/model_families.py` | One X3D bench, four objectives: JEPA, generative (pixel reconstruction, the Dreamer / Cosmos objective at toy scale), contrastive (InfoNCE) and direct supervision. Results in `model_families_results.json`. |
| `notebooks/*.ipynb` | Self-contained Colab / RTX 6000 notebooks (code embedded, smoke / core / full profiles, results to Drive): 01 Crossing JEPA, 02 exact vs estimated identity, 03 closed-loop planning, 04 model families. Rebuild with `python3 -I notebooks/build_notebooks.py`. |
| `tests/test_world.py` | Fast checks with no training: loader subset, determinism, branches, TimeSensor laws, X3D mutation, VoE clips. |
| `lean/laws.json` | Each VoE family mapped to the law it breaks and the Lean theorem that states it, where one exists. |
| `tools/loom_jepa.py` | Writes loom nodes and edges: Scene → Experiment → VoE suite → Law → Theorem. |
| `tools/build_report.py` | Builds `docs/index.html` from `results.json`. |

## Run it

```bash
pip install torch numpy
# GPU: everything uses CUDA when present (X3DJ_DEVICE=cpu to force CPU; X3DJ_BATCH sets the batch size)
# anti-collapse variants from current JEPA code: X3DJ_REG=sigreg (LeJEPA / LeWM), IDM_W=1.0 (EB-JEPA inverse dynamics)
python3 -I tests/test_world.py                                   # about 20 s
python3 -I poc/crossing/x3d_jepa_poc.py --quick --seeds 1        # about 1 minute
# the full run, one process per cell (seed:director), then merge
for c in 0:directed 0:uniform 1:directed 1:uniform; do
  python3 -I poc/crossing/x3d_jepa_poc.py --only $c & done; wait
python3 -I poc/crossing/x3d_jepa_poc.py --merge poc/crossing/parts/*.json
python3 -I tools/build_report.py poc/crossing/results.json docs/style.css docs/index.html
python3 -I tools/loom_jepa.py poc/crossing/results.json lean/laws.json loom/jepa-graph.json
# exact vs estimated identity: 4 arms, then merge (the report picks it up)
for m in exact tracker tracker_real concept; do python3 -I poc/crossing/estimated_slots.py --mode $m --seed 0 & done; wait
python3 -I poc/crossing/estimated_slots.py --merge poc/crossing/parts_es/*.json
# closed-loop planning, and the four-objective bench (one process per seed)
python3 -I poc/crossing/closed_loop.py --episodes 200 --labels 300
for s in 0 1 2; do python3 -I poc/crossing/model_families.py --seed $s & done; wait
```

Or open a notebook in Colab (File → Upload notebook, or from GitHub), pick a GPU runtime and a profile, and run all.

## Findings (3 seeds × 2 directors, CPU)

- **Label efficiency.** A frozen JEPA plus a small probe reaches about the risk AUC with 90 labels that the
  same architecture trained directly reaches with about 900. The curves meet at 2,000 labels, as the JEPA
  hypothesis predicts.
- **Violation of expectation.** Teleporting, vanishing and time-reversed pedestrians are caught well above
  chance (mean AUC about 0.80; untrained network 0.50). The time-reversal family breaks
  `X3D.Time.elapsed_mono`, a theorem in the Lean x3d-spec package.
- **A correction.** The first JEPA ignored the pedestrian: it is about 1 of 64 latent cells, and the
  predictive loss is cheapest when the model tracks only the walls. This is the failure H-JEPA
  (arXiv 2610.06805) reports on real robot video. Per-identity X3D slots and VICReg-weight anti-collapse
  went in together. The ablation shows the anti-collapse weight did the work; a monolithic latent did as
  well in this toy.
- **X3D is load-bearing.** Deleting `Occluder_01` from the file takes hidden-pedestrian cases from 29% to 0%.
- **Exact vs estimated identity** (4 arms × 3 seeds, crowd of 0-4 look-alikes). Surprise AUC is 0.81 with exact X3D
  identity and 0.81 with a SAM-style tracker on perfect masks (identity kept 99% of the time). With realistic masks
  (touching people merge, 10% misses), identity falls to 70% (56% in crowds) and surprise to 0.52, near chance. A
  concept mask alone scores 0.44. Risk AUC is more forgiving: 0.98, 0.97, 0.95, 0.94. X3D's edge is exact identity
  where perception breaks, not identity in general.

- **Model families on one bench** (3 seeds). Surprise AUC in each model's own embedding: JEPA 0.84, generative
  0.60 (its pixel error does better, 0.77) and contrastive 0.60. Risk AUC at 90 labels: JEPA 0.96, generative 0.95,
  contrastive 0.68, direct 0.86. All converge by 2,000 labels. The generative model trained about 7× slower.
- **Closed loop** (200 episodes, 300 labels). MPC on the JEPA's risk cuts contacts from 12.5% to 8.5% at no real cost
  in time; the directly supervised model never learned to slow (12.5%). The exact-branch oracle reaches 3.0% and a
  hand-written reactive rule 2.5%, at the price of missed goals. The gap to the oracle is the number to shrink.

## Built on

EB-JEPA (facebookresearch/eb_jepa, Apache-2.0): inverse-dynamics regulariser and the MPC planning pattern.
LeWorldModel (lucas-maes/le-wm) and keon/jepa (MIT): SIGReg. H-JEPA (kevinghst/H-JEPA, MIT): the background-bias
diagnosis. V-JEPA 2 (facebookresearch/vjepa2, MIT): the action-conditioned predictor design. JEPA-WMs
(facebookresearch/jepa-wms) is cited only: its licence is non-commercial.

## Next

The plan is in the report: swap the 2D runtime for x3d.wgpu headless frames of the same scene, then the notebooks'
`full` profile on a GPU, a learned Slot Attention arm, VGGT scored against exact x3d.wgpu cameras, generated video
graded by the same impossible-future suite, then a second scene director for the test set, HAnim pedestrians, and Lean modules
for continuity and permanence.
