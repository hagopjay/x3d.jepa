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
| `tests/test_world.py` | Fast checks with no training: loader subset, determinism, branches, TimeSensor laws, X3D mutation, VoE clips. |
| `lean/laws.json` | Each VoE family mapped to the law it breaks and the Lean theorem that states it, where one exists. |
| `tools/loom_jepa.py` | Writes loom nodes and edges: Scene → Experiment → VoE suite → Law → Theorem. |
| `tools/build_report.py` | Builds `docs/index.html` from `results.json`. |

## Run it

```bash
pip install torch numpy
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
```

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

## Next

The plan is in the report: swap the 2D runtime for x3d.wgpu headless frames of the same scene, then a Colab
G4 notebook in x3d.lab, then a second scene director for the test set, HAnim pedestrians, and Lean modules
for continuity and permanence.
