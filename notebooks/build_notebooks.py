"""Build the x3d.jepa notebooks: self-contained (the code and the X3D scene are embedded), so each one runs
on Colab, on an RTX 6000 server or on a laptop with nothing but PyTorch installed.

usage: python3 -I notebooks/build_notebooks.py            (from the repo root; writes notebooks/*.ipynb)
"""
import base64, gzip, hashlib, json, os, subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = ["poc/crossing/x3d_jepa_poc.py", "poc/crossing/estimated_slots.py", "poc/crossing/closed_loop.py",
         "poc/crossing/model_families.py", "poc/crossing/crossing.x3d", "tests/test_world.py"]

def commit():
    try: return subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() or "local"
    except Exception: return "local"

def md(src): return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n")}
def code(src, form=False):
    meta = {"cellView": "form"} if form else {}
    return {"cell_type": "code", "metadata": meta, "execution_count": None, "outputs": [], "source": src.strip("\n")}

def payload():
    blob = {f: open(os.path.join(ROOT, f)).read() for f in FILES}
    raw = json.dumps(blob).encode()
    return base64.b64encode(gzip.compress(raw, 9)).decode(), hashlib.sha256(raw).hexdigest()[:12]

def common_head(title, proves, profiles):
    b64, sha = payload()
    return [
        md(f"""# {title}
{proves}

**How to run.** Colab: Runtime ▸ Change runtime type ▸ a GPU (T4, L4, A100 or G4), then Runtime ▸ Run all. A server with an
RTX 6000: open it in Jupyter and run all. No GPU: it runs on CPU too, slower. Pick a profile in the form cell:
{profiles}

Everything this notebook runs is embedded below (x3d.jepa `{commit()}`, payload `{sha}`), so the result doesn't depend on
anything outside it except PyTorch, NumPy and Matplotlib. If a cell prints ❌, stop and send the message."""),
        code("""
#@title 1. Machine check { display-mode: "form" }
import os, sys, json, time, shutil, subprocess, platform
IN_COLAB = "google.colab" in sys.modules
try:
    import torch, numpy, matplotlib
except ImportError as e:
    raise SystemExit(f"❌ missing package: {e}. pip install torch numpy matplotlib")
CUDA = torch.cuda.is_available()
print("python", platform.python_version(), "| torch", torch.__version__, "| numpy", numpy.__version__)
print("GPU:", torch.cuda.get_device_name(0) if CUDA else "none (CPU run)")
if CUDA:
    free, total = torch.cuda.mem_get_info(); print(f"GPU memory: {total/2**30:.1f} GiB ({free/2**30:.1f} free)")
print("CPUs:", os.cpu_count())
print("✅ ready")
""", form=True),
        code(f"""
#@title 2. Unpack the code and the X3D scene {{ display-mode: "form" }}
import base64, gzip, hashlib
PAYLOAD = "{b64}"
raw = gzip.decompress(base64.b64decode(PAYLOAD))
assert hashlib.sha256(raw).hexdigest()[:12] == "{sha}", "❌ payload damaged"
WORK = "/content/x3d_jepa" if IN_COLAB else os.path.abspath("x3d_jepa_run")
for rel, text in json.loads(raw).items():
    p = os.path.join(WORK, rel); os.makedirs(os.path.dirname(p), exist_ok=True); open(p, "w").write(text)
CODE = os.path.join(WORK, "poc", "crossing")
ENV = dict(os.environ, X3DJ_BATCH="512" if CUDA else "128", THREADS="1" if CUDA else str(os.cpu_count() or 1))

def run(script, *args, env=None):
    \"\"\"Run one experiment script, streaming its output; stop the notebook if it fails.\"\"\"
    cmd = [sys.executable, "-I", os.path.join(CODE, script), *map(str, args)]
    print("$", " ".join(cmd[2:]), flush=True)
    p = subprocess.Popen(cmd, cwd=WORK, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=dict(ENV, **(env or {{}})))
    for line in p.stdout: print(line, end="", flush=True)
    if p.wait() != 0: raise SystemExit(f"❌ {{script}} failed")

print("✅ unpacked to", WORK)
print(open(os.path.join(CODE, "crossing.x3d")).read()[:1200])
""", form=True),
        code("""
#@title 3. Fast checks (no training) { display-mode: "form" }
p = subprocess.run([sys.executable, "-I", os.path.join(WORK, "tests", "test_world.py")], cwd=WORK, capture_output=True, text=True, env=ENV)
print(p.stdout, p.stderr[-2000:])
if p.returncode: raise SystemExit("❌ checks failed")
print("✅ all checks passed")
""", form=True),
    ]

def save_cell(name, files):
    return code(f"""
#@title Save the evidence {{ display-mode: "form" }}
SAVE_TO_DRIVE = True  #@param {{type:"boolean"}}
stamp = time.strftime("%Y%m%d-%H%M%S")
dest = os.path.join("/content/drive/MyDrive/x3d.io/x3d-jepa-runs" if (IN_COLAB and SAVE_TO_DRIVE) else os.path.join(WORK, "runs"), f"{name}-{{PROFILE}}-{{stamp}}")
if IN_COLAB and SAVE_TO_DRIVE:
    from google.colab import drive; drive.mount("/content/drive")
os.makedirs(dest, exist_ok=True)
meta = {{"profile": PROFILE, "gpu": torch.cuda.get_device_name(0) if CUDA else "cpu", "torch": torch.__version__, "when": stamp}}
json.dump(meta, open(os.path.join(dest, "machine.json"), "w"), indent=1)
for f in {files!r}:
    src = os.path.join(CODE, f)
    if os.path.exists(src): shutil.copy(src, dest)
for f in os.listdir(WORK):
    if f.endswith(".png"): shutil.copy(os.path.join(WORK, f), dest)
print("✅ saved to", dest)
""", form=True)

PLOT_STYLE = """
import matplotlib.pyplot as plt, numpy as np
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
RED, SLATE, AMBER, GREY = "#e3120b", "#2e6f8e", "#9a6700", "#6b7680"
def ms(xs):
    xs = [x for x in xs if x == x]; m = float(np.mean(xs)) if xs else float("nan")
    return m, (float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0)
"""

# ---------------------------------------------------------------- 01
def nb01():
    cells = common_head("01 · The Crossing: an X3D scene trains and grades a JEPA",
        "An X3D file is the world. From it: counterfactual branches with exact labels, an action-conditioned JEPA trained on unlabelled futures, a label-efficiency race against direct supervision, violation-of-expectation tests (one breaks `X3D.Time.elapsed_mono`, a theorem in the Lean x3d-spec package), the X3D mutation test, and two anti-collapse variants taken from current JEPA code (SIGReg from LeJEPA / LeWorldModel, inverse dynamics from EB-JEPA / H-JEPA).",
        "`smoke` (a few minutes, proves the pipeline, numbers are not meaningful), `core` (the report's setting: 3 seeds), `full` (5 seeds, 4× the data, for a big GPU).")
    cells += [
        code("""
#@title 4. Profile { display-mode: "form" }
PROFILE = "core"  #@param ["smoke", "core", "full"]
CFG = {"smoke": dict(seeds=1, n=400, ep=3, extra=["--quick"]), "core": dict(seeds=3, n=2000, ep=16, extra=[]),
       "full": dict(seeds=5, n=8000, ep=24, extra=[])}[PROFILE]
print(PROFILE, CFG)
""", form=True),
        md("## Train and grade\nEach cell of the design (seed × director) trains a JEPA on unlabelled futures, then probes it at several label budgets against a same-architecture model trained on labels only."),
        code("""
#@title 5. Run every seed × director, then merge { display-mode: "form" }
import glob
for f in glob.glob(os.path.join(CODE, "parts", "*.json")): os.remove(f)
t0 = time.time()
for seed in range(CFG["seeds"]):
    for d in ("directed", "uniform"):
        run("x3d_jepa_poc.py", "--only", f"{seed}:{d}", "--n", CFG["n"], "--ep", CFG["ep"], *CFG["extra"])
run("x3d_jepa_poc.py", "--merge", *sorted(glob.glob(os.path.join(CODE, "parts", "*.json"))))
R = json.load(open(os.path.join(CODE, "results.json")))
print(f"✅ {len(R['runs'])} runs in {(time.time()-t0)/60:.1f} min on {R['config']['device']}")
""", form=True),
        code("#@title 6. Label efficiency { display-mode: \"form\" }\n" + PLOT_STYLE + """
runs = R["runs"]; budgets = sorted({int(k) for r in runs for k in r["curves"]["direct"]})
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for ax, (train, test) in zip(axs, (("directed", "test_uniform"), ("uniform", "test_uniform"))):
    for arm, col, ls, lab in (("jepa_probe", RED, "-", "JEPA (frozen) + probe"), ("direct", SLATE, "--", "direct supervision")):
        v = [ms([r["curves"][arm][str(n)][test]["auc"] for r in runs if r["director"] == train]) for n in budgets]
        ax.errorbar(budgets, [m for m, _ in v], yerr=[s for _, s in v], color=col, ls=ls, marker="o", capsize=3, label=lab)
    ax.set_xscale("log"); ax.set_xticks(budgets); ax.set_xticklabels(budgets); ax.set_xlabel("labelled outcomes")
    ax.set_title(f"train {train} → test {test[5:]}"); ax.grid(alpha=.25)
axs[0].set_ylabel("risk AUC"); axs[0].legend(); plt.tight_layout(); plt.savefig(os.path.join(WORK, "01_label_efficiency.png")); plt.show()
for n in budgets:
    j = ms([r["curves"]["jepa_probe"][str(n)]["test_uniform"]["auc"] for r in runs if r["director"] == "directed"])
    d = ms([r["curves"]["direct"][str(n)]["test_uniform"]["auc"] for r in runs if r["director"] == "directed"])
    print(f"{n:5d} labels   JEPA {j[0]:.3f} ± {j[1]:.3f}   direct {d[0]:.3f} ± {d[1]:.3f}   gap {j[0]-d[0]:+.3f}")
""", form=True),
        code("#@title 7. Violation of expectation and the X3D checks { display-mode: \"form\" }\n" + PLOT_STYLE + """
kinds = ["teleport", "vanish", "time_reversal"]
v = [ms([r["voe"][k]["auc"] for r in R["runs"]]) for k in kinds]
fig, ax = plt.subplots(figsize=(6.5, 3.4))
ax.bar(range(3), [m for m, _ in v], yerr=[s for _, s in v], color=RED, capsize=4)
ax.axhline(.5, ls="--", color=GREY); ax.set_xticks(range(3)); ax.set_xticklabels(["teleport\\n(continuity)", "vanish\\n(permanence)", "clock backwards\\n(X3D.Time.elapsed_mono)"])
ax.set_ylim(0, 1); ax.set_ylabel("surprise AUC"); ax.set_title("Impossible futures, caught by prediction error")
plt.tight_layout(); plt.savefig(os.path.join(WORK, "01_voe.png")); plt.show()
d = {k: ms([r["diag"][k] for r in R["runs"]])[0] for k in ("pred_err", "persistence_err", "action_shuffled_err", "effective_rank")}
print(f"world model error {d['pred_err']:.3f} | 'nothing changes' {d['persistence_err']:.3f} | action shuffled {d['action_shuffled_err']:.3f} | effective rank {d['effective_rank']:.1f}")
m = R["mutation"]
print(f"X3D mutation test, hidden-pedestrian cases: as authored {m['original']['hidden_frac_active']:.0%}, occluder moved {m['occluder_moved']['hidden_frac_active']:.0%}, occluder deleted {m['occluder_deleted']['hidden_frac_active']:.0%}")
print("determinism:", R["determinism"], "| loader rejects unsupported X3D:", R["validator_rejects_unsupported"])
""", form=True),
        md("## Two ideas from current JEPA code\n**SIGReg** (LeJEPA, LeWorldModel) replaces the VICReg variance/covariance terms with one statistic that pushes random projections of the embedding toward a Gaussian. **Inverse dynamics** (EB-JEPA, and the H-JEPA fix for DROID) adds a head that must recover the action from the embeddings before and after. Both run on seed 0, directed, against the same baseline."),
        code("""
#@title 8. Ablations: SIGReg and inverse dynamics { display-mode: "form" }
abl = {"baseline (VICReg)": next(r for r in R["runs"] if r["seed"] == 0 and r["director"] == "directed")}
for tag, env in (("sigreg", {"X3DJ_REG": "sigreg"}), ("idm", {"IDM_W": "1.0"})):
    run("x3d_jepa_poc.py", "--only", "0:directed", "--n", CFG["n"], "--ep", CFG["ep"], "--tag", tag, *CFG["extra"], env=env)
    abl[tag] = json.load(open(os.path.join(CODE, f"parts_{tag}", "part_0_directed.json")))["runs"][0]
b = sorted({int(k) for k in abl["baseline (VICReg)"]["curves"]["jepa_probe"]})
print(f"{'variant':20s} {'VoE all':>8s} {'teleport':>9s} {'vanish':>7s} {'clock':>6s} {'pred/persist':>13s}  risk AUC @ " + " ".join(f"{n:>6d}" for n in b))
for k, r in abl.items():
    print(f"{k:20s} {r['voe']['all']['auc']:8.3f} {r['voe']['teleport']['auc']:9.3f} {r['voe']['vanish']['auc']:7.3f} {r['voe']['time_reversal']['auc']:6.3f} "
          f"{r['diag']['pred_err']/r['diag']['persistence_err']:13.2f}            " + " ".join(f"{r['curves']['jepa_probe'][str(n)]['test_uniform']['auc']:6.3f}" for n in b))
""", form=True),
        save_cell("01-crossing", ["results.json", "results_sigreg.json", "results_idm.json"]),
    ]
    return cells

# ---------------------------------------------------------------- 02
def nb02():
    cells = common_head("02 · Exact vs estimated identity: what the scene graph is worth against SAM-style tracking",
        "A crowd of look-alikes at the crossing. The same JEPA gets its object slots from exact X3D identity (DEF names), from a SAM-style memory tracker on perfect masks, from the same tracker on realistic masks (touching people merge, 10% of detections missed), or from a class-level 'person' mask. The gap between the arms is X3D's advantage, measured.",
        "`smoke` (minutes, pipeline only), `core` (3 seeds, the report's setting), `full` (5 seeds, 4× data).")
    cells += [
        code("""
#@title 4. Profile { display-mode: "form" }
PROFILE = "core"  #@param ["smoke", "core", "full"]
CFG = {"smoke": dict(seeds=1, n=150, ep=2), "core": dict(seeds=3, n=1500, ep=16), "full": dict(seeds=5, n=6000, ep=24)}[PROFILE]
MODES = ["exact", "tracker", "tracker_real", "concept"]
print(PROFILE, CFG)
""", form=True),
        code("#@title 5. See a swap: exact identity vs the realistic tracker { display-mode: \"form\" }\n" + PLOT_STYLE + """
sys.path.insert(0, CODE)
import importlib, x3d_jepa_poc as P, estimated_slots as E
scene = P.load_x3d(os.path.join(CODE, "crossing.x3d"))
E.REAL = True
for seed in range(200):                    # find an episode where the realistic tracker loses Ped_01
    rng = np.random.default_rng(seed); w = E.World2(scene, rng, False); frames = []
    for t in range(60):
        w.step(P.SPEEDS[0] if w.az < w.lane - 0.8 else P.SPEEDS[2])
        frames.append((w.render_mode("exact"), w.render_mode("tracker_real"), w.visible() and not w.id_ok()))
    if sum(f[2] for f in frames) >= 3: break
E.REAL = False
idx = np.linspace(0, len(frames) - 1, 8).astype(int)
def rgb(o):
    img = np.ones((o.shape[1], o.shape[2], 3)) * .96
    img[o[0] > 0] = (.55, .55, .6); img[(o[3] + o[4]) > 0] = (.18, .44, .56); img[(o[1] + o[2]) > 0] = (.89, .07, .04)
    return img[::-1]
fig, axs = plt.subplots(2, 8, figsize=(13, 3.6))
for j, i in enumerate(idx):
    for row, name in ((0, "exact X3D"), (1, "realistic tracker")):
        axs[row, j].imshow(rgb(frames[i][row]), interpolation="nearest"); axs[row, j].set_xticks([]); axs[row, j].set_yticks([])
        if j == 0: axs[row, j].set_ylabel(name)
    axs[0, j].set_title(f"t={0.15*(i+1):.1f}s" + (" · swap" if frames[i][2] else ""), fontsize=8, color=RED if frames[i][2] else "k")
fig.suptitle("Red = slot A (who the model thinks is Ped_01), blue = everyone else, grey = static scene (episode %d)" % seed, fontsize=9)
plt.tight_layout(); plt.savefig(os.path.join(WORK, "02_swap.png")); plt.show()
""", form=True),
        code("""
#@title 6. Run every arm × seed { display-mode: "form" }
import glob
for f in glob.glob(os.path.join(CODE, "parts_es", "*.json")): os.remove(f)
t0 = time.time()
for seed in range(CFG["seeds"]):
    for m in MODES:
        run("estimated_slots.py", "--mode", m, "--seed", seed, "--n", CFG["n"], "--ep", CFG["ep"])
run("estimated_slots.py", "--merge", *sorted(glob.glob(os.path.join(CODE, "parts_es", "*.json"))))
ES = json.load(open(os.path.join(CODE, "estimated_slots_results.json")))["parts"]
print(f"✅ {len(ES)} runs in {(time.time()-t0)/60:.1f} min")
""", form=True),
        code("#@title 7. The gap { display-mode: \"form\" }\n" + PLOT_STYLE + """
names = {"exact": "exact X3D", "tracker": "tracker, perfect masks", "tracker_real": "tracker, realistic masks", "concept": "concept mask"}
cols = {"exact": RED, "tracker": SLATE, "tracker_real": AMBER, "concept": GREY}
subsets = ["all", "crowded", "occluded", "clear"]
fig, ax = plt.subplots(figsize=(9, 3.6)); w = .2
for j, m in enumerate(MODES):
    v = [ms([p["voe"][s]["auc"] for p in ES if p["mode"] == m]) for s in subsets]
    ax.bar(np.arange(4) + (j - 1.5) * w, [a for a, _ in v], w, yerr=[b for _, b in v], color=cols[m], label=names[m], capsize=2)
ax.axhline(.5, ls="--", color=GREY); ax.set_xticks(range(4)); ax.set_xticklabels(subsets); ax.set_ylim(0, 1)
ax.set_ylabel("surprise AUC on Ped_01"); ax.legend(fontsize=8, ncol=2); plt.tight_layout(); plt.savefig(os.path.join(WORK, "02_gap.png")); plt.show()
print(f"{'slots from':26s} {'identity':>9s} {'VoE all':>8s} {'crowded':>8s} {'occluded':>9s} {'risk@1500':>10s}")
for m in MODES:
    ps = [p for p in ES if p["mode"] == m]
    ida = ms([p["id_acc_test"] for p in ps])[0] if ps[0]["id_acc_test"] is not None else float("nan")
    print(f"{names[m]:26s} {ida:9.2f} {ms([p['voe']['all']['auc'] for p in ps])[0]:8.3f} {ms([p['voe']['crowded']['auc'] for p in ps])[0]:8.3f} "
          f"{ms([p['voe']['occluded']['auc'] for p in ps])[0]:9.3f} {ms([p['risk']['1500']['all']['auc'] for p in ps])[0]:10.3f}")
""", form=True),
        save_cell("02-identity", ["estimated_slots_results.json"]),
    ]
    return cells

# ---------------------------------------------------------------- 03
def nb03():
    cells = common_head("03 · Let the JEPA drive: closed-loop planning through the Crossing",
        "Model-predictive control: every step the agent asks the world model what continue / slow / stop would lead to, scores each by progress minus weighted predicted risk, acts, and replans (the PLDM / DINO-WM / EB-JEPA recipe, with an action space small enough to enumerate). Compared on the same fixed episodes with always-continue, a reactive rule, a direct-supervision model and the simulator's exact counterfactuals (the oracle).",
        "`smoke` (minutes), `core` (200 episodes), `full` (1,000 episodes, 4× data).")
    cells += [
        code("""
#@title 4. Profile { display-mode: "form" }
PROFILE = "core"  #@param ["smoke", "core", "full"]
CFG = {"smoke": dict(episodes=24, n=300, ep=3, labels=90), "core": dict(episodes=200, n=2000, ep=16, labels=300),
       "full": dict(episodes=1000, n=8000, ep=24, labels=300)}[PROFILE]
print(PROFILE, CFG)
""", form=True),
        code("""
#@title 5. Train, then drive { display-mode: "form" }
run("closed_loop.py", "--episodes", CFG["episodes"], "--n", CFG["n"], "--ep", CFG["ep"], "--labels", CFG["labels"])
CL = json.load(open(os.path.join(CODE, "closed_loop_results.json")))
print("risk weight picked on validation episodes:", CL["lam"])
""", form=True),
        code("#@title 6. Safety against speed { display-mode: \"form\" }\n" + PLOT_STYLE + """
pols = ["continue", "reactive", "direct", "jepa", "oracle"]; cols = [GREY, AMBER, SLATE, RED, "k"]
fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
for p, c in zip(pols, cols):
    r = CL["policies"][p]
    axs[0].scatter(r["time_to_goal"] or np.nan, r["contact_rate"], s=80, color=c, label=p)
axs[0].set_xlabel("mean time to goal (s)"); axs[0].set_ylabel("contact rate"); axs[0].legend(fontsize=8); axs[0].grid(alpha=.25)
axs[0].set_title("lower-left is better")
for p, c in zip(pols, cols):
    ex = CL["examples"][p][0]
    axs[1].plot([s["t"] for s in ex], [s["az"] for s in ex], color=c, label=p)
ex = CL["examples"]["continue"][0]
axs[1].plot([s["t"] for s in ex], [s["pz"] if abs(s["px"]) < 1.0 else np.nan for s in ex], "o", color=RED, ms=3, alpha=.4, label="pedestrian in the agent's lane")
axs[1].set_xlabel("time (s)"); axs[1].set_ylabel("agent z (m)"); axs[1].set_title("one episode: who waits, and when"); axs[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig(os.path.join(WORK, "03_closed_loop.png")); plt.show()
print(f"{'policy':10s} {'contact':>8s} {'near-miss':>10s} {'done':>6s} {'t goal':>7s}   contact (attentive / inattentive)")
for p in pols:
    r = CL["policies"][p]; a = r["by_attention"]
    print(f"{p:10s} {r['contact_rate']:8.3f} {r['near_miss_rate']:10.3f} {r['completion']:6.2f} {r['time_to_goal'] or float('nan'):7.2f}   "
          f"{a['attentive']['contact_rate']:.3f} / {a['inattentive']['contact_rate']:.3f}")
""", form=True),
        save_cell("03-closed-loop", ["closed_loop_results.json"]),
    ]
    return cells

# ---------------------------------------------------------------- 04
def nb04():
    cells = common_head("04 · Four model families, one X3D bench",
        "Same scenes, same encoder and action-conditioned predictor; only the training objective changes. **JEPA** predicts the future's embedding. **Generative** predicts the future's pixels through a decoder (the objective of Dreamer-style world models and of video world models such as Cosmos or Genie, at toy scale). **Contrastive** scores the predicted embedding against the batch's other futures (CPC, C-SWM). **Direct** learns only from labels. The X3D bench grades all four on label efficiency and on impossible futures.",
        "`smoke` (minutes), `core` (3 seeds), `full` (5 seeds, 4× data).")
    cells += [
        code("""
#@title 4. Profile { display-mode: "form" }
PROFILE = "core"  #@param ["smoke", "core", "full"]
CFG = {"smoke": dict(seeds=1, n=200, ep=2), "core": dict(seeds=3, n=2000, ep=16), "full": dict(seeds=5, n=8000, ep=24)}[PROFILE]
print(PROFILE, CFG)
""", form=True),
        code("""
#@title 5. Train every family × seed { display-mode: "form" }
import glob
for f in glob.glob(os.path.join(CODE, "parts_mf", "*.json")): os.remove(f)
t0 = time.time()
for seed in range(CFG["seeds"]):
    run("model_families.py", "--seed", seed, "--n", CFG["n"], "--ep", CFG["ep"])
MF = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(CODE, "parts_mf", "*.json")))]
json.dump(MF, open(os.path.join(CODE, "model_families_results.json"), "w"), indent=1)
print(f"✅ {len(MF)} seeds in {(time.time()-t0)/60:.1f} min")
""", form=True),
        code("#@title 6. Compare { display-mode: \"form\" }\n" + PLOT_STYLE + """
fams = ["jepa", "generative", "contrastive", "direct"]; cols = {"jepa": RED, "generative": AMBER, "contrastive": SLATE, "direct": GREY}
budgets = [90, 300, 2000]
fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
for f in fams:
    v = [ms([r["families"][f]["risk"][str(n)]["uniform"]["auc"] for r in MF]) for n in budgets]
    axs[0].errorbar(budgets, [a for a, _ in v], yerr=[b for _, b in v], marker="o", capsize=3, color=cols[f], label=f)
axs[0].set_xscale("log"); axs[0].set_xticks(budgets); axs[0].set_xticklabels(budgets); axs[0].set_xlabel("labelled outcomes")
axs[0].set_ylabel("risk AUC (uniform test)"); axs[0].legend(fontsize=8); axs[0].grid(alpha=.25)
bars = [("jepa", "latent"), ("contrastive", "latent"), ("generative", "latent"), ("generative", "pixel")]
v = [ms([r["families"][f]["voe"][sp]["all"] for r in MF]) for f, sp in bars]
axs[1].bar(range(4), [a for a, _ in v], yerr=[b for _, b in v], color=[cols[f] for f, _ in bars], capsize=3)
axs[1].axhline(.5, ls="--", color=GREY); axs[1].set_ylim(0, 1); axs[1].set_xticks(range(4))
axs[1].set_xticklabels([f"{f}\\n({sp} error)" for f, sp in bars], fontsize=8); axs[1].set_ylabel("surprise AUC, all kinds")
plt.tight_layout(); plt.savefig(os.path.join(WORK, "04_families.png")); plt.show()
print(f"{'family':12s} {'train s':>8s}   risk AUC @ 90 / 300 / 2000        VoE (teleport / vanish / clock)")
for f in fams:
    rs = [r["families"][f] for r in MF]
    risk = " / ".join(f"{ms([x['risk'][str(n)]['uniform']['auc'] for x in rs])[0]:.3f}" for n in budgets)
    voe = "" if f == "direct" else " | ".join(sp + " " + " / ".join(f"{ms([x['voe'][sp][k] for x in rs])[0]:.2f}" for k in ("teleport", "vanish", "time_reversal")) for sp in rs[0]["voe"])
    print(f"{f:12s} {ms([x.get('train_s', 0) for x in rs])[0]:8.0f}   {risk:30s}   {voe}")
""", form=True),
        save_cell("04-families", ["model_families_results.json"]),
    ]
    return cells

def write(name, cells):
    nb = {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
          "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                       "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}}}
    for i, c in enumerate(nb["cells"]): c["id"] = f"c{i:02d}"
    p = os.path.join(ROOT, "notebooks", name); json.dump(nb, open(p, "w"), indent=1); print("wrote", p)

if __name__ == "__main__":
    write("01_crossing_jepa.ipynb", nb01()); write("02_exact_vs_estimated_identity.ipynb", nb02())
    write("03_closed_loop_planning.ipynb", nb03()); write("04_model_families.ipynb", nb04())
