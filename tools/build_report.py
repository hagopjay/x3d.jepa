"""Build docs/index.html (the evaluation report) from poc/crossing/results.json.
usage: python3 -I tools/build_report.py poc/crossing/results.json docs/style.css docs/index.html
Every number in the report's PoC section is computed here from results.json."""
import json, math, sys, html
R = json.load(open(sys.argv[1])); STYLE = open(sys.argv[2]).read(); OUT = sys.argv[3]
runs = R["runs"]; seeds = sorted({r["seed"] for r in runs})
budgets = sorted({int(k) for r in runs for k in r["curves"]["direct"]})

def ms(xs):
    xs = [x for x in xs if x == x]
    if not xs: return float("nan"), 0.0
    m = sum(xs) / len(xs); sd = math.sqrt(sum((x - m) ** 2 for x in xs) / max(1, len(xs) - 1)) if len(xs) > 1 else 0.0
    return m, sd

def cell(director, arm, n, test, metric):
    return ms([r["curves"][arm][str(n)][test][metric] for r in runs if r["director"] == director])

def f(x, d=2): return "n/a" if x != x else f"{x:.{d}f}"
def pm(t, d=2): return f"{f(t[0], d)} ± {f(t[1], d)}"

# ---------- charts ----------
def line_chart(director, test, metric, title, ylo, yhi, legend='low'):
    W, Hh, L, B, T, Rr = 560, 310, 56, 44, 42, 16
    xs = [math.log10(n) for n in budgets]; x0, x1 = min(xs), max(xs)
    X = lambda n: L + (math.log10(n) - x0) / (x1 - x0) * (W - L - Rr)
    Y = lambda v: T + (yhi - v) / (yhi - ylo) * (Hh - T - B)
    o = [f'<svg viewBox="0 0 {W} {Hh}" role="img" aria-label="{html.escape(title)}">']
    for k in range(6):
        v = ylo + (yhi - ylo) * k / 5
        o.append(f'<line x1="{L}" x2="{W-Rr}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="currentColor" stroke-opacity=".12"/>'
                 f'<text x="{L-8}" y="{Y(v)+4:.1f}" text-anchor="end" class="t2">{v:.2f}</text>')
    for n in budgets:
        o.append(f'<text x="{X(n):.1f}" y="{Hh-B+18}" text-anchor="middle" class="t2">{n}</text>')
    o.append(f'<text x="{(L+W)/2}" y="{Hh-6}" text-anchor="middle" class="t2">labelled outcomes (log scale)</text>')
    o.append(f'<text x="{L-40}" y="{T-20}" class="t1">{html.escape(title)}</text>')
    for arm, col, dash in (("jepa_probe", "var(--red)", ""), ("direct", "var(--slate)", "6 4")):
        pts = [(X(n), Y(cell(director, arm, n, test, metric)[0])) for n in budgets]
        o.append(f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in pts)}" fill="none" stroke="{col}" stroke-width="2.4" stroke-dasharray="{dash}"/>')
        for n, (a, b) in zip(budgets, pts):
            sd = cell(director, arm, n, test, metric)[1]
            o.append(f'<line x1="{a:.1f}" x2="{a:.1f}" y1="{Y(cell(director, arm, n, test, metric)[0]-sd):.1f}" y2="{Y(cell(director, arm, n, test, metric)[0]+sd):.1f}" stroke="{col}" stroke-width="1.2"/>'
                     f'<circle cx="{a:.1f}" cy="{b:.1f}" r="3.6" fill="{col}"/>')
        lab = "JEPA (frozen) + probe" if arm == "jepa_probe" else "direct supervised"
        ly = (Hh - B - 34 if legend == "low" else T + 10) + (0 if arm == "jepa_probe" else 18)
        o.append(f'<line x1="{W-210}" x2="{W-186}" y1="{ly-4}" y2="{ly-4}" stroke="{col}" stroke-width="2.4" stroke-dasharray="{dash}"/>'
                 f'<text x="{W-180}" y="{ly}" class="t2">{lab}</text>')
    o.append("</svg>"); return "".join(o)

def voe_chart():
    kinds = ["teleport", "vanish", "time_reversal"]
    labels = {"teleport": "teleport", "vanish": "vanish", "time_reversal": "clock backwards"}
    r0 = [r for r in runs if "voe_no_slots" in r]
    series = [("with X3D-identity slots", "var(--red)", [ms([r["voe"][k]["auc"] for r in r0]) for k in kinds])]
    if r0: series.append(("one monolithic latent", "var(--slate)", [ms([r["voe_no_slots"][k]["auc"] for r in r0]) for k in kinds]))
    rr = [r for r in runs if "voe_random_init" in r]
    if rr: series.append(("untrained network", "var(--mute)", [ms([r["voe_random_init"][k]["auc"] for r in rr]) for k in kinds]))
    W, Hh, L, B, T = 620, 300, 50, 54, 20; gw = (W - L - 10) / len(kinds); bw = gw / (len(series) + 1)
    Y = lambda v: T + (1 - v) * (Hh - T - B)
    o = [f'<svg viewBox="0 0 {W} {Hh}" role="img" aria-label="Surprise AUC by violation type">']
    for k in range(6):
        v = k / 5
        o.append(f'<line x1="{L}" x2="{W-10}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="currentColor" stroke-opacity=".12"/><text x="{L-8}" y="{Y(v)+4:.1f}" text-anchor="end" class="t2">{v:.1f}</text>')
    o.append(f'<line x1="{L}" x2="{W-10}" y1="{Y(.5):.1f}" y2="{Y(.5):.1f}" stroke="currentColor" stroke-dasharray="4 4" stroke-opacity=".6"/><text x="{W-10}" y="{Y(.5)+14:.1f}" text-anchor="end" class="t2">chance</text>')
    for i, k in enumerate(kinds):
        gx = L + i * gw + bw / 2
        for j, (name, col, vals) in enumerate(series):
            m, sd = vals[i]; x = gx + j * bw
            o.append(f'<rect x="{x:.1f}" y="{Y(m):.1f}" width="{bw*0.86:.1f}" height="{Y(0)-Y(m):.1f}" fill="{col}"/>'
                     f'<text x="{x+bw*0.43:.1f}" y="{Y(m)-5:.1f}" text-anchor="middle" class="t2">{m:.2f}</text>')
        o.append(f'<text x="{gx+len(series)*bw/2:.1f}" y="{Hh-B+18}" text-anchor="middle" class="t2">{labels[k]}</text>')
    lx = L
    for name, col, _ in series:
        o.append(f'<rect x="{lx}" y="{Hh-18}" width="10" height="10" fill="{col}"/><text x="{lx+14}" y="{Hh-9}" class="t2">{name}</text>'); lx += 14 + 6.4 * len(name) + 22
    o.append("</svg>"); return "".join(o)

# ---------- numbers ----------
D = R["data"]; M = R["mutation"]
voe_all = {k: ms([r["voe"][k]["auc"] for r in runs]) for k in ("teleport", "vanish", "time_reversal", "all")}
ns = [r for r in runs if "voe_no_slots" in r]
voe_ns = {k: ms([r["voe_no_slots"][k]["auc"] for r in ns]) for k in ("teleport", "vanish", "time_reversal", "all")} if ns else None
diag = {k: ms([r["diag"][k] for r in runs]) for k in ("pred_err", "action_shuffled_err", "persistence_err", "effective_rank")}
noact = [r["diag_noact"] for r in runs if "diag_noact" in r]
lo, hi = budgets[0], budgets[-1]
def gap(director, test, n, metric="auc"):
    return cell(director, "jepa_probe", n, test, metric)[0] - cell(director, "direct", n, test, metric)[0]

rows = []
for director in ("directed", "uniform"):
    for test in ("test_directed", "test_uniform"):
        for n in budgets:
            j, d = cell(director, "jepa_probe", n, test, "auc"), cell(director, "direct", n, test, "auc")
            jr, dr = cell(director, "jepa_probe", n, test, "regret"), cell(director, "direct", n, test, "regret")
            rows.append(f"<tr><td>{director}</td><td>{test.replace('test_','')}</td><td>{n}</td><td>{pm(j)}</td><td>{pm(d)}</td><td>{pm(jr,3)}</td><td>{pm(dr,3)}</td></tr>")

r0 = ns[0] if ns else None
def c2(director, test, arm, n, metric="auc"): return f(cell(director, arm, n, test, metric)[0], 2)
ctx = dict(
    vall_s0=f(r0["voe"]["all"]["auc"]) if r0 else "n/a",
    ns_tele=f(r0["voe_no_slots"]["teleport"]["auc"]) if r0 else "n/a", ns_van=f(r0["voe_no_slots"]["vanish"]["auc"]) if r0 else "n/a",
    ns_trev=f(r0["voe_no_slots"]["time_reversal"]["auc"]) if r0 else "n/a",
    j90=c2("directed", "test_uniform", "jepa_probe", 90), d90=c2("directed", "test_uniform", "direct", 90),
    j300=c2("directed", "test_uniform", "jepa_probe", 300), d300=c2("directed", "test_uniform", "direct", 300),
    j2k=c2("directed", "test_uniform", "jepa_probe", budgets[-1]), d2k=c2("directed", "test_uniform", "direct", budgets[-1]),
    jdd90=c2("directed", "test_directed", "jepa_probe", 90), ddd900=c2("directed", "test_directed", "direct", 900),
    dir_dd_direct=c2("directed", "test_directed", "direct", budgets[-1]), uni_dd_direct=c2("uniform", "test_directed", "direct", budgets[-1]),
    dir_dd_rj=f(cell("directed", "jepa_probe", budgets[-1], "test_directed", "regret")[0], 3), uni_dd_rj=f(cell("uniform", "jepa_probe", budgets[-1], "test_directed", "regret")[0], 3),
    dir_uu_direct=c2("directed", "test_uniform", "direct", budgets[-1]), uni_uu_direct=c2("uniform", "test_uniform", "direct", budgets[-1]),
    seeds=len(seeds), budgets=", ".join(map(str, budgets)), elapsed=f"{R['elapsed_s']/60:.0f}",
    fc_dir=f"{100*D['directed']['frac_contrastive']:.0f}%", fc_uni=f"{100*D['uniform']['frac_contrastive']:.0f}%",
    rr_dir=f"{100*D['directed']['risk_rate']:.0f}%", rr_uni=f"{100*D['uniform']['risk_rate']:.0f}%",
    hid_orig=f"{100*M['original']['hidden_frac_active']:.0f}%", hid_moved=f"{100*M['occluder_moved']['hidden_frac_active']:.0f}%",
    hid_gone=f"{100*M['occluder_deleted']['hidden_frac_active']:.0f}%",
    tele=pm(voe_all["teleport"]), van=pm(voe_all["vanish"]), trev=pm(voe_all["time_reversal"]), vall=f(voe_all["all"][0]),
    ns_all=f(voe_ns["all"][0]) if voe_ns else "n/a",
    pe=f(diag["pred_err"][0], 3), pers=f(diag["persistence_err"][0], 3), shuf=f(diag["action_shuffled_err"][0], 3),
    ratio=f(diag["persistence_err"][0] / diag["pred_err"][0], 1), shufratio=f(diag["action_shuffled_err"][0] / diag["pred_err"][0], 1),
    erank=f(diag["effective_rank"][0], 1),
    noact_pe=f(ms([d["pred_err"] for d in noact])[0], 3) if noact else "n/a",
    gap_lo_uu=f(gap("uniform", "test_uniform", lo), 3), gap_hi_uu=f(gap("uniform", "test_uniform", hi), 3),
    gap_lo_dd=f(gap("directed", "test_directed", lo), 3), gap_hi_dd=f(gap("directed", "test_directed", hi), 3),
    gap_lo_du=f(gap("directed", "test_uniform", lo), 3), gap_hi_du=f(gap("directed", "test_uniform", hi), 3),
    j_lo_du=pm(cell("directed", "jepa_probe", lo, "test_uniform", "auc")), d_lo_du=pm(cell("directed", "direct", lo, "test_uniform", "auc")),
    j_hi_du=pm(cell("directed", "jepa_probe", hi, "test_uniform", "auc")), d_hi_du=pm(cell("directed", "direct", hi, "test_uniform", "auc")),
    j_lo_uu=pm(cell("uniform", "jepa_probe", lo, "test_uniform", "auc")), d_lo_uu=pm(cell("uniform", "direct", lo, "test_uniform", "auc")),
    lo=lo, hi=hi, sha=R["scene_sha"], det="yes" if R["determinism"] else "NO", rej="yes" if R["validator_rejects_unsupported"] else "NO",
    chart_du=line_chart("directed", "test_uniform", "auc", "Trained on directed scenes, tested on uniform scenes: risk AUC", 0.4, 1.0),
    chart_uu=line_chart("uniform", "test_uniform", "auc", "Trained and tested on uniform scenes: risk AUC", 0.4, 1.0),
    chart_dr=line_chart("directed", "test_directed", "regret", "Directed → directed: decision regret (lower is better)", 0.0, round(max(cell("directed", a, n, "test_directed", "regret")[0] for a in ("jepa_probe", "direct") for n in budgets) * 1.5, 2), legend="high"),
    chart_voe=voe_chart(), table="\n".join(rows), style=STYLE,
)
# ---------- exact vs estimated identity (poc/crossing/estimated_slots_results.json, optional) ----------
import os
ESP = os.path.join(os.path.dirname(sys.argv[1]), "estimated_slots_results.json")
ARMS = [("exact", "Exact X3D identity (DEF names)", "var(--red)"), ("tracker", "SAM-style tracker, perfect masks", "var(--slate)"),
        ("tracker_real", "SAM-style tracker, realistic masks", "var(--amber)"), ("concept", "Concept mask only (all people, no instances)", "var(--mute)")]
def es_section():
    if not os.path.exists(ESP): return "", ""
    parts = json.load(open(ESP))["parts"]
    by = {a: [p for p in parts if p["mode"] == a] for a, _, _ in ARMS}
    g = lambda a, fn: ms([fn(p) for p in by[a]])
    nseeds = min(len(v) for v in by.values())
    rows = []
    for a, name, _ in ARMS:
        ida = "1.00 (by construction)" if a == "exact" else ("n/a" if a == "concept" else f"{pm(g(a, lambda p: p['id_acc_test']))} (crowded {f(g(a, lambda p: p['id_acc_crowded'])[0])})")
        rows.append(f"<tr><td>{name}</td><td>{ida}</td><td>{pm(g(a, lambda p: p['voe']['all']['auc']))}</td><td>{pm(g(a, lambda p: p['voe']['crowded']['auc']))}</td><td>{pm(g(a, lambda p: p['voe']['occluded']['auc']))}</td>"
                    f"<td>{pm(g(a, lambda p: p['risk']['100']['all']['auc']))}</td><td>{pm(g(a, lambda p: p['risk']['1500']['all']['auc']))}</td><td>{pm(g(a, lambda p: p['risk']['1500']['crowded']['auc']))}</td></tr>")
    # chart: VoE AUC all / crowded / occluded per arm
    groups = [("all clips", "all"), ("crowded", "crowded"), ("occluded", "occluded"), ("clear", "clear")]
    W, Hh, L, B, T = 680, 300, 50, 54, 20; gw = (W - L - 10) / len(groups); bw = gw / (len(ARMS) + 1)
    Y = lambda v: T + (1 - v) * (Hh - T - B)
    o = [f'<svg viewBox="0 0 {W} {Hh}" role="img" aria-label="Surprise AUC by identity source">']
    for k in range(6):
        v = k / 5; o.append(f'<line x1="{L}" x2="{W-10}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="currentColor" stroke-opacity=".12"/><text x="{L-8}" y="{Y(v)+4:.1f}" text-anchor="end" class="t2">{v:.1f}</text>')
    o.append(f'<line x1="{L}" x2="{W-10}" y1="{Y(.5):.1f}" y2="{Y(.5):.1f}" stroke="currentColor" stroke-dasharray="4 4" stroke-opacity=".6"/>')
    for i, (lab, key) in enumerate(groups):
        gx = L + i * gw + bw / 2
        for j, (a, name, col) in enumerate(ARMS):
            m = g(a, lambda p: p["voe"][key]["auc"])[0]; x = gx + j * bw
            o.append(f'<rect x="{x:.1f}" y="{Y(m):.1f}" width="{bw*0.86:.1f}" height="{Y(0)-Y(m):.1f}" fill="{col}"/><text x="{x+bw*0.43:.1f}" y="{Y(m)-5:.1f}" text-anchor="middle" class="t2">{m:.2f}</text>')
        o.append(f'<text x="{gx+len(ARMS)*bw/2:.1f}" y="{Hh-B+18}" text-anchor="middle" class="t2">{lab}</text>')
    lx, ly = L, Hh - 18
    for a, name, col in ARMS:
        short = {"exact": "exact X3D", "tracker": "tracker, perfect masks", "tracker_real": "tracker, realistic masks", "concept": "concept mask"}[a]
        o.append(f'<rect x="{lx}" y="{ly}" width="10" height="10" fill="{col}"/><text x="{lx+14}" y="{ly+9}" class="t2">{short}</text>'); lx += 14 + 6.4 * len(short) + 22
    o.append("</svg>")
    E = lambda a, fn: f(g(a, fn)[0])
    sec = f"""<section id="identity"><div class="wrap">
<h2>Exact identity vs estimated identity</h2>
<p class="dek">Vision is getting good at estimating who is who in video. So how much does a JEPA lose when its object slots come from a tracker instead of the scene graph? <b>In crowds, a lot. With perfect masks, very little.</b></p>
<p>Same Crossing scene, plus 0 to 4 look-alike bystanders milling on both kerbs of the crossing. Only Ped_01 can reach the agent's path. Same network, same data, same training; only the source of the object slots changes (static scene / slot A / slot B):</p>
<ul>
<li><b>Exact:</b> slot A is Ped_01, from its DEF name.</li>
<li><b>SAM-style tracker, perfect masks:</b> every visible person's exact mask, but anonymous. A memory tracker is prompted once on Ped_01, then follows the nearest mask to its predicted position and re-acquires after losing it. This is generous to vision.</li>
<li><b>Tracker, realistic masks:</b> the same tracker, but people closer than 0.55 m merge into one mask and each person is missed 10% of the time. Both are the standard failure modes of instance segmentation.</li>
<li><b>Concept mask only:</b> slot A holds every person, which is what a class-level "person" mask gives you.</li>
</ul>
<figure class="hero-fig"><div style="max-width:760px">{"".join(o)}</div><figcaption>Surprise AUC on Ped_01's impossible futures, by where the slots came from; the dashed line is chance. Mean over {nseeds} seeds (the test scenes are fixed, so identity accuracy does not vary by seed). "Crowded": a bystander within 1 m of Ped_01. "Occluded": Ped_01 was hidden in the last 1.5 s.</figcaption></figure>
<div class="scroll"><table class="wide"><tr><th>Slots from</th><th>Identity accuracy</th><th>VoE AUC, all</th><th>VoE, crowded</th><th>VoE, occluded</th><th>Risk AUC @100</th><th>Risk AUC @1500</th><th>Risk @1500, crowded</th></tr>
{"".join(rows)}</table></div>
<div class="grid2">
<div><h3>What it says</h3><p>A tracker with perfect masks keeps identity {E("tracker", lambda p: p["id_acc_test"])} of the time, and the JEPA loses little: surprise AUC {E("tracker", lambda p: p["voe"]["all"]["auc"])} against {E("exact", lambda p: p["voe"]["all"]["auc"])}. With realistic masks, identity drops to {E("tracker_real", lambda p: p["id_acc_test"])} ({E("tracker_real", lambda p: p["id_acc_crowded"])} in crowds). Surprise then falls to {E("tracker_real", lambda p: p["voe"]["all"]["auc"])}, near chance, because a swap looks exactly like a teleport. A concept mask alone scores {E("concept", lambda p: p["voe"]["all"]["auc"])}. Risk prediction is more forgiving, since the model can still see everyone: {E("tracker_real", lambda p: p["risk"]["1500"]["all"]["auc"])} and {E("concept", lambda p: p["risk"]["1500"]["all"]["auc"])} against {E("exact", lambda p: p["risk"]["1500"]["all"]["auc"])}.</p></div>
<div><h3>What to press</h3><p>X3D's advantage is not "identity" in general. Good masks plus tracking recover most of it. The advantage is <b>exact identity exactly where perception breaks</b>: touching look-alikes, missed detections and re-entry after occlusion. Those are also where an agent's mistakes matter. Any test of whether a model understands individual people in a crowd needs ground truth that perception can't supply, and a scene graph supplies it. The perfect-mask arm is also the target to beat: it says what a vision stack must reach before it no longer needs the scene graph.</p></div>
</div>
<div class="x"><h4>Limits</h4><ul><li>The tracker is a simple motion-memory tracker over simulated masks, not SAM 2 or SAM 3 run on pixels; the realistic-mask rates (0.55 m merge, 10% miss) are assumptions, not measurements.</li><li>Top-down 2D, one occluder, small crowds. The next step is SAM 2/3 on x3d.wgpu renders of the same scene, where both the masks and the identity are estimated for real.</li></ul></div>
</div></section>"""
    return sec, '<a href="#identity">Exact vs estimated identity</a>'
es_sec, es_nav = es_section()
ctx["es_section"], ctx["es_nav"] = es_sec, es_nav

# ---------------------------------------------------------------- other model families, measured bench, closed loop
import glob
HERE_C = os.path.dirname(sys.argv[1])
def A(href, txt): return f'<a href="{href}">{txt}</a>'
AX = lambda i, t: A(f"https://arxiv.org/abs/{i}", t)
FAMILIES = [
 ("Video and interactive world models",
  f'{A("https://deepmind.google/discover/blog/genie-3-a-new-frontier-for-world-models/", "Genie 3")}, {AX("2402.15391", "Genie")}, {AX("2501.03575", "Cosmos")}, Sora-class',
  "A spatiotemporal tokenizer (VAE or VQ) turns video into latent tokens; a large transformer predicts the next tokens, autoregressively or by diffusion. Genie infers a small codebook of latent actions from unlabelled video; Cosmos conditions on text or robot actions.",
  "Generative: reconstruct pixels or tokens.",
  "Exact actions instead of inferred ones. And the grader: run the same impossible-future suite on <em>generated</em> clips, scored against the scene graph, so a generator that teleports or loses a person behind a car is caught by a named law.",
  "measured", "the generative arm below (same encoder, pixel decoder)"),
 ("Model-based RL",
  f'{AX("2301.04104", "DreamerV3")}, {AX("2310.16828", "TD-MPC2")}, {AX("1911.08265", "MuZero")}',
  "DreamerV3: a recurrent state-space model (GRU plus a categorical stochastic latent) trained by reconstruction and KL, with an actor-critic trained inside imagined rollouts. TD-MPC2: a decoder-free latent dynamics model trained by latent consistency and TD learning, planned with MPPI. MuZero: a value-equivalent model searched with MCTS.",
  "Reconstruction (Dreamer), or latent consistency plus reward and value (TD-MPC2, MuZero).",
  "An X3D scene is an environment whose rewards are ROUTE events (contact, goal proximity) and whose reset is any saved state, so every decision has its exact counterfactual. TD-MPC2 is the JEPA's nearest cousin: a decoder-free latent model that plans.",
  "measured", "closed-loop planning below; Dreamer's objective is the generative arm"),
 ("Object-centric models",
  f'{AX("2006.15055", "Slot Attention")}, {AX("2111.12594", "SAVi")}, {AX("2209.14860", "DINOSAUR")}, C-JEPA',
  "Slot Attention binds image features to K slots by iterated attention with a softmax over slots (slots compete for pixels), updated by a GRU. SAVi carries slots through video from first-frame cues; DINOSAUR reconstructs DINO features instead of pixels, which makes it work on real images.",
  "Reconstruction through the slot bottleneck.",
  "DEF names give every pixel an exact instance and every slot an exact track, so identity is a metric, not a guess, and the oracle-slot upper bound is free.",
  "measured", "exact vs tracker identity arms (above)"),
 ("Self-supervised vision backbones",
  f'{AX("2304.07193", "DINOv2")}, {AX("2508.10104", "DINOv3")}, {AX("2111.06377", "MAE")}, {AX("2103.00020", "CLIP")}, {AX("2303.15343", "SigLIP")}',
  "Vision transformers trained by self-distillation against an EMA teacher (DINO), by masked-patch reconstruction (MAE), or by image-text contrast (CLIP's softmax InfoNCE, SigLIP's pairwise sigmoid).",
  "Distillation, reconstruction or contrast.",
  "These are the frozen encoders JEPA world models sit on (DINO-WM uses DINOv2 patches). X3D supplies probe targets the backbone was never told: depth, identity, occlusion, intent, on paired renders that differ in one field.",
  "measured", f'the contrastive arm below (InfoNCE, as in {AX("1807.03748", "CPC")})'),
 ("Vision-language-action models",
  f'{AX("2307.15818", "RT-2")}, {AX("2406.09246", "OpenVLA")}, {AX("2410.24164", "π0")}, {AX("2503.14734", "GR00T N1")}',
  "A pretrained vision-language model (SigLIP or DINOv2 features into an LLM) that outputs actions: as discrete tokens (RT-2; OpenVLA on Llama 2 7B), through a flow-matching action expert (π0), or through a diffusion-transformer action head under a slower VLM planner (GR00T N1).",
  "Imitation of demonstrations, after web-scale VLM pretraining.",
  "Exact grounding: \"stop for the person in red\" resolves to one DEF name, so instruction-following has a ground-truth answer. Scenes become an evaluation harness with exact success predicates; HAnim gives humanoid motion. A JEPA can score a VLA's proposed actions before they run.",
  "bridge", "not run here"),
 ("3D scene representation and reconstruction",
  f'{AX("2003.08934", "NeRF")}, {AX("2308.04079", "3D Gaussian Splatting")}, {AX("2312.14132", "DUSt3R")}, {AX("2503.11651", "VGGT")}',
  "NeRF: an MLP queried along rays and volume-rendered. 3DGS: explicit anisotropic Gaussians, rasterised differentiably. DUSt3R and VGGT: feed-forward transformers that predict point maps, depth and camera poses straight from images.",
  "Photometric reconstruction, or supervised 3D regression.",
  "X3D renders come with exact cameras, depth and geometry, so they are a reconstruction benchmark with no estimation error in the reference. The reverse direction, image to point set or mesh to X3D, turns a capture into an editable, diffable scene.",
  "bridge", "next: score VGGT depth and pose on x3d.wgpu renders"),
 ("Learned physics simulators",
  f'{AX("2002.09405", "GNS")}, {AX("2010.03409", "MeshGraphNets")}, {AX("2010.08895", "Fourier Neural Operator")}',
  "Encode-process-decode message-passing networks over particles or mesh nodes that predict accelerations (GNS, MeshGraphNets); neural operators that learn PDE solution maps with spectral convolutions (FNO).",
  "Supervised next-state regression.",
  "The scene graph is already a graph, and x3d.wgpu's fixed 1/60 s Rapier steps give exact trajectories to regress. The Lean laws become rollout tests the learned simulator must not break.",
  "bridge", "not run here"),
 ("Differentiable rendering",
  f'{A("https://www.mitsuba-renderer.org/", "Mitsuba 3")}, {AX("2011.03277", "nvdiffrast")}',
  "Rasterisers and path tracers that return gradients of the image with respect to geometry, materials, lights and camera (Mitsuba 3 on Dr.Jit; nvdiffrast's modular rasterisation primitives).",
  "Gradient descent on an image loss (inverse graphics).",
  "Analysis by synthesis: fit X3D field values (a Transform, a Material) to a photograph, closing the loop from pixels back to the scene graph. x3d.wgpu's path tracer is the reference image.",
  "bridge", "not run here"),
]
MF_NAMES = [("jepa", "JEPA (embedding prediction)", "var(--red)"), ("generative", "Generative (pixel reconstruction)", "var(--amber)"),
            ("contrastive", "Contrastive (InfoNCE)", "var(--slate)"), ("direct", "Direct supervision (no world model)", "var(--mute)")]
CL_NAMES = [("continue", "Always continue"), ("reactive", "Reactive rule (stop if a visible person is close ahead)"),
            ("direct", "MPC, risk from direct supervision"), ("jepa", "MPC, risk from frozen JEPA + probe"), ("oracle", "MPC, risk from the exact counterfactual branches")]

def mf_load():
    P_ = sorted(glob.glob(os.path.join(HERE_C, "parts_mf", "mf_*.json")))
    return [json.load(open(p)) for p in P_]

def ablation_html():
    ap_ = os.path.join(HERE_C, "ablations_results.json")
    if not os.path.exists(ap_): return ""
    Ab = json.load(open(ap_))["variants"]
    base = next(r for r in runs if r["seed"] == 0 and r["director"] == "directed")
    rows_ = [("VICReg variance + covariance (the PoC's default)", base)] + [(n, Ab[k]) for k, n in (("sigreg", "SIGReg (LeJEPA / LeWorldModel)"), ("idm", "VICReg + inverse dynamics (EB-JEPA)"), ("sigreg_idm", "SIGReg + inverse dynamics")) if k in Ab]
    bs = [n for n in (90, 300, 2000)]
    tr = "".join(f"<tr><td>{n}</td><td>{f(r['voe']['all']['auc'])}</td><td>{f(r['voe']['teleport']['auc'])}</td><td>{f(r['voe']['vanish']['auc'])}</td><td>{f(r['voe']['time_reversal']['auc'])}</td><td>{f(r['diag']['pred_err']/r['diag']['persistence_err'])}</td><td>{f(r['diag']['effective_rank'],1)}</td>"
                 + "".join(f"<td>{f(r['curves']['jepa_probe'][str(b)]['test_uniform']['auc'])}</td>" for b in bs) + "</tr>" for n, r in rows_)
    return f"""
<h3 id="ablations">Anti-collapse variants from current JEPA code</h3>
<p>The same JEPA, seed 0, directed scenes, full scale, with the regularisers current JEPA code uses swapped in or added. One seed, so read differences under about 0.05 as noise. Inverse dynamics adds nothing here, because the action is already easy to read from this latent (shuffling it raises the error a lot); it matters on real robot video, where H-JEPA needed it. SIGReg at full scale runs about 3× slower on CPU and is the ablation cell of notebook 01 on a GPU.</p>
<div class="scroll"><table class="wide"><tr><th>Variant</th><th>VoE all</th><th>teleport</th><th>vanish</th><th>clock</th><th>error ÷ persistence</th><th>effective rank</th><th>risk @90</th><th>risk @300</th><th>risk @2000</th></tr>{tr}</table></div>"""

def families_section():
    rows = []
    for fam, models, arch, obj, bridge, status, where in FAMILIES:
        pill = '<span class="pill p-done">measured here</span>' if status == "measured" else '<span class="pill p-now">bridge</span>'
        rows.append(f"<tr><td><b>{fam}</b><br><span class='small'>{models}</span></td><td>{arch}</td><td>{obj}</td><td>{bridge}</td><td>{pill}<br><span class='small'>{where}</span></td></tr>")
    mf = mf_load(); mf_html = ""
    if mf:
        g = lambda k, fn: ms([fn(p["families"][k]) for p in mf if k in p["families"]])
        trs = []
        for k, name, _ in MF_NAMES:
            if k == "direct":
                v = ["n/a"] * 4
            else:
                v = [pm(g(k, lambda r: r["voe"]["latent"]["all"])), pm(g(k, lambda r: r["voe"]["latent"]["teleport"])), pm(g(k, lambda r: r["voe"]["latent"]["vanish"])),
                     pm(g(k, lambda r: r["voe"]["latent"]["time_reversal"]))]
            rk = [pm(g(k, lambda r, n=n: r["risk"][str(n)]["uniform"]["auc"])) for n in (90, 300, 2000)]
            ts = "–" if k == "direct" else f'{g(k, lambda r: r["train_s"])[0]/60:.1f} min'
            trs.append(f"<tr><td>{name}</td><td>{ts}</td>" + "".join(f"<td>{x}</td>" for x in v + rk) + "</tr>")
        pix = g("generative", lambda r: r["voe"]["pixel"]["all"]) if any("pixel" in p["families"].get("generative", {}).get("voe", {}) for p in mf) else (float("nan"), 0)
        # chart: VoE (latent) and risk @90 per family
        groups = [("surprise AUC, all impossible futures", lambda r: r["voe"]["latent"]["all"], True), ("risk AUC, 90 labels", lambda r: r["risk"]["90"]["uniform"]["auc"], False), ("risk AUC, 2000 labels", lambda r: r["risk"]["2000"]["uniform"]["auc"], False)]
        W, Hh, L, B, T = 700, 290, 46, 52, 20; gw = (W - L - 10) / len(groups); bw = gw / (len(MF_NAMES) + 1)
        Y = lambda v: T + (1 - v) * (Hh - T - B)
        o = [f'<svg viewBox="0 0 {W} {Hh}" role="img" aria-label="JEPA vs generative vs contrastive vs direct on the Crossing">']
        for kk in range(6):
            vv = kk / 5; o.append(f'<line x1="{L}" x2="{W-10}" y1="{Y(vv):.1f}" y2="{Y(vv):.1f}" stroke="currentColor" stroke-opacity=".12"/><text x="{L-8}" y="{Y(vv)+4:.1f}" text-anchor="end" class="t2">{vv:.1f}</text>')
        o.append(f'<line x1="{L}" x2="{W-10}" y1="{Y(.5):.1f}" y2="{Y(.5):.1f}" stroke="currentColor" stroke-dasharray="4 4" stroke-opacity=".6"/>')
        for i, (lab, fn, voe) in enumerate(groups):
            gx = L + i * gw + bw / 2
            for j, (k, name, col) in enumerate(MF_NAMES):
                x = gx + j * bw
                if voe and k == "direct":
                    o.append(f'<text x="{x+bw*0.43:.1f}" y="{Y(0)-6:.1f}" text-anchor="middle" class="t2">n/a</text>'); continue
                m = g(k, fn)[0]
                o.append(f'<rect x="{x:.1f}" y="{Y(m):.1f}" width="{bw*0.86:.1f}" height="{Y(0)-Y(m):.1f}" fill="{col}"/><text x="{x+bw*0.43:.1f}" y="{Y(m)-5:.1f}" text-anchor="middle" class="t2">{m:.2f}</text>')
            o.append(f'<text x="{gx+len(MF_NAMES)*bw/2:.1f}" y="{Hh-B+18}" text-anchor="middle" class="t2">{lab}</text>')
        lx, ly = L, Hh - 16
        for k, name, col in MF_NAMES:
            short = name.split(" (")[0]
            o.append(f'<rect x="{lx}" y="{ly}" width="10" height="10" fill="{col}"/><text x="{lx+14}" y="{ly+9}" class="t2">{short}</text>'); lx += 14 + 6.6 * len(short) + 24
        o.append("</svg>")
        G = lambda k, fn: f(g(k, fn)[0])
        jv, gv, cv = (G(k, lambda r: r["voe"]["latent"]["all"]) for k in ("jepa", "generative", "contrastive"))
        speed = g("generative", lambda r: r["train_s"])[0] / g("jepa", lambda r: r["train_s"])[0]
        mf_html = f"""
<h3 id="bench">Four objectives, one X3D bench</h3>
<p><code>poc/crossing/model_families.py</code> holds everything fixed except the training objective: the same Crossing data, the same encoder and FiLM predictor, the same impossible-future clips and the same risk probes. The generative arm adds a ConvTranspose decoder and trains on predicted <em>pixels</em> of the future (the objective Dreamer and Cosmos use, at toy scale; it is not those models). The contrastive arm trains the predicted embedding to pick its true future out of the batch (InfoNCE, τ = 0.1, as in CPC). Direct supervision has no world model at all. {len(mf)} seeds, {mf[0]["n"]} training groups, {mf[0]["ep"]} epochs, CPU.</p>
<figure class="hero-fig"><div style="max-width:760px">{"".join(o)}</div><figcaption>Mean over {len(mf)} seeds. Surprise is measured in each model's own embedding; the risk probes are trained on the frozen embedding and tested on uniform-director scenes. The dashed line is chance.</figcaption></figure>
<div class="scroll"><table class="wide"><tr><th>Objective</th><th>train time</th><th>VoE all</th><th>teleport</th><th>vanish</th><th>clock backwards</th><th>risk @90</th><th>risk @300</th><th>risk @2000</th></tr>
{"".join(trs)}</table></div>
<div class="grid2">
<div><h3>What it says</h3><p>The JEPA's embedding catches impossible futures best ({jv}). The generative model's embedding scores {gv}, even though its <em>pixel</em> error does catch them ({f(pix[0])}): a model trained to paint the future keeps the person in its pixels but not in its summary of the scene, and it trained about {speed:.0f}× slower. The contrastive embedding scores {cv} and gives the weakest risk probe at 90 labels ({G("contrastive", lambda r: r["risk"]["90"]["uniform"]["auc"])} against the JEPA's {G("jepa", lambda r: r["risk"]["90"]["uniform"]["auc"])}). The likely reason: walls and agent position already tell one future from the others in a batch, so InfoNCE never needs the pedestrian. By 2,000 labels every arm converges, as in the main PoC.</p></div>
<div><h3>Why it matters for X3D</h3><p>None of this needed a new dataset. Changing one line of the objective and rerunning the same scene-graph-graded suite is a fair comparison of model families, because the X3D file pins the world, the labels and the laws. That is the pitch to any lab with a world model: bring your objective, and the scene grades it on the same impossible futures.</p></div>
</div>"""
    cl_html = ""
    clp = os.path.join(HERE_C, "closed_loop_results.json")
    if os.path.exists(clp):
        C = json.load(open(clp)); pol = C["policies"]; cfg = C["config"]
        trs = "".join(f"<tr><td>{name}</td><td>{pol[k]['contact_rate']:.1%}</td><td>{pol[k]['near_miss_rate']:.1%}</td><td>{pol[k]['by_attention']['inattentive']['contact_rate']:.1%}</td><td>{pol[k]['completion']:.1%}</td><td>{pol[k]['time_to_goal']:.2f} s</td></tr>" for k, name in CL_NAMES)
        cut = 1 - pol["jepa"]["contact_rate"] / pol["continue"]["contact_rate"]
        cl_html = f"""
<h3 id="closedloop">Closed loop: the JEPA drives</h3>
<p><code>poc/crossing/closed_loop.py</code> puts the world model in charge. Every 0.15 s the agent looks at its last two frames, predicts the outcome of continue / slow / stop, scores each with <code>progress − λ·risk</code>, takes one step and replans (model-predictive control, as in PLDM, DINO-WM and EB-JEPA's planners, with three actions enumerated instead of sampled by CEM or MPPI). λ is chosen per model on 50 separate validation episodes. {cfg['episodes']} test episodes on the uniform director, {cfg['labels']} risk labels for both learned models, contact = bodies touching.</p>
<div class="scroll"><table class="wide"><tr><th>Policy</th><th>contact</th><th>near miss</th><th>contact, inattentive pedestrian</th><th>reached goal</th><th>time to goal</th></tr>{trs}</table></div>
<div class="x"><h4>Read honestly</h4><ul>
<li>The JEPA planner cuts contacts by {cut:.0%} against walking blindly ({pol['jepa']['contact_rate']:.1%} vs {pol['continue']['contact_rate']:.1%}) and costs almost nothing in time. The direct model, with the same {cfg['labels']} labels, never learned to slow down in closed loop: its planner is identical to "continue".</li>
<li>It is still well behind the exact-branch oracle ({pol['oracle']['contact_rate']:.1%}) and behind a hand-written reactive rule ({pol['reactive']['contact_rate']:.1%}), which pays for safety with {1-pol['reactive']['completion']:.1%} missed goals and a slower walk. A 0.9 s look-ahead cannot see every crossing coming, so even the oracle has contacts.</li>
<li>One seed, one label budget. The notebook <code>03_closed_loop_planning</code> reruns it on a GPU with more data; the gap to the oracle is the number to shrink.</li></ul></div>"""
    built = f"""
<h3 id="builton">Code this builds on</h3>
<table><tr><th>Repository</th><th>Licence</th><th>What was used</th></tr>
<tr><td>{A("https://github.com/facebookresearch/eb_jepa", "facebookresearch/eb_jepa")}</td><td>Apache-2.0</td><td>The inverse-dynamics regulariser (<code>IDM_W</code>) and the MPC planning pattern; its CEM and MPPI planners are the drop-in for larger action spaces.</td></tr>
<tr><td>{A("https://github.com/lucas-maes/le-wm", "lucas-maes/le-wm")} and <code>hagopjay/jepa</code> (keon/jepa)</td><td>MIT</td><td>SIGReg, the single-statistic anti-collapse term (<code>X3DJ_REG=sigreg</code>), adapted with attribution.</td></tr>
<tr><td>{A("https://github.com/kevinghst/H-JEPA", "kevinghst/H-JEPA")}</td><td>MIT</td><td>The diagnosis this PoC reproduced (background kept, moving agent lost) and the inverse-dynamics remedy.</td></tr>
<tr><td>{A("https://github.com/facebookresearch/vjepa2", "facebookresearch/vjepa2")}</td><td>MIT</td><td>The action-conditioned predictor design (V-JEPA 2-AC) and its CEM planning on energy; the target for the x3d.wgpu-rendered version.</td></tr>
<tr><td>{A("https://github.com/facebookresearch/jepa-wms", "facebookresearch/jepa-wms")}</td><td>CC-BY-NC</td><td>Cited only, not copied: non-commercial licence.</td></tr></table>"""
    sec = f"""<section id="families"><div class="wrap">
<h2>Beyond JEPA: the other model families, and where each meets X3D</h2>
<p class="dek">JEPA is one of eight families of models that try to understand or act in the physical world. <b>Every one of them is short of the same three things: exact actions, exact identity and a test that can't be gamed. A scene graph supplies all three.</b> Four of the families are measured on the same X3D bench below; the other four are bridges, with the first experiment named.</p>
<div class="scroll"><table class="wide fam"><tr><th>Family</th><th>Architecture, technically</th><th>Trained by</th><th>What X3D gives it</th><th>Status</th></tr>
{"".join(rows)}</table></div>
{mf_html}{cl_html}{ablation_html()}{built}
</div></section>"""
    return sec, '<a href="#families">Other model families</a>'
fam_sec, fam_nav = families_section()
ctx["fam_section"], ctx["fam_nav"] = fam_sec, fam_nav
tpl = open(sys.argv[4] if len(sys.argv) > 4 else __file__.replace("build_report.py", "report_template.html")).read()
for k, v in ctx.items(): tpl = tpl.replace("{{" + k + "}}", str(v))
assert "{{" not in tpl, tpl[tpl.index("{{"):tpl.index("{{") + 40]
open(OUT, "w").write(tpl); print("wrote", OUT)
