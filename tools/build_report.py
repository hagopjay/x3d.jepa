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
tpl = open(sys.argv[4] if len(sys.argv) > 4 else __file__.replace("build_report.py", "report_template.html")).read()
for k, v in ctx.items(): tpl = tpl.replace("{{" + k + "}}", str(v))
assert "{{" not in tpl, tpl[tpl.index("{{"):tpl.index("{{") + 40]
open(OUT, "w").write(tpl); print("wrote", OUT)
