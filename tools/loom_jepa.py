"""Write loom nodes/edges for the JEPA experiments, joined to the Lean x3d-spec theorem nodes.
usage: python3 -I tools/loom_jepa.py poc/crossing/results.json lean/laws.json loom/jepa-graph.json"""
import json, sys
R, L = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
nodes, edges = {}, []
def node(i, **kw): nodes.setdefault(i, dict(kw))
node("Scene: crossing.x3d", kind="X3DScene", sha=R["scene_sha"])
node("Experiment: Crossing JEPA", kind="Experiment", seeds=len({r["seed"] for r in R["runs"]}))
edges.append(dict(src="Scene: crossing.x3d", rel="generates_data_for", dst="Experiment: Crossing JEPA"))
for k in ("teleport", "vanish", "time_reversal"):
    aucs = [r["voe"][k]["auc"] for r in R["runs"]]
    node(f"VoE: {k}", kind="EvalSuite", mean_auc=sum(aucs) / len(aucs))
    edges.append(dict(src="Experiment: Crossing JEPA", rel="evaluated_by", dst=f"VoE: {k}"))
for law in L["laws"]:
    lid = "Law: " + law["law"]; node(lid, kind="Law", status=law["status"])
    if law["voe"]: edges.append(dict(src=f"VoE: {law['voe']}", rel="violates", dst=lid))
    for t in ([law["lean"]] if isinstance(law["lean"], str) else law["lean"] or []):
        t = t.split(" ")[0]; node(t, kind="Theorem")
        edges.append(dict(src=lid, rel="formalized_by", dst=t))
json.dump(dict(nodes=[dict(id=k, **v) for k, v in nodes.items()], edges=edges), open(sys.argv[3], "w"), indent=1)
print(len(nodes), "nodes", len(edges), "edges")
