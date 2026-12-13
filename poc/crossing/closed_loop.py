"""closed_loop.py: let the JEPA drive. Model-predictive control through the Crossing.

Every step the agent looks at its last two observations, asks the world model what each action
(continue / slow / stop) leads to, scores it with progress - LAM * predicted risk, takes the best action
for one step, and replans (MPC, as in PLDM / DINO-WM / EB-JEPA planning, with the action space small
enough to enumerate instead of sampling it with CEM or MPPI).

Policies compared on the same fixed episodes (seeded, uniform director so nothing is cast for them):
  continue   always walk
  reactive   stop while a visible pedestrian is within 2.2 m ahead and 1.6 m laterally
  direct     same planner, risk from a same-architecture model trained only on labels
  jepa       same planner, risk from a probe on the frozen JEPA (same label budget)
  oracle     same planner, risk from the exact counterfactual branches (the simulator's truth)

Metrics: contact rate (centres closer than agent + pedestrian radius), near-miss rate (closer than NEAR),
completion within the time limit, and mean time to goal for completed episodes.

usage: python3 -I closed_loop.py [--episodes 200] [--labels 300] [--n 2000] [--ep 16] [--seed 0]
"""
import argparse, copy, json, math, os, sys, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import x3d_jepa_poc as P

CONTACT = P.AGENT_R + P.PED_R
T_MAX = 16.0

def obs(frames): return np.concatenate([frames[-1 - P.GAP], frames[-1]])

@torch.no_grad()
def model_risk(model, hist):
    enc, pred, head = model
    h = torch.tensor(np.repeat(hist[None], P.NA, 0)).to(P.DEV)
    a = torch.arange(P.NA, device=P.DEV)
    return torch.sigmoid(head(pred(enc(h), a))).cpu().numpy()

def oracle_risk(w):
    return np.array([P.branch(w, a)[1] for a in range(P.NA)])

def choose(risk, lam=P.LAM):
    prog = np.array(P.SPEEDS) / P.SPEEDS[0]
    return int(np.argmax(prog - lam * risk))

def reactive(w):
    if not w.visible(): return 0
    ahead, lat = w.pz - w.az, abs(w.px - w.ax)
    return 2 if (0 < ahead < 2.2 and lat < 1.6) else 0

def episode(scene, seed, policy, model=None, record=False, lam=P.LAM):
    rng = np.random.default_rng(seed); w = P.World(scene, rng, directed=False)
    frames = [w.render()] * (P.GAP + 1); dmin = 99.0; traj = []
    while w.t < T_MAX and w.az < w.goal:
        if policy == "continue": a = 0
        elif policy == "reactive": a = reactive(w)
        elif policy == "oracle": a = choose(oracle_risk(w))
        else: a = choose(model_risk(model, obs(frames)), lam)
        if record: traj.append({"t": round(w.t, 2), "ax": w.ax, "az": w.az, "px": w.px, "pz": w.pz, "a": a,
                                "vis": bool(w.visible()), "att": bool(w.attentive)})
        w.step(P.SPEEDS[a]); frames.append(w.render()); dmin = min(dmin, w.dist())
    done = w.az >= w.goal
    return {"contact": dmin < CONTACT, "near": dmin < P.NEAR, "done": bool(done), "t": w.t if done else None,
            "dmin": dmin, "attentive": bool(w.attentive), "traj": traj}

def summarize(rs):
    ts = [r["t"] for r in rs if r["t"] is not None]
    return {"contact_rate": float(np.mean([r["contact"] for r in rs])), "near_miss_rate": float(np.mean([r["near"] for r in rs])),
            "completion": float(np.mean([r["done"] for r in rs])), "time_to_goal": float(np.mean(ts)) if ts else None, "n": len(rs)}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--episodes", type=int, default=200); ap.add_argument("--labels", type=int, default=300)
    ap.add_argument("--n", type=int, default=2000); ap.add_argument("--ep", type=int, default=16); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(HERE, "closed_loop_results.json")); A = ap.parse_args()
    t0 = time.time(); scene = P.load_x3d(os.path.join(HERE, "crossing.x3d"))
    tr = P.make_groups(scene, A.n, 100 * A.seed + 1, True)
    enc, pred, _, _ = P.train_jepa(tr, A.ep, A.seed)
    models = {"jepa": P.train_head(tr, A.labels, A.seed + 17, frozen=(enc, pred), epochs=max(25, min(150, 9000 // A.labels))),
              "direct": P.train_head(tr, A.labels, A.seed + 17, frozen=None, epochs=max(25, min(150, 9000 // A.labels)))}
    seeds = [50000 + i for i in range(A.episodes)]
    R = {"config": vars(A) | {"device": str(P.DEV), "T_MAX": T_MAX, "contact": CONTACT}, "policies": {}, "examples": {}}
    # a learned risk is a calibrated probability on a rare event, so it needs a larger trade-off weight than the
    # oracle's 0/1 risk; pick it on held-out validation episodes, never on the test episodes
    val = [70000 + i for i in range(max(20, A.episodes // 4))]
    R["lam_sweep"] = {}
    for pol in ("direct", "jepa"):
        sw = {}
        for lam in (1.5, 3.0, 6.0, 12.0):
            r = summarize([episode(scene, s, pol, models[pol], lam=lam) for s in val])
            sw[lam] = r | {"score": r["completion"] - 3.0 * r["contact_rate"] - (r["time_to_goal"] or T_MAX) / T_MAX}
        R["lam_sweep"][pol] = sw; R.setdefault("lam", {})[pol] = max(sw, key=lambda k: sw[k]["score"])
    lam_of = lambda pol: R["lam"].get(pol, P.LAM)
    for pol in ("continue", "reactive", "direct", "jepa", "oracle"):
        rs = [episode(scene, s, pol, models.get(pol), lam=lam_of(pol)) for s in seeds]
        R["policies"][pol] = summarize(rs)
        R["policies"][pol]["by_attention"] = {k: summarize([r for r in rs if r["attentive"] == v]) for k, v in (("attentive", True), ("inattentive", False))}
        # keep a few trajectories where this policy and 'continue' differ, for the notebook's animation
        R["examples"][pol] = [episode(scene, s, pol, models.get(pol), record=True, lam=lam_of(pol))["traj"] for s in seeds[:6]]
        print(f"[{time.time()-t0:5.0f}s] {pol:9s} {json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in R['policies'][pol].items() if k != 'by_attention'})}", flush=True)
    R["elapsed_s"] = time.time() - t0
    json.dump(R, open(A.out, "w"), indent=1, default=float); print("wrote", A.out)

if __name__ == "__main__":
    main()
