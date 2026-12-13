"""estimated_slots.py: exact X3D identity vs identity estimated from pixels.

Question: the Crossing PoC used exact object identity from the scene graph. Vision models now estimate
identity from video (SAM 2/3 masks and tracks, VideoSAUR slots). How much does a JEPA lose when its object
slots are estimated instead of exact, and where?

World: the Crossing scene plus 0-3 look-alike bystanders walking along the corridor. Only the crossing
pedestrian Ped_01 can reach the agent's path; bystanders look the same except for the way they face.

Three ways to fill the JEPA's object slots (static scene / slot A / slot B), same network, same data:
  exact    A = Ped_01, B = the bystanders. Identity from the X3D DEF names.
  tracker  SAM-style: a perfect per-frame instance segmenter (every visible person's exact mask, but no
           identity) plus a memory tracker prompted once on Ped_01 when it is first seen, which then follows
           the nearest mask to its predicted position and re-acquires after losing it. A = tracked person,
           B = everyone else. This is generous to vision: the masks are perfect; only identity can fail.
  concept  SAM-3-style concept mask "person": A = every visible person, B empty. No instance identity.

Measured, overall and on three subsets (crowded: a bystander within 1 m of Ped_01; occluded: Ped_01 was
hidden in the last 1.5 s; clear: neither): risk AUC of a probe on the frozen JEPA, and violation-of-
expectation AUC on Ped_01 (teleport, vanish, time reversal). Plus the tracker's identity accuracy.

usage: python3 -I estimated_slots.py --mode exact|tracker|concept [--seed 0]   (then --merge)
"""
import argparse, copy, json, math, os, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import x3d_jepa_poc as P

DT, H, GAP, NA, SPEEDS, NEAR = P.DT, P.H, P.GAP, P.NA, P.SPEEDS, P.NEAR
G = P.G
CROWD_R, OCC_LOOKBACK = 1.0, 10
REAL, MERGE_R, MISS = False, 0.55, 0.10     # set by --mode tracker_real

class Person:
    __slots__ = ("x", "z", "vx", "vz", "fx", "fz")

class Tracker:
    """Memory tracker over anonymous perfect masks (positions). Prompted once on the target."""
    def __init__(s): s.on, s.pos, s.vel, s.lost, s.eid = False, None, np.zeros(2), 0, None
    def update(s, dets, target_visible_pos=None):
        # dets: list of (entity_id, x, z) for visible people, ids hidden from the logic below
        if not s.on:
            if target_visible_pos is not None:          # the prompt: a click on Ped_01 the first time it is seen
                s.on, s.pos, s.lost = True, np.array(target_visible_pos, float), 0
                d = [np.hypot(x - s.pos[0], z - s.pos[1]) for _, x, z in dets]; s.eid = dets[int(np.argmin(d))][0]
            return
        pred = s.pos + s.vel * DT
        if not dets: s.lost += 1; s.pos = pred; s.eid = None; return
        d = np.array([np.hypot(x - pred[0], z - pred[1]) for _, x, z in dets]); j = int(np.argmin(d))
        gate = 0.5 if s.lost == 0 else min(2.0, 0.5 + 0.4 * s.lost)
        if d[j] <= gate:
            new = np.array(dets[j][1:], float)
            if s.lost == 0: s.vel = 0.5 * s.vel + 0.5 * (new - s.pos) / DT
            s.pos, s.lost, s.eid = new, 0, dets[j][0]
        else:
            s.lost += 1; s.pos = pred; s.eid = None

class World2(P.World):
    def __init__(s, scene, rng, directed):
        super().__init__(scene, rng, directed)
        s.by = []; s.rng_by = np.random.default_rng(int(rng.integers(1 << 30))); s.rng_det = np.random.default_rng(int(rng.integers(1 << 30)))
        for _ in range(int(rng.integers(0, 5))):       # people milling at the crossing, on both kerbs
            q = Person(); side = 1.0 if rng.random() < .5 else -1.0
            q.x = side * rng.uniform(0.9, 2.8); q.z = s.lane + rng.uniform(-1.2, 1.2)
            sp, th = rng.uniform(0.4, 0.9), rng.uniform(0, 2 * math.pi)
            q.vx, q.vz = sp * math.cos(th), sp * math.sin(th); q.fx, q.fz = math.cos(th), math.sin(th); s.by.append(q)
        s.trk = Tracker(); s.hidden_hist = []
        s._track()

    def step(s, v, track=True):
        super().step(v)
        for q in s.by:
            if s.rng_by.random() < 0.08:              # turn now and then
                sp = math.hypot(q.vx, q.vz); th = s.rng_by.uniform(0, 2 * math.pi)
                q.vx, q.vz = sp * math.cos(th), sp * math.sin(th)
            q.x += q.vx * DT; q.z += q.vz * DT
            side = 1.0 if q.x > 0 else -1.0
            if abs(q.x) < 0.9 or abs(q.x) > 2.8: q.vx = -q.vx; q.x = side * min(max(abs(q.x), 0.9), 2.8)
            if abs(q.z - s.lane) > 1.2: q.vz = -q.vz; q.z = s.lane + math.copysign(1.2, q.z - s.lane)
            n = math.hypot(q.vx, q.vz) + 1e-9; q.fx, q.fz = q.vx / n, q.vz / n
        if track: s._track()

    def vis_pt(s, x, z): return not any(P.seg_hits_box(s.ax, s.az, x, z, b) for b in s.occ)

    def people(s):
        """(id, x, z, fx, fz) of every visible person; id 0 is Ped_01."""
        out = []
        if s.visible():
            if s.attentive:
                fx, fz = s.ax - s.px, s.az - s.pz; n = math.hypot(fx, fz) + 1e-6; fx, fz = fx / n, fz / n
            else: fx, fz = -s.side, 0.0
            out.append((0, s.px, s.pz, fx, fz))
        for i, b in enumerate(s.by):
            if s.vis_pt(b.x, b.z): out.append((i + 1, b.x, b.z, b.fx, b.fz))
        return out

    def detections(s):
        """What a segmenter returns: blobs of visible people. With REAL masks, people closer than MERGE_R
        merge into one blob (look-alikes touching) and each person is missed with probability MISS."""
        ppl = s.people()
        if REAL:
            ppl = [p for p in ppl if s.rng_det.random() >= MISS]
        blobs = []
        for p in ppl:
            hit = next((b for b in blobs if REAL and any(math.hypot(p[1] - q[1], p[2] - q[2]) < MERGE_R for q in b)), None)
            if hit is not None: hit.append(p)
            else: blobs.append([p])
        return [(min(q[0] for q in b), [q[0] for q in b], float(np.mean([q[1] for q in b])), float(np.mean([q[2] for q in b])), b) for b in blobs]

    def _track(s):
        s.dets = s.detections(); s.hidden_hist.append(not s.visible())
        tv = next(((cx, cz) for bid, mem, cx, cz, _ in s.dets if 0 in mem), None)
        s.trk.update([(bid, cx, cz) for bid, mem, cx, cz, _ in s.dets], tv)

    def id_ok(s):
        """Slot A holds Ped_01 and nobody else."""
        return any(bid == s.trk.eid and mem == [0] for bid, mem, *_ in s.dets)

    def crowded(s):
        return any(math.hypot(b.x - s.px, b.z - s.pz) < CROWD_R for b in s.by)

    def render_mode(s, mode):
        o = np.zeros((5, G, G), np.float32)
        xs = (np.arange(G) + .5) * P.CELL_X - P.WIN_X + s.ax; zs = (np.arange(G) + .5) * P.CELL_Z + P.WIN_Z0 + s.az
        X, Z = np.meshgrid(xs, zs)
        for _, x0, x1, z0, z1 in s.boxes: o[0][(X >= x0) & (X <= x1) & (Z >= z0) & (Z <= z1)] = 1.0
        if mode.startswith("tracker"):
            items = [(1 if bid == s.trk.eid else 3, q) for bid, mem, cx, cz, b in s.dets for q in b]
        else:
            items = [((1 if q[0] == 0 else 3) if mode == "exact" else 1, q) for q in s.people()]
        for slot, (i, x, z, fx, fz) in items:
            o[slot][(X - x) ** 2 + (Z - z) ** 2 <= P.PED_R ** 2] = 1.0
            o[slot + 1][(X - x - .35 * fx) ** 2 + (Z - z - .35 * fz) ** 2 <= .14 ** 2] = 1.0
        return o

def branch2(w, act, mode, violate=None, w0=None):
    b = copy.deepcopy(w); dmin = 99.0; z0 = b.az; prev = None
    for k in range(H):
        b.step(SPEEDS[act], track=False)
        if violate: violate(b, w0, k)
        b._track()
        dmin = min(dmin, b.dist())
        if k == H - GAP - 1: prev = b.render_mode(mode)
    return np.concatenate([prev, b.render_mode(mode)]), float(dmin < NEAR), (b.az - z0) / (SPEEDS[0] * H * DT), b

def make_groups2(scene, n, seed, mode, directed=True):
    rng = np.random.default_rng(seed); groups = []
    while len(groups) < n:
        w = World2(scene, rng, directed); t_dec = rng.uniform(0.6, 4.2)
        frames = [w.render_mode(mode)] * GAP
        while w.t < t_dec - 1e-9:
            w.step(SPEEDS[0] if rng.random() < .8 else SPEEDS[1]); frames.append(w.render_mode(mode))
        if w.az > w.lane + 0.5: continue
        g = {"hist": np.concatenate([frames[-1 - GAP], frames[-1]]), "fut": [], "risk": [], "prog": [],
             "crowded": w.crowded(), "occluded": any(w.hidden_hist[-OCC_LOOKBACK:]), "vis": w.visible(),
             "id_ok": w.id_ok() if w.visible() else None, "ped_active": w.ped_moving()}
        for a in range(NA):
            fut, r, p, b = branch2(w, a, mode)
            g["fut"].append(fut); g["risk"].append(r); g["prog"].append(p)
            g["crowded"] = g["crowded"] or b.crowded()
        g["contrastive"] = len(set(g["risk"])) > 1
        groups.append(g)
    return groups

def voe2(scene, n, seed, mode):
    rng = np.random.default_rng(seed); out = []; kinds = ["teleport", "vanish", "time_reversal"]
    while len(out) < n:
        w = World2(scene, rng, True); t_dec = rng.uniform(1.0, 3.5)
        frames = [w.render_mode(mode)] * GAP
        while w.t < t_dec: w.step(SPEEDS[0]); frames.append(w.render_mode(mode))
        if not (w.visible() and w.ped_moving() and abs(w.px) < 2.8 and w.az < w.lane): continue
        fut, _, _, b = branch2(w, 0, mode)
        if abs(b.px - w.px) < 0.6 or not b.visible(): continue
        k = kinds[len(out) % 3]
        if k == "teleport":            # continuity: one 1.6 m jump along the lane, then normal motion
            sh = 1.6 * (1 if b.px < 0 else -1)
            def vio(x, w0, i, sh=sh):
                if i == 0: x.px += sh
        elif k == "vanish":            # permanence: gone from the first step
            def vio(x, w0, i):
                if i == 0: x.px = 50.0
        else:                          # X3D.Time.elapsed_mono broken: every step's motion is reversed
            st = {"last": w.px}
            def vio(x, w0, i, st=st):
                d = x.px - st["last"]; x.px = st["last"] - d; st["last"] = x.px
        bad, _, _, _ = branch2(w, 0, mode, vio, w)
        out.append({"hist": np.concatenate([frames[-1 - GAP], frames[-1]]), "ok": fut, "bad": bad, "kind": k,
                    "crowded": w.crowded() or b.crowded(), "occluded": any(w.hidden_hist[-OCC_LOOKBACK:])})
    return out

# ---- model: 3 slots (static / A / B), 16 channels each ----
SL = {"static": [0, 5], "A": [1, 2, 6, 7], "B": [3, 4, 8, 9]}
class Enc3(nn.Module):
    def __init__(s):
        super().__init__(); s.e = nn.ModuleDict({k: P.conv_stack(len(v), P.C // 3) for k, v in SL.items()})
    def forward(s, x): return torch.cat([s.e[k](x[:, v]) for k, v in SL.items()], 1)
def anti3(z):
    c = P.C // 3; return sum(P.vicreg_var(z[:, i * c:(i + 1) * c]) for i in range(3))

def subset_auc(y, p, mask):
    y, p = np.asarray(y)[mask], np.asarray(p)[mask]; return P.auc(y, p), int(mask.sum())

@torch.no_grad()
def risk_eval(model, groups):
    enc, pred, head = model; Hs, _, As, Rs = P.flat(groups)
    p = torch.sigmoid(head(pred(enc(Hs.to(P.DEV)), As.to(P.DEV)))).cpu().numpy(); r = Rs.numpy()
    rep = lambda key: np.repeat(np.array([bool(g[key]) for g in groups]), NA)
    cr, oc = rep("crowded"), rep("occluded"); clear = ~cr & ~oc
    out = {"all": subset_auc(r, p, np.ones_like(cr)), "crowded": subset_auc(r, p, cr), "occluded": subset_auc(r, p, oc), "clear": subset_auc(r, p, clear)}
    return {k: {"auc": v[0], "n": v[1]} for k, v in out.items()}

@torch.no_grad()
def voe_eval2(enc, pred, clips):
    c = P.C // 3; sl = slice(c, 2 * c)
    h = torch.tensor(np.stack([x["hist"] for x in clips])).to(P.DEV); zp = pred(enc(h), torch.zeros(len(clips), dtype=torch.long, device=P.DEV))
    sur = lambda f: (zp - enc(torch.tensor(np.stack([x[f] for x in clips])).to(P.DEV)))[:, sl].abs().mean(1).amax((1, 2)).cpu().numpy()
    so, sb = sur("ok"), sur("bad"); kinds = np.array([x["kind"] for x in clips])
    cr = np.array([x["crowded"] for x in clips]); oc = np.array([x["occluded"] for x in clips])
    res = {}
    for name, m in (("all", np.ones(len(clips), bool)), ("crowded", cr), ("occluded", oc), ("clear", ~cr & ~oc),
                    ("teleport", kinds == "teleport"), ("vanish", kinds == "vanish"), ("time_reversal", kinds == "time_reversal")):
        res[name] = {"auc": P.auc([0] * int(m.sum()) + [1] * int(m.sum()), np.concatenate([so[m], sb[m]])), "n": int(m.sum())}
    return res

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--mode", default="exact"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=1500); ap.add_argument("--ep", type=int, default=16); ap.add_argument("--merge", nargs="*")
    A = ap.parse_args()
    if A.merge is not None:
        R = {"parts": [json.load(open(p)) for p in A.merge]}
        json.dump(R, open(os.path.join(HERE, "estimated_slots_results.json"), "w"), indent=1); print("merged", len(R["parts"])); return
    global REAL
    REAL = A.mode == "tracker_real"
    t0 = time.time(); torch.manual_seed(A.seed)
    P.C = 48; P.Enc = Enc3; P.anti_collapse = anti3; P.SLOTS = True
    scene = P.load_x3d(os.path.join(HERE, "crossing.x3d"))
    tr = make_groups2(scene, A.n, 100 + A.seed, A.mode); te = make_groups2(scene, 500, 9100, A.mode)
    clips = voe2(scene, 300, 4343, A.mode)
    vis = [g for g in te if g["vis"] and g["id_ok"] is not None]
    R = {"mode": A.mode, "seed": A.seed,
         "id_acc_test": float(np.mean([g["id_ok"] for g in vis])) if A.mode.startswith("tracker") else (1.0 if A.mode == "exact" else None),
         "id_acc_crowded": float(np.mean([g["id_ok"] for g in vis if g["crowded"]])) if A.mode.startswith("tracker") else None,
         "id_acc_occluded": float(np.mean([g["id_ok"] for g in vis if g["occluded"]])) if A.mode.startswith("tracker") else None,
         "frac": {"crowded": float(np.mean([g["crowded"] for g in te])), "occluded": float(np.mean([g["occluded"] for g in te]))}}
    enc, pred, _, log = P.train_jepa(tr, A.ep, A.seed)
    R["diag"] = P.latent_diagnostics(enc, pred, enc, te); R["voe"] = voe_eval2(enc, pred, clips)
    R["risk"] = {}
    for nl in (100, 400, 1500):
        m = P.train_head(tr, nl, A.seed + 17, frozen=(enc, pred), epochs=max(25, min(150, 9000 // nl)))
        R["risk"][nl] = risk_eval(m, te)
    R["elapsed_s"] = time.time() - t0
    os.makedirs(os.path.join(HERE, "parts_es"), exist_ok=True)
    out = os.path.join(HERE, "parts_es", f"es_{A.mode}_{A.seed}.json"); json.dump(R, open(out, "w"), indent=1, default=float)
    print(json.dumps({k: R[k] for k in ("mode", "id_acc_test", "id_acc_crowded", "id_acc_occluded", "frac")}),
          {k: round(v["auc"], 3) for k, v in R["voe"].items()}, {n: {k: round(v["auc"], 3) for k, v in r.items()} for n, r in R["risk"].items()}, f"{R['elapsed_s']:.0f}s")

if __name__ == "__main__":
    main()
