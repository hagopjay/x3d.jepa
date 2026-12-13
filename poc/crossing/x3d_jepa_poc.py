"""x3d_jepa_poc.py: an X3D-authored world as a JEPA data generator and test bench.

What it does, in order (CPU, a few minutes):
  1. Loads crossing.x3d through a strict-subset validator (the scene is the source of truth).
  2. Runs a 2D runtime: an agent walks a corridor; a pedestrian crosses, sometimes hidden
     behind Occluder_01; attentive pedestrians (visible cue: they face the agent) yield.
  3. Generates counterfactual branches: from one saved state, three actions
     (continue / slow / stop) are played for the same horizon. Labels are exact.
  4. Two "directors": uniform (random timing) and directed (timing cast near the conflict).
  5. Trains an action-conditioned JEPA (spatial latent, FiLM action, EMA target, VICReg
     variance) on UNLABELED futures, then a risk probe on few labels; compares with a
     direct supervised model of the same architecture at matched label budgets.
  6. Violation-of-expectation (VoE) suite: futures that break a runtime law, including
     TimeSensor elapsed-time monotonicity (proved in the Lean x3d-spec as
     X3D.Time.elapsed_mono). JEPA "surprise" should flag them.
  7. X3D mutation test: moving or deleting Occluder_01 in the X3D file must change the data.

Writes results.json next to this file. Usage: python3 -I x3d_jepa_poc.py [--quick] [--seeds 3]
"""
import argparse, copy, hashlib, json, math, os, sys, time, xml.etree.ElementTree as ET
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
torch.set_num_threads(int(os.environ.get("THREADS", "1")))
DEV = torch.device(os.environ.get("X3DJ_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu"))
BS = int(os.environ.get("X3DJ_BATCH", "128"))      # 512+ on an RTX 6000 / A100

# ---------------- constants ----------------
DT, H = 0.15, 6                     # horizon H steps = 0.9 s; labels use the same horizon
GAP = 3                             # an observation is two frames GAP steps apart, so motion is visible
SPEEDS = [1.0, 0.45, 0.0]           # continue, slow, stop (m/s)
NA = len(SPEEDS)
AGENT_R, PED_R, NEAR = 0.30, 0.25, 0.75
PED_DRAW = float(os.environ.get('PED_DRAW', '0.25'))   # drawn radius of the pedestrian
G = 32                               # observation grid
WIN_X, WIN_Z0, WIN_Z1 = 3.0, -0.6, 5.4   # agent-relative window (m)
CELL_X, CELL_Z = 2 * WIN_X / G, (WIN_Z1 - WIN_Z0) / G
LAM = 1.5                            # planner trade-off: progress - LAM * risk

# ---------------- 1. X3D loader (strict subset, fails loudly) ----------------
ALLOWED_TOP = {"Transform", "TimeSensor", "WorldInfo"}

def load_x3d(path):
    root = ET.parse(path).getroot()
    scene = root.find("Scene")
    if scene is None: raise ValueError("no <Scene>")
    boxes, anchors, clocks, defs = [], {}, {}, set()
    for el in scene:
        if el.tag not in ALLOWED_TOP:
            raise ValueError(f"unsupported node under Scene: {el.tag}")
        d = el.get("DEF")
        if d:
            if d in defs: raise ValueError(f"duplicate DEF {d}")   # X3D 4.4.3: DEF names are unique
            defs.add(d)
        if el.tag == "Transform":
            for bad in ("rotation", "scale", "center"):
                if el.get(bad) not in (None, "0 0 1 0", "1 1 1", "0 0 0"):
                    raise ValueError(f"{d}: {bad} is outside the supported subset")
            x, _, z = map(float, (el.get("translation") or "0 0 0").split())
            box = el.find("./Shape/Box")
            if box is not None:
                sx, _, sz = map(float, (box.get("size") or "2 2 2").split())
                boxes.append((d, x - sx / 2, x + sx / 2, z - sz / 2, z + sz / 2))
            else:
                anchors[d] = (x, z)
        elif el.tag == "TimeSensor":
            clocks[d] = float(el.get("cycleInterval") or 1.0)
    for need in ("Agent_Start", "Goal", "Ped_Lane"):
        if need not in anchors: raise ValueError(f"missing anchor {need}")
    sha = hashlib.sha256(open(path, "rb").read()).hexdigest()[:12]
    return {"boxes": boxes, "anchors": anchors, "clocks": clocks, "sha": sha}

def seg_hits_box(ax, az, bx, bz, b):
    _, x0, x1, z0, z1 = b; t0, t1 = 0.0, 1.0
    for a, d, lo, hi in ((ax, bx - ax, x0, x1), (az, bz - az, z0, z1)):
        if abs(d) < 1e-9:
            if a < lo or a > hi: return False
        else:
            ta, tb = sorted(((lo - a) / d, (hi - a) / d)); t0, t1 = max(t0, ta), min(t1, tb)
            if t0 > t1: return False
    return True

# ---------------- 2. runtime ----------------
class TimeSensor:
    """X3D TimeSensor, loop=TRUE. The checks mirror theorems in the Lean x3d-spec."""
    def __init__(s, cycle): s.cycle, s.elapsed, s.last = cycle, 0.0, 0.0
    def tick(s, dt):
        s.elapsed += dt
        frac = (s.elapsed % s.cycle) / s.cycle if s.elapsed % s.cycle else (1.0 if s.elapsed > 0 else 0.0)
        assert s.elapsed >= s.last, "X3D.Time.elapsed_mono violated"
        assert 0.0 <= frac <= 1.0, "X3D.Time.frac_le_one violated"
        s.last = s.elapsed
        return frac

class World:
    def __init__(s, scene, rng, directed):
        s.scene = scene
        s.boxes = scene["boxes"]
        s.occ = [b for b in s.boxes if b[0].startswith("Occluder")]
        a = scene["anchors"]
        s.ax, s.az = a["Agent_Start"]; s.goal = a["Goal"][1]
        lx, s.lane = a["Ped_Lane"]
        s.side = 1.0 if rng.random() < 0.5 else -1.0
        s.px, s.pz = s.side * abs(lx), s.lane
        s.pv = rng.uniform(0.8, 1.4)
        s.attentive = bool(rng.random() < 0.5)
        s.t, s.v = 0.0, SPEEDS[0]
        if directed:   # cast the timing so the pedestrian reaches the agent's path near the agent
            t_agent = (s.lane - s.az) / SPEEDS[0]
            s.delay = max(0.0, t_agent - abs(lx) / s.pv + rng.normal(0, 0.7))
        else:
            s.delay = rng.uniform(0.0, 7.0)
        s.clock = TimeSensor(scene["clocks"].get("PedClock", 2.0))
        s.yielding = False

    def ped_moving(s):
        return s.t >= s.delay and abs(s.px) < 3.6

    def step(s, v):
        s.v = v
        s.az += v * DT; s.t += DT
        s.clock.tick(DT)
        if s.t >= s.delay:
            ahead = s.pz - s.az
            conflict = 0.0 < ahead < 2.2 and abs(s.px) > 0.4 and np.sign(s.px) == s.side
            s.yielding = s.attentive and conflict
            if not s.yielding:
                s.px -= s.side * s.pv * DT

    def visible(s):
        return not any(seg_hits_box(s.ax, s.az, s.px, s.pz, b) for b in s.occ)

    def dist(s): return math.hypot(s.ax - s.px, s.az - s.pz)

    def render(s):
        o = np.zeros((3, G, G), np.float32)
        xs = (np.arange(G) + .5) * CELL_X - WIN_X + s.ax
        zs = (np.arange(G) + .5) * CELL_Z + WIN_Z0 + s.az
        X, Z = np.meshgrid(xs, zs)
        for _, x0, x1, z0, z1 in s.boxes:
            o[0][(X >= x0) & (X <= x1) & (Z >= z0) & (Z <= z1)] = 1.0
        if s.visible():
            o[1] = ((X - s.px) ** 2 + (Z - s.pz) ** 2 <= PED_DRAW ** 2)
            # cue: attentive pedestrians face the agent; others face their walking direction
            if s.attentive:
                fx, fz = s.ax - s.px, s.az - s.pz; n = math.hypot(fx, fz) + 1e-6; fx, fz = fx / n, fz / n
            else:
                fx, fz = -s.side, 0.0
            o[2] = ((X - s.px - .35 * fx) ** 2 + (Z - s.pz - .35 * fz) ** 2 <= .14 ** 2)
        return o

# ---------------- 3. counterfactual branches ----------------
def branch(w, act, prev=None):
    """Play one action for H steps from a deep copy of w. Returns the 2-frame future,
    the exact near-miss label, progress, and the worlds at steps H-1 and H."""
    b = copy.deepcopy(w); dmin = 99.0; z0 = b.az; b_prev = None
    for k in range(H):
        if k == H - GAP: b_prev = copy.deepcopy(b)
        b.step(SPEEDS[act]); dmin = min(dmin, b.dist())
    fut = np.concatenate([b_prev.render(), b.render()])
    return fut, float(dmin < NEAR), (b.az - z0) / (SPEEDS[0] * H * DT), (b_prev, b)

def make_groups(scene, n, seed, directed, violate=None):
    rng = np.random.default_rng(seed); groups = []
    while len(groups) < n:
        w = World(scene, rng, directed)
        t_dec = rng.uniform(0.6, 4.2)
        frames = [w.render()] * GAP
        while w.t < t_dec - 1e-9:
            w.step(SPEEDS[0] if rng.random() < .8 else SPEEDS[1]); frames.append(w.render())
        if w.az > w.lane + 0.5: continue
        hist = np.concatenate([frames[-1 - GAP], frames[-1]])
        g = {"hist": hist, "fut": [], "risk": [], "prog": [], "vis": w.visible(),
             "att": w.attentive, "ped_active": w.ped_moving()}
        for a in range(NA):
            fut, r, p, _ = branch(w, a)
            g["fut"].append(fut); g["risk"].append(r); g["prog"].append(p)
        g["contrastive"] = len(set(g["risk"])) > 1
        groups.append(g)
    return groups

# ---------------- 4. violation-of-expectation clips ----------------
def voe_clips(scene, n, seed):
    """Pairs of (possible, impossible) futures from the same state, all under action 'continue'.
    Each impossible variant breaks one runtime law the generator can name exactly."""
    rng = np.random.default_rng(seed); out = []
    kinds = ["teleport", "vanish", "time_reversal"]
    while len(out) < n:
        w = World(scene, rng, True); t_dec = rng.uniform(1.0, 3.5)
        frames = [w.render()] * GAP
        while w.t < t_dec: w.step(SPEEDS[0]); frames.append(w.render())
        if not (w.visible() and w.ped_moving() and abs(w.px) < 2.8 and w.az < w.lane): continue
        hist = np.concatenate([frames[-1 - GAP], frames[-1]])
        fut, _, _, b = branch(w, 0)
        if abs(b[1].px - w.px) < 0.6 or not b[1].visible(): continue   # the pedestrian must move, in view
        k = kinds[len(out) % 3]
        frames = []
        for st in b:                    # apply the same violation to the H-1 and H states
            x = copy.deepcopy(st)
            if k == "teleport":         # continuity: the pedestrian jumps 1.6 m along its lane
                x.px += 1.6 * (1 if b[1].px < 0 else -1)
            elif k == "vanish":         # permanence: an un-occluded pedestrian disappears
                x.px = 50.0
            else:                       # X3D.Time.elapsed_mono broken: the pedestrian's clock runs
                x.px = w.px - (st.px - w.px)   # backwards, so it retraces its path
            frames.append(x.render())
        fut_bad = np.concatenate(frames)
        out.append({"hist": hist, "ok": fut, "bad": fut_bad, "kind": k})
    return out

# ---------------- 5. models ----------------
C = 32
COV_W = float(os.environ.get('COV_W', '0.04'))
SLOTS = os.environ.get("SLOTS", "1") == "1"
STATIC_CH, DYN_CH = [0, 3], [1, 2, 4, 5]       # channel ids per X3D identity: static boxes / pedestrian

def conv_stack(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, 32, 3, 2, 1), nn.GELU(), nn.Conv2d(32, 64, 3, 2, 1), nn.GELU(),
                         nn.Conv2d(64, cout, 3, 1, 1))     # 32x32 -> cout x 8 x 8: the latent stays spatial

class Enc(nn.Module):
    """SLOTS=1: X3D-identity slots. The render knows which pixels came from which DEF, so static
    geometry and the pedestrian get separate encoders and separate halves of the latent, and the
    anti-collapse terms apply per half. SLOTS=0: one monolithic encoder."""
    def __init__(s):
        super().__init__()
        if SLOTS: s.st, s.dy = conv_stack(len(STATIC_CH), C // 2), conv_stack(len(DYN_CH), C // 2)
        else: s.n = conv_stack(6, C)
    def forward(s, x):
        if SLOTS: return torch.cat([s.st(x[:, STATIC_CH]), s.dy(x[:, DYN_CH])], 1)
        return s.n(x)

DYN_W = float(os.environ.get("DYN_W", "1"))
VAR_W = float(os.environ.get("VAR_W", "25"))   # VICReg-scale weight: collapse of a sparse slot is the main risk
REG = os.environ.get("X3DJ_REG", "vicreg")     # vicreg | sigreg (LeJEPA / LeWorldModel)
SIG_W = float(os.environ.get("SIG_W", "1.0"))
IDM_W = float(os.environ.get("IDM_W", "0"))    # inverse-dynamics loss weight (EB-JEPA, H-JEPA on DROID)

class SIGReg(nn.Module):
    """SIGReg (Balestriero & LeCun, LeJEPA 2025; used by LeWorldModel): push random 1-D projections of the
    embeddings toward N(0,1) via the Epps-Pulley statistic. Adapted from keon/jepa leworldmodel.py (MIT)."""
    def __init__(s, knots=17, num_proj=256):
        super().__init__(); s.num_proj = num_proj
        t = torch.linspace(0, 3, knots); dt = 3 / (knots - 1)
        w = torch.full((knots,), 2 * dt); w[[0, -1]] = dt; phi = torch.exp(-t.square() / 2.0)
        s.register_buffer("t", t); s.register_buffer("phi", phi); s.register_buffer("weights", w * phi)
    def forward(s, z):                                   # z: (N, C, h, w) -> samples are latent cells
        x = z.permute(0, 2, 3, 1).reshape(-1, z.shape[1])
        A = torch.randn(x.shape[1], s.num_proj, device=x.device); A = A / A.norm(dim=0)
        xt = (x @ A).unsqueeze(-1) * s.t
        err = (xt.cos().mean(0) - s.phi).square() + xt.sin().mean(0).square()
        return (err @ s.weights).mean() * min(len(x), 512) / 512

class IDM(nn.Module):
    """Inverse dynamics: which action links z_t to z_{t+H}? Keeps action-relevant content in the latent."""
    def __init__(s, c):
        super().__init__(); s.n = nn.Sequential(nn.Conv2d(2 * c, 64, 3, 1, 1), nn.GELU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, NA))
    def forward(s, z, zt): return s.n(torch.cat([z, zt], 1))

def pred_loss(zp, zt):
    """Per-slot prediction loss. The pedestrian covers ~1 of 64 latent cells, so an unweighted
    loss lets the model ignore it (the H-JEPA / DROID failure in miniature). With slots, each
    slot's loss is weighted so the moving object carries weight comparable to the static scene."""
    if not SLOTS: return F.smooth_l1_loss(zp, zt)
    h = C // 2
    return F.smooth_l1_loss(zp[:, :h], zt[:, :h]) + DYN_W * F.smooth_l1_loss(zp[:, h:], zt[:, h:])

def anti_collapse(z):
    if SLOTS: return vicreg_var(z[:, :C // 2]) + vicreg_var(z[:, C // 2:])
    return vicreg_var(z)

class Pred(nn.Module):
    def __init__(s):
        super().__init__()
        s.e = nn.Embedding(NA, 2 * 64)
        s.i = nn.Conv2d(C, 64, 3, 1, 1); s.m = nn.Conv2d(64, 64, 3, 1, 1); s.o = nn.Conv2d(64, C, 3, 1, 1)
    def forward(s, z, a):
        g, b = s.e(a).chunk(2, -1)
        h = F.gelu(s.i(z)); h = h * (1 + g[..., None, None]) + b[..., None, None]
        h = F.gelu(s.m(h)) + h
        return z + s.o(h)

class Head(nn.Module):
    def __init__(s):
        super().__init__()
        s.n = nn.Sequential(nn.Conv2d(C, 32, 3, 1, 1), nn.GELU(), nn.AdaptiveMaxPool2d(1), nn.Flatten(), nn.Linear(32, 1))
    def forward(s, z): return s.n(z).squeeze(-1)

def flat(groups):
    Hs = np.stack([g["hist"] for g in groups for _ in range(NA)])
    Fs = np.stack([f for g in groups for f in g["fut"]])
    As = np.array([a for _ in groups for a in range(NA)])
    Rs = np.array([r for g in groups for r in g["risk"]], np.float32)
    return torch.tensor(Hs), torch.tensor(Fs), torch.tensor(As), torch.tensor(Rs)

def vicreg_var(z, cov_w=COV_W):
    """VICReg variance (+ covariance) terms over all latent cells."""
    z = z.permute(0, 2, 3, 1).reshape(-1, z.shape[1])
    std = torch.sqrt(z.var(0) + 1e-4)
    v = F.relu(1 - std).mean()
    if cov_w:
        zc = z - z.mean(0); c = (zc.T @ zc) / (len(zc) - 1)
        v = v + cov_w * (c - torch.diag(torch.diag(c))).pow(2).sum() / z.shape[1]
    return v

def train_jepa(groups, epochs, seed, use_action=True):
    torch.manual_seed(seed)
    Hs, Fs, As, _ = flat(groups)
    enc, pred = Enc().to(DEV), Pred().to(DEV)
    sig = SIGReg().to(DEV) if REG == "sigreg" else None
    idm = IDM(C).to(DEV) if IDM_W > 0 else None
    params = list(enc.parameters()) + list(pred.parameters()) + (list(idm.parameters()) if idm else [])
    opt = torch.optim.AdamW(params, 2e-3, weight_decay=1e-4)
    n = len(Hs); log = []
    for ep in range(epochs):
        perm = torch.randperm(n); tot = 0.0
        for i in range(0, n, BS):
            idx = perm[i:i + BS]
            a = (As[idx] if use_action else torch.zeros_like(As[idx])).to(DEV)
            z = enc(Hs[idx].to(DEV)); zp = pred(z, a)
            zt = enc(Fs[idx].to(DEV))
            # stop-gradient target (as in V-JEPA 2 phase 2 / LeWorldModel-style training without a
            # teacher); the anti-collapse term on both embeddings keeps them from collapsing
            if sig is not None: reg = SIG_W * (sig(z) + sig(zt))
            else: reg = VAR_W * (anti_collapse(zt) + anti_collapse(z))
            loss = pred_loss(zp, zt.detach()) + reg
            if idm is not None: loss = loss + IDM_W * F.cross_entropy(idm(z, zt), As[idx].to(DEV))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(idx)
        log.append(tot / n)
    enc.eval()
    return enc, pred.eval(), enc, log

@torch.no_grad()
def latent_diagnostics(enc, pred, tgt, groups):
    Hs, Fs, As, _ = flat(groups); Hs, Fs, As = Hs.to(DEV), Fs.to(DEV), As.to(DEV)
    z = enc(Hs); zt = tgt(Fs)
    e_pred = F.l1_loss(pred(z, As), zt).item()
    e_shuf = F.l1_loss(pred(z, (As + 1) % NA), zt).item()
    e_pers = F.l1_loss(z, zt).item()          # "nothing changes" baseline
    zz = zt.permute(0, 2, 3, 1).reshape(-1, C)
    s = torch.linalg.svdvals((zz - zz.mean(0)).cpu()); p = s / s.sum()
    erank = float(torch.exp(-(p * torch.log(p + 1e-12)).sum()))
    return {"pred_err": e_pred, "action_shuffled_err": e_shuf, "persistence_err": e_pers, "effective_rank": erank}

def train_head(groups, n_labels, seed, frozen=None, epochs=60):
    """frozen=(enc,pred): JEPA probe. frozen=None: direct supervised model, same architecture."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    gi = rng.choice(len(groups), size=min(len(groups), max(1, n_labels // NA)), replace=False)
    sub = [groups[i] for i in gi]
    Hs, _, As, Rs = flat(sub)
    head = Head().to(DEV)
    if frozen is None:
        enc, pred = Enc().to(DEV), Pred().to(DEV); params = list(enc.parameters()) + list(pred.parameters()) + list(head.parameters())
    else:
        enc, pred = frozen; params = list(head.parameters())
    opt = torch.optim.AdamW(params, 3e-3, weight_decay=1e-3)
    pos = Rs.mean().clamp(0.05, 0.95)
    for ep in range(epochs):
        perm = torch.randperm(len(Hs))
        for i in range(0, len(Hs), 128):
            idx = perm[i:i + 128]; h, a = Hs[idx].to(DEV), As[idx].to(DEV)
            if frozen is None: zp = pred(enc(h), a)
            else:
                with torch.no_grad(): zp = pred(enc(h), a)
            loss = F.binary_cross_entropy_with_logits(head(zp), Rs[idx].to(DEV))
            opt.zero_grad(); loss.backward(); opt.step()
    return enc.eval(), pred.eval(), head.eval()

def auc(y, s):
    y = np.asarray(y); s = np.asarray(s); P, N = s[y == 1], s[y == 0]
    if len(P) == 0 or len(N) == 0: return float("nan")
    allv = np.concatenate([P, N]); order = np.argsort(allv, kind="mergesort"); ranks = np.empty(len(order))
    sv = allv[order]; i = 0
    while i < len(sv):                       # average ranks over ties
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]: j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1; i = j + 1
    return float((ranks[:len(P)].sum() - len(P) * (len(P) + 1) / 2) / (len(P) * len(N)))

@torch.no_grad()
def evaluate(model, groups):
    enc, pred, head = model
    Hs, _, As, Rs = flat(groups)
    p = torch.sigmoid(head(pred(enc(Hs.to(DEV)), As.to(DEV)))).cpu().numpy()
    r = Rs.numpy()
    P, R = p.reshape(-1, NA), r.reshape(-1, NA)
    prog = np.array([g["prog"] for g in groups])
    pick = (prog - LAM * P).argmax(1); best = (prog - LAM * R).max(1)
    got = (prog - LAM * R)[np.arange(len(groups)), pick]
    con = np.array([g["contrastive"] for g in groups])
    return {"auc": auc(r, p), "brier": float(((p - r) ** 2).mean()),
            "regret": float((best - got).mean()), "safe_pick_contrastive": float((got == best)[con].mean()) if con.any() else float("nan"),
            "near_miss_rate_of_picks": float(R[np.arange(len(groups)), pick].mean())}

@torch.no_grad()
def voe_eval(enc, pred, tgt, clips):
    res = {}
    for k in ("teleport", "vanish", "time_reversal", "all"):
        cs = [c for c in clips if k == "all" or c["kind"] == k]
        h = torch.tensor(np.stack([c["hist"] for c in cs])).to(DEV); a = torch.zeros(len(cs), dtype=torch.long, device=DEV)
        zp = pred(enc(h), a)
        # surprise = the worst-predicted latent cell (channel-mean error, max over the 8x8 grid)
        # with slots, read the surprise off the pedestrian slot (the X3D DEF the clip is about)
        sl = slice(C // 2, C) if SLOTS else slice(0, C)
        sur = lambda f: (zp - tgt(torch.tensor(np.stack([c[f] for c in cs])).to(DEV)))[:, sl].abs().mean(1).amax((1, 2)).cpu().numpy()
        s_ok, s_bad = sur("ok"), sur("bad")
        res[k] = {"auc": auc([0] * len(cs) + [1] * len(cs), np.concatenate([s_ok, s_bad])),
                  "pair_acc": float((s_bad > s_ok).mean()), "n": len(cs)}
    return res

def pixel_voe(clips):
    """Baseline surprise: pixel change between last history frame and the future frame."""
    res = {}
    for k in ("teleport", "vanish", "time_reversal", "all"):
        cs = [c for c in clips if k == "all" or c["kind"] == k]
        d = lambda f, c: float(np.abs(f[3:] - c["hist"][3:]).mean())
        s_ok = [d(c["ok"], c) for c in cs]; s_bad = [d(c["bad"], c) for c in cs]
        res[k] = {"auc": auc([0] * len(cs) + [1] * len(cs), s_ok + s_bad)}
    return res

# ---------------- 6. X3D mutation test ----------------
def mutation_test(path, n=300):
    base = load_x3d(path)
    tree = ET.parse(path); occ = tree.getroot().find(".//Transform[@DEF='Occluder_01']")
    occ.set("translation", "-1.35 0.9 3.2")
    moved = os.path.join("/tmp", "crossing_moved.x3d"); tree.write(moved)
    tree.getroot().find("Scene").remove(occ); gone = os.path.join("/tmp", "crossing_no_occluder.x3d"); tree.write(gone)
    out = {}
    for name, p in (("original", path), ("occluder_moved", moved), ("occluder_deleted", gone)):
        sc = load_x3d(p); gs = make_groups(sc, n, 7, True)
        act = [g for g in gs if g["ped_active"]]
        out[name] = {"sha": sc["sha"], "hidden_frac_active": float(np.mean([not g["vis"] for g in act])),
                     "obs_hash": hashlib.sha256(np.stack([g["hist"] for g in gs]).tobytes()).hexdigest()[:12]}
    return out

# ---------------- main ----------------
def main():
    global SLOTS
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--scene", default=os.path.join(HERE, "crossing.x3d"))
    ap.add_argument("--only", default="", help="seed:director, e.g. 0:directed (one cell; merge with --merge)")
    ap.add_argument("--merge", nargs="*", help="merge part files into results.json")
    ap.add_argument("--n", type=int, default=0, help="unlabelled decision groups per run (0: profile default)")
    ap.add_argument("--ep", type=int, default=0, help="JEPA epochs (0: profile default)")
    ap.add_argument("--tag", default="", help="suffix for output files, e.g. sigreg or idm"); A = ap.parse_args()
    if A.merge is not None: return merge(A.merge, A.tag)
    t0 = time.time(); R = {"config": {"DT": DT, "H": H, "speeds": SPEEDS, "near": NEAR, "lam": LAM, "grid": G,
                                      "device": str(DEV), "reg": REG, "idm_w": IDM_W, "batch": BS}}
    scene = load_x3d(A.scene); R["scene_sha"] = scene["sha"]
    n_unlab, n_test, ep = (900, 300, 8) if A.quick else (2000, 500, 16)
    budgets = [30, 90, 300, 900] if A.quick else [30, 90, 300, 900, 2000]
    if A.n: n_unlab = A.n; budgets = [b for b in [30, 90, 300, 900, 2000, 6000] if b <= A.n]
    if A.ep: ep = A.ep

    # G1 determinism
    a = make_groups(scene, 20, 123, True); b = make_groups(scene, 20, 123, True)
    R["determinism"] = bool(all(np.array_equal(x["fut"][2], y["fut"][2]) for x, y in zip(a, b)))
    # rejection of unsupported X3D
    bad = "/tmp/bad.x3d"; open(bad, "w").write('<X3D><Scene><Group DEF="G"/></Scene></X3D>')
    try: load_x3d(bad); R["validator_rejects_unsupported"] = False
    except ValueError: R["validator_rejects_unsupported"] = True

    R["mutation"] = mutation_test(A.scene, 200 if A.quick else 400); print("mutation", R["mutation"], flush=True)

    test = {d: make_groups(scene, n_test, 9000 + i, d) for i, d in enumerate((True, False))}
    voe = voe_clips(scene, 150 if A.quick else 300, 4242)
    R["data"] = {}
    R["runs"] = []
    cells = [(sd, d) for sd in range(A.seeds) for d in (True, False)]
    if A.only:
        sd, d = A.only.split(":"); cells = [(int(sd), d == "directed")]
    for seed, directed in cells:
        if True:
            tag = "directed" if directed else "uniform"
            tr = make_groups(scene, n_unlab, 100 * seed + (1 if directed else 2), directed)
            R["data"].setdefault(tag, {"frac_contrastive": float(np.mean([g["contrastive"] for g in tr])),
                                       "risk_rate": float(np.mean([r for g in tr for r in g["risk"]])),
                                       "hidden_frac": float(np.mean([not g["vis"] for g in tr if g["ped_active"]]))})
            enc, pred, tgt, log = train_jepa(tr, ep, seed)
            diag = latent_diagnostics(enc, pred, tgt, test[True])
            run = {"seed": seed, "director": tag, "jepa_loss": log, "diag": diag,
                   "voe": voe_eval(enc, pred, tgt, voe), "curves": {}}
            if directed and seed == 0:
                torch.manual_seed(999); rnd = Enc().to(DEV).eval(); run["voe_random_init"] = voe_eval(rnd, Pred().to(DEV).eval(), rnd, voe)
                en, pn, tn, _ = train_jepa(tr, ep, seed, use_action=False)
                run["diag_noact"] = latent_diagnostics(en, pn, tn, test[True])
                SLOTS = False                       # ablation: one monolithic latent, same budget
                em, pm, tm, _ = train_jepa(tr, ep, seed)
                run["voe_no_slots"] = voe_eval(em, pm, tm, voe); run["diag_no_slots"] = latent_diagnostics(em, pm, tm, test[True])
                SLOTS = True
            for nl in budgets:
                for arm in ("jepa_probe", "direct"):
                    m = train_head(tr, nl, seed + 17, frozen=(enc, pred) if arm == "jepa_probe" else None,
                                   epochs=max(25, min(150, 9000 // max(nl, 1))))
                    run["curves"].setdefault(arm, {})[nl] = {"test_directed": evaluate(m, test[True]),
                                                              "test_uniform": evaluate(m, test[False])}
            R["runs"].append(run)
            json.dump(R, open(os.path.join(HERE, "results_partial.json"), "w"), indent=1, default=float)
            print(f"[{time.time()-t0:6.0f}s] seed {seed} {tag} diag {diag} voe_all {run['voe']['all']} "
                  f"auc@{budgets[0]} jepa {run['curves']['jepa_probe'][budgets[0]]['test_uniform']['auc']:.3f} "
                  f"direct {run['curves']['direct'][budgets[0]]['test_uniform']['auc']:.3f}", flush=True)
    R["voe_pixel_baseline"] = pixel_voe(voe)
    R["elapsed_s"] = time.time() - t0
    out = os.path.join(HERE, ("results_quick" if A.quick else "results") + (f"_{A.tag}" if A.tag else "") + ".json")
    if A.only: out = os.path.join(HERE, "parts" + (f"_{A.tag}" if A.tag else ""), f"part_{A.only.replace(':', '_')}.json"); os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(R, open(out, "w"), indent=1, default=float); print("wrote", out, f"{R['elapsed_s']:.0f}s")

def merge(paths, tag=""):
    parts = [json.load(open(p)) for p in paths]
    R = parts[0]; R["runs"] = [r for p in parts for r in p["runs"]]
    for p in parts[1:]:
        for k, v in p["data"].items(): R["data"].setdefault(k, v)
    R["runs"].sort(key=lambda r: (r["seed"], r["director"]))
    R["elapsed_s"] = max(p["elapsed_s"] for p in parts)
    out = os.path.join(HERE, "results" + (f"_{tag}" if tag else "") + ".json"); json.dump(R, open(out, "w"), indent=1, default=float); print("merged", len(R["runs"]), "runs ->", out)

if __name__ == "__main__":
    main()
