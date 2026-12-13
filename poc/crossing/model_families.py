"""model_families.py: four ways to learn a world model, one X3D bench.

Same scenes, same counterfactual branches, same encoder and action-conditioned predictor; only the
training objective changes. Each objective stands for a family:

  jepa        predict the future's embedding (JEPA: I-/V-JEPA, LeWM, EB-JEPA), anti-collapse regularized
  generative  predict the future's pixels through a decoder (the objective of Dreamer-style RSSMs and of
              video world models such as Cosmos or Genie, at toy scale)
  contrastive predict the future's embedding, scored against the other futures in the batch with InfoNCE
              (CPC / contrastive world models such as C-SWM)
  direct      no world model: the same network trained only on the labelled outcomes

Then the X3D bench grades all four the same way:
  * label efficiency: risk AUC of a probe on the frozen predicted latent at 90 / 300 / 2000 labels
    (direct is trained end to end on those labels instead)
  * violation of expectation: surprise AUC on teleport / vanish / time-reversal futures
    (generative models are also scored by their own pixel error)
  * cost: training seconds

usage: python3 -I model_families.py [--n 2000] [--ep 16] [--seed 0]
"""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import x3d_jepa_poc as P

class Decoder(nn.Module):
    """C x 8 x 8 latent -> 6 x 32 x 32 occupancy logits (two frames x static / body / cue)."""
    def __init__(s):
        super().__init__()
        s.n = nn.Sequential(nn.Conv2d(P.C, 64, 3, 1, 1), nn.GELU(), nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.GELU(),
                            nn.ConvTranspose2d(32, 32, 4, 2, 1), nn.GELU(), nn.Conv2d(32, 6, 3, 1, 1))
    def forward(s, z): return s.n(z)

def train_family(groups, kind, epochs, seed):
    torch.manual_seed(seed)
    Hs, Fs, As, _ = P.flat(groups)
    enc, pred = P.Enc().to(P.DEV), P.Pred().to(P.DEV)
    dec = Decoder().to(P.DEV) if kind == "generative" else None
    params = list(enc.parameters()) + list(pred.parameters()) + (list(dec.parameters()) if dec else [])
    opt = torch.optim.AdamW(params, 2e-3, weight_decay=1e-4)
    pw = torch.tensor(8.0, device=P.DEV)                       # occupancy is sparse: weight the 1s
    n = len(Hs)
    for ep in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, P.BS):
            idx = perm[i:i + P.BS]; h, f, a = Hs[idx].to(P.DEV), Fs[idx].to(P.DEV), As[idx].to(P.DEV)
            z = enc(h); zp = pred(z, a)
            if kind == "jepa":
                zt = enc(f); loss = P.pred_loss(zp, zt.detach()) + P.VAR_W * (P.anti_collapse(zt) + P.anti_collapse(z))
            elif kind == "generative":
                # future frames through the decoder, plus reconstructing the present (as an RSSM does)
                loss = F.binary_cross_entropy_with_logits(dec(zp), f, pos_weight=pw) + \
                       0.5 * F.binary_cross_entropy_with_logits(dec(z), h, pos_weight=pw)
            elif kind == "contrastive":
                zt = enc(f)
                q = F.normalize(zp.flatten(1), dim=1); k = F.normalize(zt.flatten(1), dim=1)
                logits = q @ k.T / 0.1                              # the true future against the batch's others
                loss = F.cross_entropy(logits, torch.arange(len(q), device=P.DEV))
            opt.zero_grad(); loss.backward(); opt.step()
    return enc.eval(), pred.eval(), (dec.eval() if dec else None)

@torch.no_grad()
def voe_family(enc, pred, dec, clips):
    out = {}
    h = torch.tensor(np.stack([c["hist"] for c in clips])).to(P.DEV); a = torch.zeros(len(clips), dtype=torch.long, device=P.DEV)
    zp = pred(enc(h), a); kinds = np.array([c["kind"] for c in clips])
    lat = lambda f: (zp - enc(torch.tensor(np.stack([c[f] for c in clips])).to(P.DEV))).abs().mean(1).amax((1, 2)).cpu().numpy()
    scores = {"latent": (lat("ok"), lat("bad"))}
    if dec is not None:
        xp = torch.sigmoid(dec(zp))
        pix = lambda f: F.avg_pool2d((xp - torch.tensor(np.stack([c[f] for c in clips])).to(P.DEV)).abs().mean(1, keepdim=True), 4).amax((1, 2, 3)).cpu().numpy()
        scores["pixel"] = (pix("ok"), pix("bad"))
    for name, (so, sb) in scores.items():
        out[name] = {k: P.auc([0] * int(m.sum()) + [1] * int(m.sum()), np.concatenate([so[m], sb[m]]))
                     for k, m in (("all", np.ones(len(clips), bool)), ("teleport", kinds == "teleport"),
                                  ("vanish", kinds == "vanish"), ("time_reversal", kinds == "time_reversal"))}
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=2000); ap.add_argument("--ep", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--kinds", default="jepa,generative,contrastive,direct")
    ap.add_argument("--out", default=""); A = ap.parse_args()
    scene = P.load_x3d(os.path.join(HERE, "crossing.x3d"))
    tr = P.make_groups(scene, A.n, 100 * A.seed + 1, True)
    te = {"directed": P.make_groups(scene, 500, 9000, True), "uniform": P.make_groups(scene, 500, 9001, False)}
    clips = P.voe_clips(scene, 300, 4242)
    R = {"seed": A.seed, "n": A.n, "ep": A.ep, "device": str(P.DEV), "families": {}}
    for kind in A.kinds.split(","):
        t0 = time.time(); r = {}
        if kind != "direct":
            enc, pred, dec = train_family(tr, kind, A.ep, A.seed); r["train_s"] = time.time() - t0
            r["voe"] = voe_family(enc, pred, dec, clips)
            r["diag"] = P.latent_diagnostics(enc, pred, enc, te["directed"])
        r["risk"] = {}
        for nl in (90, 300, 2000):
            m = P.train_head(tr, nl, A.seed + 17, frozen=None if kind == "direct" else (enc, pred), epochs=max(25, min(150, 9000 // nl)))
            r["risk"][nl] = {k: P.evaluate(m, g) for k, g in te.items()}
        R["families"][kind] = r
        print(f"{kind:11s} train {r.get('train_s', 0):5.0f}s  voe {json.dumps({k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in r.get('voe', {}).items()})}"
              f"  risk AUC (uniform test) {[round(r['risk'][nl]['uniform']['auc'], 3) for nl in (90, 300, 2000)]}", flush=True)
    out = A.out or os.path.join(HERE, "parts_mf", f"mf_{A.seed}.json"); os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(R, open(out, "w"), indent=1, default=float); print("wrote", out)

if __name__ == "__main__":
    main()
