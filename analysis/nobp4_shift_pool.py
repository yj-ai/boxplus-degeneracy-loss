#!/usr/bin/env python3
"""Constant-shift check: how much of the training result is one common shift of the clipped weights. Run from nbp4/.
   For NOBP4 and NBP4: FER of the untrained decoder, of the untrained decoder with one constant added to every clipped weight (no training;
   written by nobp4_shift_test.py, evaluated with eval_fer_deg.sh, 300 frame errors per rate), and of the trained decoders (scale 1, all seeds found).
   Ratios are geometric means over the six training rates (and seeds); 95% intervals from the failure counts, var(log FER) = (1 - FER) / failures.
   Weight displacement (needs torch; skipped without it): on the edge entries of the clipped weights (iterations 1..T of llr, vn, cn),
   against the untrained decoder saved on CPU (its nonzero entries define the edges).
   python ../analysis/nobp4_shift_pool.py [--seeds 0 1 2]"""
import argparse, math, os
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("--nbp_dir", default=".")
ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
args = ap.parse_args()
T = args.nbp_dir + "/training_results/deg/"; S = args.nbp_dir + "/training_results/deg_gradlog_nobp4/"
CFG = {
    "nobp4": dict(tag="nobp4_L10_m600_it18_%s_seed%d", fer="/simdir/fer_it18_ep00.45.txt", wdir="/toric_200_2_600/", rates=[0.06, 0.07, 0.08, 0.09, 0.10, 0.11],
                  init=S + "obp4opt_L10", init_fer="/fer_train6_p0.06-0.11.txt", shifts=[(0.01, S + "shift_p0.01"), (0.021, S + "shift_p0.021"), (0.04, S + "shift_p0.04")]),
    "nbp4": dict(tag="nbp4_L10_m198_it25_%s_seed%d", fer="/simdir/fer_it25_ep00.1.txt", wdir="/toric_200_2_198/", rates=[0.02, 0.03, 0.04, 0.05, 0.06, 0.07],
                 init=S + "nbp4_shift_p0", init_fer="/fer_p0.01-0.10.txt", shifts=[(0.04, S + "nbp4_shift_p0.04")]),
}
def load(f):
    rows = [l.split() for l in open(f) if l.strip() and l.strip()[0].isdigit()]
    return {round(float(r[0]), 2): (float(r[1]), int(float(r[4])), int(float(r[5])), int(float(r[6])), int(float(r[7]))) for r in rows}   # FER, failures, flagged, unflagged, blocks
def gm(sets, rates):
    """geometric mean of the FER over rates and decoders, with the variance of its log from the failure counts"""
    m = np.mean([math.log(d[p][0]) for d in sets for p in rates]); v = sum((1 - d[p][0]) / d[p][1] for d in sets for p in rates) / (len(sets) * len(rates)) ** 2
    return m, v
def ratio(a, b, rates):
    (ma, va), (mb, vb) = gm(a, rates), gm(b, rates); d, se = ma - mb, math.sqrt(va + vb)
    return f"{math.exp(d):6.3f} [{math.exp(d - 1.96 * se):.3f}, {math.exp(d + 1.96 * se):.3f}]"
for name, c in CFG.items():
    R = c["rates"]; print(f"\n================ {name.upper()}  (rates {R[0]:.2f}-{R[-1]:.2f}, the training range)")
    seeds = [k for k in args.seeds if all(os.path.isfile(T + c["tag"] % (a, k) + c["fer"]) for a in ("sine", "boxplus"))]
    tr = {a: [load(T + c["tag"] % (a, k) + c["fer"]) for k in seeds] for a in ("sine", "boxplus")}
    init = load(c["init"] + c["init_fer"]); sh = [(dl, load(d + c["init_fer"])) for dl, d in c["shifts"] if os.path.isfile(d + c["init_fer"])]
    print(f"trained seeds found: {seeds}")
    print("   p    untrained  " + "".join(f"+{dl:<9g}" for dl, _ in sh) + " sine (gm over seeds)  boxplus (gm over seeds)")
    for p in R:
        g = {a: math.exp(np.mean([math.log(d[p][0]) for d in tr[a]])) for a in tr}
        print(f"  {p:.2f}  {init[p][0]:.4g}".ljust(19) + "".join(f"{d[p][0]:<10.4g}" for _, d in sh) + f" {g['sine']:<21.4g} {g['boxplus']:.4g}")
    print("geometric-mean ratios over the six rates (95% interval from the failure counts):")
    for a in tr: print(f"  untrained / trained {a:8s}        {ratio([init], tr[a], R)}")
    print(f"  trained sine / trained boxplus      {ratio(tr['sine'], tr['boxplus'], R)}")
    for dl, d in sh:
        print(f"  shift +{dl:g}: shift / untrained {ratio([d], [init], R)}   shift / trained sine {ratio([d], tr['sine'], R)}   shift / trained boxplus {ratio([d], tr['boxplus'], R)}")
    fl = lambda sets: (sum(d[p][2] for d in sets for p in R), sum(d[p][3] for d in sets for p in R))
    for lab, sets in [("untrained", [init])] + [(f"shift +{dl:g}", [d]) for dl, d in sh] + [(f"trained {a}", tr[a]) for a in tr]:
        f, u = fl(sets); print(f"  failures {lab:16s} flagged {f:6d} unflagged {u:5d}  flagged share {f / (f + u):.3f}")
    try:
        import torch
    except ImportError:
        print("  (torch not available: weight displacement skipped)"); continue
    def lw(d): return {g: [t.detach().float().cpu().flatten() for t in torch.load(d + f"weights_{g}.pt", map_location="cpu")] for g in ("llr", "vn", "cn")}
    w0 = lw(c["init"] + c["wdir"]); it = len(w0["cn"])
    def disp(d):
        w = lw(d); return torch.cat([(w[g][i] - w0[g][i])[w0[g][i] != 0] for g in ("llr", "vn", "cn") for i in range(it)])
    print("weight displacement of the clipped weights (edge entries), trained minus untrained:")
    D = {}
    for a in tr:
        for k in seeds:
            x = disp(T + c["tag"] % (a, k) + c["wdir"]); D[a, k] = x
            print(f"  {a:8s} seed {k}: n {x.numel()}  mean {x.mean():+.4f}  sd {x.std():.4f}  rms {x.pow(2).mean().sqrt():.4f}  max abs {x.abs().max():.4f}  share increased {(x > 0).float().mean():.3f}")
    for k in seeds:
        x, y = D["sine", k], D["boxplus", k]
        print(f"  sine against boxplus, seed {k}: sign agreement {((x > 0) == (y > 0)).float().mean():.4f}  cos {torch.dot(x, y) / (x.norm() * y.norm()):.3f}"
              f"  cos after removing each mean {torch.dot(x - x.mean(), y - y.mean()) / ((x - x.mean()).norm() * (y - y.mean()).norm()):.3f}")
