"""NOBP4: sine against boxplus over the available training seeds. Run from nbp4/.
   Input: the FER files of the simulator (300 frame errors per rate, p = 0.02 .. 0.13) written by run_nobp4_seeds.sh.
   Ratio = FER(sine) / FER(boxplus), geometric mean over rates and seeds; > 1 means boxplus is better.
   Intervals (95%): 'seeds' = Welch t interval on the per-seed mean log FER (needs at least 2 seeds per loss);
                    'MC'    = sampling interval from the failure counts, var(log FER) = (1 - FER) / failures.
   Weight movement: max |w - w_init| on the edges of the Tanner graph against the untrained decoder (training_results/deg/obp4opt_L10),
                    for the clipped weights and, separately, for the channel weights of the last output, which the released
                    optimization step does not clip; this part needs torch and is skipped without it.
   python ../analysis/nobp4_pool.py [--seeds 0 1 2] [--init <folder of the untrained decoder>]"""
import argparse, math, os, sys
import numpy as np
from scipy import stats
ap = argparse.ArgumentParser()
ap.add_argument("--root", default="training_results/deg/")
ap.add_argument("--seeds", type=int, nargs="*", default=None, help="default: every seed of 0, 1, 2 with both evaluations complete")
ap.add_argument("--init", default=None, help="default: <root>/obp4opt_L10")
ap.add_argument("--nbp_dir", default=".")
args = ap.parse_args()
R = args.root; TAG = "nobp4_L10_m600_it18_%s_seed%d"; FER = "/simdir/fer_it18_ep00.45.txt"
ps = [round(0.02 + 0.01 * i, 2) for i in range(12)]
def load(f):
    rows = [l.split() for l in open(f) if l.strip() and l.strip()[0].isdigit()]
    return {round(float(r[0]), 2): (float(r[1]), int(float(r[4])), int(float(r[5])), int(float(r[6])), int(float(r[7]))) for r in rows}   # FER, failures, flagged, unflagged, blocks
def complete(k): return all(os.path.isfile(R + TAG % (a, k) + FER) and set(ps) <= set(load(R + TAG % (a, k) + FER)) for a in ("sine", "boxplus"))
seeds = args.seeds if args.seeds is not None else [k for k in (0, 1, 2) if complete(k)]
miss = [k for k in seeds if not complete(k)]; assert not miss, f"incomplete evaluation for seed(s) {miss}"
assert seeds, "no complete seed"
D = {a: {k: load(R + TAG % (a, k) + FER) for k in seeds} for a in ("sine", "boxplus")}; K = len(seeds)
lg = lambda a, k, p: math.log(D[a][k][p][0])
print(f"NOBP4 [[200,2,10]], seeds {seeds}; ratio = FER(sine) / FER(boxplus)\n")
print("FER per rate (geometric mean over seeds; per seed in brackets)")
print("   p     sine                                   boxplus                                ratio   MC 95% interval    pairs with ratio > 1")
for p in ps:
    gm = {a: math.exp(np.mean([lg(a, k, p) for k in seeds])) for a in D}
    r = [lg("sine", k, p) - lg("boxplus", k, p) for k in seeds]; m = np.mean(r)
    se = math.sqrt(sum((1 - D[a][k][p][0]) / D[a][k][p][1] for a in D for k in seeds)) / K
    per = lambda a: "[" + " ".join(f"{D[a][k][p][0]:.3g}" for k in seeds) + "]"
    print(f"  {p:.2f}  {gm['sine']:.3e} {per('sine'):28s} {gm['boxplus']:.3e} {per('boxplus'):28s} {math.exp(m):.3f}   [{math.exp(m - 1.96 * se):.3f}, {math.exp(m + 1.96 * se):.3f}]     {sum(x > 0 for x in r)}/{K}")
def pooled(pl):
    r = np.array([[lg("sine", k, p) - lg("boxplus", k, p) for p in pl] for k in seeds]); m = r.mean()
    se = math.sqrt(sum((1 - D[a][k][p][0]) / D[a][k][p][1] for a in D for k in seeds for p in pl)) / r.size
    s = f"{math.exp(m):.3f}   MC [{math.exp(m - 1.96 * se):.3f}, {math.exp(m + 1.96 * se):.3f}]"
    if K >= 2:
        A = np.array([np.mean([lg("sine", k, p) for p in pl]) for k in seeds]); B = np.array([np.mean([lg("boxplus", k, p) for p in pl]) for k in seeds])
        va, vb = A.var(ddof=1) / K, B.var(ddof=1) / K; sw = math.sqrt(va + vb)
        if sw > 0:
            df = (va + vb) ** 2 / (va ** 2 / (K - 1) + vb ** 2 / (K - 1)); t = stats.t.ppf(0.975, df); d = A.mean() - B.mean()
            s += f"   seeds [{math.exp(d - t * sw):.3f}, {math.exp(d + t * sw):.3f}] (Welch, df {df:.1f})"
    s += "   per seed " + " ".join(f"{math.exp(x):.3f}" for x in r.mean(1)) + f"   pairs > 1: {int((r > 0).sum())}/{r.size}"
    return s
print("\nratio pooled over rates (geometric mean over rates and seeds)")
for name, pl in (("all rates, p 0.02-0.13", ps), ("training range, p 0.06-0.11", [p for p in ps if 0.06 <= p <= 0.11]), ("below, p 0.02-0.05", [p for p in ps if p <= 0.05]), ("above, p 0.12-0.13", [p for p in ps if p >= 0.12])):
    print(f"  {name:28s} {pooled(pl)}")
print("\nfailure types pooled over the 12 rates (flagged = the syndrome is not matched)")
for a in D:
    fl = sum(D[a][k][p][2] for k in seeds for p in ps); un = sum(D[a][k][p][3] for k in seeds for p in ps)
    print(f"  {a:8s} flagged {fl}  unflagged {un}  flagged share {fl / (fl + un):.3f}")
init = args.init or (R + "obp4opt_L10")
try:
    import torch
    torch.set_num_threads(2)
except Exception as e:
    torch = None; print("\n[weight movement skipped: torch is not available in this python]")
if torch is not None:
    W = init + "/toric_200_2_600/"
    if not os.path.isfile(W + "weights_cn.pt"): print(f"\n[weight movement skipped: {W} not found; run_nobp4_seeds.sh writes it]")
    else:
        # Only the entries on the edges of the Tanner graph are weights of the decoder (every message is multiplied by H), and the
        # released save_weights() zeroes the other entries in place when the tensors are on the CPU, so the comparison is restricted to the edges.
        sys.path.insert(0, args.nbp_dir)
        from nbp_orig import readAlist
        E = torch.from_numpy(readAlist(os.path.join(args.nbp_dir, "PCMs/toric_200_2/toric_200_2_H_600.alist"))) > 0           # (600, 200)
        names = ("weights_cn.pt", "weights_vn.pt", "weights_llr.pt")
        ld = lambda d: {n: [t.detach().float().cpu() for t in torch.load(d + n, map_location="cpu", weights_only=False)] for n in names}
        I = ld(W); IT = len(I["weights_cn.pt"])                                                                                # 18 iterations
        dw = lambda T, n, i: ((T[n][i] - I[n][i]).abs()[0][E] if n != "weights_llr.pt" else (T[n][i] - I[n][i]).abs().flatten())
        print(f"\nweight movement |w - w_init| on the {int(E.sum())} edges, against {init}")
        print("  clipped = the weights of iterations 0 .. %d (gradient clamp 1e-3, total movement bound 0.11); the channel weights of the last" % (IT - 1))
        print("  output (weights_llr[%d]) are not clipped by the released optimization step and are listed separately" % IT)
        print("  run               max clipped: check-node  variable-node  channel   all       mean |dw| clipped   last channel weights: max   mean")
        allmax = []
        for a in D:
            for k in seeds:
                T = ld(R + TAG % (a, k) + "/toric_200_2_600/")
                per = {n: torch.cat([dw(T, n, i) for i in range(IT)]) for n in names}
                last = dw(T, "weights_llr.pt", IT); mx = {n: float(per[n].max()) for n in names}; allmax.append(max(mx.values()))
                print(f"  {a:8s} seed {k}              {mx['weights_cn.pt']:.4f}      {mx['weights_vn.pt']:.4f}         {mx['weights_llr.pt']:.4f}    {max(mx.values()):.4f}    {float(torch.cat(list(per.values())).mean()):.4f}"
                      f"                                    {float(last.max()):.4f}  {float(last.mean()):.4f}")
        print(f"  largest clipped movement over the {len(allmax)} runs: {max(allmax):.4f}")
