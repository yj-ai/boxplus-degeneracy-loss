"""NBP4 on the generalized bicycle code [[126,28,8]]: sine against boxplus over the training seeds. Run from nbp4/.
   Input: the FER files of the simulator (300 frame errors per rate) written by run_gb.sh, and the untrained decoder (STAGE=ref).
   Ratio = FER(sine) / FER(boxplus), geometric mean over rates and seeds; > 1 means
   boxplus is better. Intervals (95%): 'seeds' = Welch t interval on the per-seed mean log FER (needs at least 2 seeds per loss);
                                       'MC'    = sampling interval from the failure counts, var(log FER) = (1 - FER) / failures.
   Main quantity: the ratio pooled over the evaluated training rates (0.02 .. 0.07), as for the toric code.
   python ../analysis/gb_pool.py [--seeds 0 1 2] [--iters 32]"""
import argparse, math, os
import numpy as np
from scipy import stats
ap = argparse.ArgumentParser()
ap.add_argument("--root", default="training_results/deg_gb/")
ap.add_argument("--code", default="126_28", choices=["126_28"])
ap.add_argument("--seeds", type=int, nargs="*", default=None, help="default: every seed of 0, 1, 2 with both evaluations complete")
ap.add_argument("--iters", type=int, default=32)
args = ap.parse_args()
CFG = {"126_28": (126, 28, 98, 0.02, 0.10, 0.02, 0.07)}
N, Kc, M, P0, P1, T0, T1 = CFG[args.code]; R = args.root
IT = args.iters; TAG = f"nbp4_GB{N}_{Kc}_m{M}_it{IT}_%s_seed%d"; FER = f"/simdir/fer_it{IT}_ep00.1.txt"; UNT = R + f"untrained_GB{N}_{Kc}_m{M}_it{IT}" + FER
ps = [round(P0 + 0.01 * i, 2) for i in range(int(round((P1 - P0) / 0.01)) + 1)]; tr = [p for p in ps if T0 - 1e-9 <= p <= T1 + 1e-9]
def load(f):
    rows = [l.split() for l in open(f) if l.strip() and l.strip()[0].isdigit()]
    return {round(float(r[0]), 2): (float(r[1]), int(float(r[4])), int(float(r[5])), int(float(r[6])), int(float(r[7]))) for r in rows}   # FER, failures, flagged, unflagged, blocks
def complete(k): return all(os.path.isfile(R + TAG % (a, k) + FER) and set(ps) <= set(load(R + TAG % (a, k) + FER)) for a in ("sine", "boxplus"))
seeds = args.seeds if args.seeds is not None else [k for k in (0, 1, 2) if complete(k)]
miss = [k for k in seeds if not complete(k)]; assert not miss, f"incomplete evaluation for seed(s) {miss}"
assert seeds, "no complete seed"
D = {a: {k: load(R + TAG % (a, k) + FER) for k in seeds} for a in ("sine", "boxplus")}; K = len(seeds)
U = load(UNT) if os.path.isfile(UNT) and set(ps) <= set(load(UNT)) else None
zero = [p for p in ps if any(D[a][k][p][1] == 0 for a in D for k in seeds) or (U is not None and U[p][1] == 0)]
if zero: print(f"[rates without a failure in some decoder are left out: {zero}]"); ps = [p for p in ps if p not in zero]; tr = [p for p in tr if p not in zero]
lg = lambda a, k, p: math.log(D[a][k][p][0]); v = lambda a, k, p: (1 - D[a][k][p][0]) / D[a][k][p][1]
print(f"NBP4 on GB [[{N},{Kc}]], m = {M}, seeds {seeds}; ratio = FER(sine) / FER(boxplus); training rates {tr[0]:.2f} .. {tr[-1]:.2f}\n")
print("FER per rate (geometric mean over seeds; per seed in brackets)")
print("   p     untrained   sine                                   boxplus                                ratio   MC 95% interval    pairs with ratio > 1")
for p in ps:
    gm = {a: math.exp(np.mean([lg(a, k, p) for k in seeds])) for a in D}
    r = [lg("sine", k, p) - lg("boxplus", k, p) for k in seeds]; m = np.mean(r)
    se = math.sqrt(sum(v(a, k, p) for a in D for k in seeds)) / K
    per = lambda a: "[" + " ".join(f"{D[a][k][p][0]:.3g}" for k in seeds) + "]"
    u = f"{U[p][0]:.3e}" if U else "    -    "
    print(f"  {p:.2f}  {u}   {gm['sine']:.3e} {per('sine'):28s} {gm['boxplus']:.3e} {per('boxplus'):28s} {math.exp(m):.3f}   [{math.exp(m - 1.96 * se):.3f}, {math.exp(m + 1.96 * se):.3f}]     {sum(x > 0 for x in r)}/{K}{'   (training rate)' if p in tr else ''}")
def welch(A, B):
    va, vb = A.var(ddof=1) / K, B.var(ddof=1) / K; sw = math.sqrt(va + vb)
    if sw <= 0: return ""
    df = (va + vb) ** 2 / (va ** 2 / (K - 1) + vb ** 2 / (K - 1)); t = stats.t.ppf(0.975, df); d = A.mean() - B.mean()
    return f"   seeds [{math.exp(d - t * sw):.3f}, {math.exp(d + t * sw):.3f}] (Welch, df {df:.1f})"
def pooled(pl):
    r = np.array([[lg("sine", k, p) - lg("boxplus", k, p) for p in pl] for k in seeds]); m = r.mean()
    se = math.sqrt(sum(v(a, k, p) for a in D for k in seeds for p in pl)) / r.size
    s = f"{math.exp(m):.3f}   MC [{math.exp(m - 1.96 * se):.3f}, {math.exp(m + 1.96 * se):.3f}]"
    if K >= 2: s += welch(np.array([np.mean([lg("sine", k, p) for p in pl]) for k in seeds]), np.array([np.mean([lg("boxplus", k, p) for p in pl]) for k in seeds]))
    return s + "   per seed " + " ".join(f"{math.exp(x):.3f}" for x in r.mean(1)) + f"   pairs > 1: {int((r > 0).sum())}/{r.size}"
sets = [(f"training range, p {tr[0]:.2f}-{tr[-1]:.2f} (primary)", tr), (f"all rates, p {ps[0]:.2f}-{ps[-1]:.2f}", ps)]
lo = [p for p in ps if p < tr[0] - 1e-9]; hi = [p for p in ps if p > tr[-1] + 1e-9]
if lo: sets.append((f"below, p {lo[0]:.2f}-{lo[-1]:.2f}", lo))
if hi: sets.append((f"above, p {hi[0]:.2f}-{hi[-1]:.2f}", hi))
print("\nratio sine/boxplus pooled over rates (geometric mean over rates and seeds)")
for name, pl in sets: print(f"  {name:40s} {pooled(pl)}")
if U:
    print("\neffect of training: FER(untrained BP4) / FER(trained), geometric mean over rates and seeds; > 1 means that training helps")
    for name, pl in sets:
        out = []
        for a in D:
            r = np.array([[math.log(U[p][0]) - lg(a, k, p) for p in pl] for k in seeds]); m = r.mean()
            se = math.sqrt(sum(K * K * (1 - U[p][0]) / U[p][1] for p in pl) + sum(v(a, k, p) for k in seeds for p in pl)) / r.size
            out.append(f"{a} {math.exp(m):.3f} MC [{math.exp(m - 1.96 * se):.3f}, {math.exp(m + 1.96 * se):.3f}] per seed " + " ".join(f"{math.exp(x):.3f}" for x in r.mean(1)))
        print(f"  {name:40s} " + "   ".join(out))
else: print(f"\n[untrained reference not found or incomplete: {UNT}; run STAGE=ref bash run_gb.sh <gpu>]")
print("\nfailure types (flagged = the syndrome is not matched), counts pooled over seeds and rates")
print("  set                                      decoder    flagged  unflagged  flagged share")
allrows = [("untrained", [U] if U else [])] + [(a, [D[a][k] for k in seeds]) for a in D]
for name, pl in sets[:2]:
    for a, L in allrows:
        if not L: continue
        fl = sum(d[p][2] for d in L for p in pl); un = sum(d[p][3] for d in L for p in pl)
        print(f"  {name:40s} {a:9s} {fl:8d} {un:9d}     {fl / (fl + un):.3f}")
print("\nflagged and unflagged rate per rate (counts summed over seeds / blocks summed over seeds)")
print("   p     " + "   ".join(f"{a + ' flagged':18s} {a + ' unflagged':20s}" for a, L in allrows if L))
for p in ps:
    cells = []
    for a, L in allrows:
        if not L: continue
        b = sum(d[p][4] for d in L); cells.append(f"{sum(d[p][2] for d in L) / b:<18.3e} {sum(d[p][3] for d in L) / b:<10.3e} ({sum(d[p][3] for d in L):4d})   ")
    print(f"  {p:.2f}  " + "   ".join(cells))
