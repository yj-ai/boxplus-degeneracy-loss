"""Astra on the rotated surface code: sine against boxplus. Run from astra/.
   Input: the chunk files of gnn_test_surf.py (every model decodes the same seeded samples) and the training logs of gnn_train_surf.py.
   LER = total logical error rate (logical or flagged); ratio = LER(sine) / LER(boxplus) of the geometric
   means over seeds; > 1 means boxplus is better. Intervals (95%): 'MC' = sampling interval from the failure counts with
   var(log LER) = (1 - LER) / failures (the arms share the samples, so this interval is conservative);
   'seeds' = Welch t interval on the per-seed log LER (needs at least 2 seeds per loss).
   Printed: the failure counts per rate, the LER per rate over the seeds (mean and standard deviation, ratio with its
   'seeds' interval, all pairs of a sine-trained and a boxplus-trained decoder), the ratio pooled over rates, the split
   into flagged and unflagged failures, and the training logs.
   python ../analysis/surface_pool.py --d 7 [--ckpt best|last] [--seeds 0 1 2] [--res DIR] [--models_dir DIR]"""
import argparse, glob, json, math, os, re
import numpy as np
from scipy import stats
ap = argparse.ArgumentParser()
ap.add_argument("--d", type=int, default=7); ap.add_argument("--ckpt", default="best", choices=["best", "last"])
ap.add_argument("--res", default=None); ap.add_argument("--models_dir", default="trained_models_surface")
ap.add_argument("--seeds", type=int, nargs="*", default=None, help="default: every seed with both arms evaluated")
args = ap.parse_args()
res = args.res or f"results_surface/d{args.d}_{args.ckpt}"
PAT = re.compile(rf"RP_d{args.d}_DP_(sine|boxplus)_dense_seed(\d+)_it\d+_n\d+_{args.ckpt}$")
cnt = {}   # (arm, seed) -> {p: [blocks, total, flagged, chunks]}
names = {}
for fn in sorted(glob.glob(os.path.join(res, "p*", "c*.json"))):
    J = json.load(open(fn)); p = round(J["p"], 4)
    for m, r in J["models"].items():
        g = PAT.match(m)
        if not g: continue
        key = (g.group(1), int(g.group(2))); names[key] = m[:-len(args.ckpt) - 1]
        c = cnt.setdefault(key, {}).setdefault(p, [0, 0, 0, 0]); c[0] += J["n"]; c[1] += r["total"]; c[2] += r["flagged"]; c[3] += 1
assert cnt, f"no chunk files with models of d {args.d} in {res}"
seeds = args.seeds if args.seeds is not None else sorted(k for k in {s for _, s in cnt} if ("sine", k) in cnt and ("boxplus", k) in cnt)
assert seeds and all((a, k) in cnt for a in ("sine", "boxplus") for k in seeds), f"both arms are needed for every seed; found {sorted(cnt)}"
K = len(seeds); ARMS = ("sine", "boxplus")
ps = sorted({p for a in ARMS for k in seeds for p in cnt[(a, k)]}, reverse=True)
ps = [p for p in ps if all(p in cnt[(a, k)] for a in ARMS for k in seeds)]
for p in ps: assert len({(cnt[(a, k)][p][0]) for a in ARMS for k in seeds}) == 1, f"p {p}: the models do not have the same blocks; rerun STAGE=eval"
ok = [p for p in ps if all(cnt[(a, k)][p][1] > 0 for a in ARMS for k in seeds)]
ler = lambda a, k, p: cnt[(a, k)][p][1] / cnt[(a, k)][p][0]; lg = lambda a, k, p: math.log(ler(a, k, p)); v = lambda a, k, p: (1 - ler(a, k, p)) / cnt[(a, k)][p][1]
print(f"Astra on the rotated surface code d = {args.d}, checkpoint '{args.ckpt}', seeds {seeds}; ratio = LER(sine) / LER(boxplus)\n")
print("total LER per rate (geometric mean over seeds; failures per seed in brackets)")
print("   p      blocks    sine                         boxplus                      ratio    MC 95% interval    pairs > 1   min failures")
for p in ps:
    n = cnt[("sine", seeds[0])][p][0]; per = lambda a: "[" + " ".join(str(cnt[(a, k)][p][1]) for k in seeds) + "]"
    mf = min(cnt[(a, k)][p][1] for a in ARMS for k in seeds)
    if p not in ok: print(f"  {p:.3f} {n:8d}    {per('sine'):28s} {per('boxplus'):28s} a model has no failure, no ratio"); continue
    gm = {a: math.exp(np.mean([lg(a, k, p) for k in seeds])) for a in ARMS}
    r = [lg("sine", k, p) - lg("boxplus", k, p) for k in seeds]; m = np.mean(r); se = math.sqrt(sum(v(a, k, p) for a in ARMS for k in seeds)) / K
    print(f"  {p:.3f} {n:8d}    {gm['sine']:.3e} {per('sine'):18s} {gm['boxplus']:.3e} {per('boxplus'):18s} {math.exp(m):6.3f}   [{math.exp(m - 1.96 * se):.3f}, {math.exp(m + 1.96 * se):.3f}]"
          f"     {sum(x > 0 for x in r)}/{K}       {mf}{'  (< 100)' if mf < 100 else ''}")
def welch(X, Y):
    va, vb = X.var(ddof=1) / K, Y.var(ddof=1) / K; sw = math.sqrt(va + vb)
    if sw <= 0: return ""
    df = (va + vb) ** 2 / (va ** 2 / (K - 1) + vb ** 2 / (K - 1)); t = stats.t.ppf(0.975, df); d = X.mean() - Y.mean()
    return f"   seeds [{math.exp(d - t * sw):.3f}, {math.exp(d + t * sw):.3f}] (Welch, df {df:.1f})"
if K >= 2:
    print(f"\nLER per rate over the {K} seeds: mean +- standard deviation; ratio between the geometric means with its 'seeds' interval;")
    print(f"the {K * K} pairs of a sine-trained and a boxplus-trained decoder (pairs with LER(sine) > LER(boxplus), smallest ratio)")
    print("   p      sine                     boxplus                  ratio" + "   95% interval".ljust(44) + "pairs > 1   smallest")
    for p in ok:
        y = {a: np.array([ler(a, k, p) for k in seeds]) for a in ARMS}; pr = [x / z for x in y["sine"] for z in y["boxplus"]]
        print(f"  {p:.3f}   " + "   ".join(f"{y[a].mean():.3e} +- {y[a].std(ddof=1):.2e}" for a in ARMS) + f"   {math.exp(np.log(y['sine']).mean() - np.log(y['boxplus']).mean()):6.3f}"
              + welch(np.log(y["sine"]), np.log(y["boxplus"])).ljust(44) + f"{sum(x > 1 for x in pr)}/{K * K}         {min(pr):.3f}")
def pooled(pl):
    r = np.array([[lg("sine", k, p) - lg("boxplus", k, p) for p in pl] for k in seeds]); m = r.mean()
    se = math.sqrt(sum(v(a, k, p) for a in ARMS for k in seeds for p in pl)) / r.size
    s = f"{math.exp(m):.3f}   MC [{math.exp(m - 1.96 * se):.3f}, {math.exp(m + 1.96 * se):.3f}]"
    if K >= 2: s += welch(np.array([np.mean([lg("sine", k, p) for p in pl]) for k in seeds]), np.array([np.mean([lg("boxplus", k, p) for p in pl]) for k in seeds]))
    return s + "   per seed " + " ".join(f"{math.exp(x):.3f}" for x in r.mean(1)) + f"   pairs > 1: {int((r > 0).sum())}/{r.size}"
print("\nratio sine/boxplus pooled over rates (geometric mean over rates and seeds)")
sets = [(f"all rates with failures, p {ok[-1]:g}-{ok[0]:g} (primary)", ok)] if ok else []
lo = [p for p in ok if p <= 0.06 + 1e-9]; hi = [p for p in ok if p > 0.06 + 1e-9]
if lo and hi: sets += [(f"p {hi[-1]:g}-{hi[0]:g}", hi), (f"p {lo[-1]:g}-{lo[0]:g}", lo)]
for name, pl in sets: print(f"  {name:44s} {pooled(pl)}")
print("\nfailure types (counts summed over seeds). flagged = the output does not satisfy the syndrome; unflagged = total - flagged")
print("   p      flagged share of sine failures   flagged rate: sine      boxplus     ratio      unflagged rate: sine      boxplus     ratio")
for p in ps:
    S = {a: [sum(cnt[(a, k)][p][i] for k in seeds) for i in range(3)] for a in ARMS}   # blocks, total, flagged
    f = {a: S[a][2] / S[a][0] for a in ARMS}; u = {a: (S[a][1] - S[a][2]) / S[a][0] for a in ARMS}
    rt = lambda x, y: f"{x / y:7.2f}" if y > 0 else "   -   "
    sh = f"{100 * S['sine'][2] / S['sine'][1]:5.1f}%" if S["sine"][1] else "   -  "
    print(f"  {p:.3f}   {sh:>8s} ({S['sine'][2]}/{S['sine'][1]})".ljust(42) + f"{f['sine']:.3e}   {f['boxplus']:.3e}  {rt(f['sine'], f['boxplus'])}            {u['sine']:.3e}   {u['boxplus']:.3e}  {rt(u['sine'], u['boxplus'])}")
if K >= 2:
    print(f"\nflagged and unflagged rate over the seeds, sine / boxplus: ratio between the geometric means; for the flagged rate also the {K * K} pairs")
    print("   p      flagged: ratio   pairs > 1   smallest      unflagged: ratio")
    for p in ps:   # every model has the same blocks at a rate, so ratios of counts are ratios of rates
        fl = {a: np.array([cnt[(a, k)][p][2] for k in seeds], float) for a in ARMS}; un = {a: np.array([cnt[(a, k)][p][1] for k in seeds], float) - fl[a] for a in ARMS}
        if min(c[a].min() for c in (fl, un) for a in ARMS) <= 0: print(f"  {p:.3f}   a model has no flagged or no unflagged failure, no ratio"); continue
        gm = lambda c: math.exp(np.log(c["sine"]).mean() - np.log(c["boxplus"]).mean()); pr = [x / z for x in fl["sine"] for z in fl["boxplus"]]
        print(f"  {p:.3f}   {gm(fl):10.2f}        {sum(x > 1 for x in pr)}/{K * K}     {min(pr):8.2f}        {gm(un):10.2f}")
print("\ntraining logs (validation: total LER on 1e4 blocks at p = 0.05 with the training number of iterations)")
logs = {}
for a in ARMS:
    for k in seeds:
        fn = os.path.join(args.models_dir, names[(a, k)] + "_log.json")
        if os.path.isfile(fn): logs[(a, k)] = json.load(open(fn))
if len(logs) == 2 * K:
    SAME = ("d", "n_iters", "n_node_features", "n_edge_features", "msg_net_size", "len_train_set", "max_samples", "batch_size", "lr", "weight_decay", "max_train_err_rate", "basis", "lr_step_samples")
    diff = [(a_, sorted({str(J["args"].get(a_)) for J in logs.values()})) for a_ in SAME if len({str(J["args"].get(a_)) for J in logs.values()}) > 1]
    print("   training arguments: identical in all runs (" + ", ".join(f"{a_} {logs[('sine', seeds[0])]['args'].get(a_)}" for a_ in ("n_iters", "len_train_set", "max_samples", "batch_size", "lr")) + ")" if not diff else f"   WARNING: training arguments differ between runs: {diff}")
    best = {key: min(e["ler_total"] for e in J["epochs"]) for key, J in logs.items()}; ref = max(best.values())
    thr = [2 * ref, 1.25 * ref]
    print("   arm      seed  epochs  best LER (epoch)   flagged at best   last LER   " + "   ".join(f"first epoch <= {t:.4f}" for t in thr) + "   min per epoch   peak GB")
    for a in ARMS:
        for k in seeds:
            E = logs[(a, k)]["epochs"]; y = np.array([e["ler_total"] for e in E]); i = int(y.argmin())
            fe = [(int(np.where(y <= t)[0][0]) + 1) if (y <= t).any() else None for t in thr]
            tm = np.mean([e.get("train_s", float("nan")) + e.get("eval_s", float("nan")) for e in E]) / 60; mem = max(e.get("gpu_mem_gb", 0.) for e in E)
            print(f"   {a:8s} {k:3d}   {len(E):4d}   {y[i]:.4f} ({i + 1:3d})      {E[i]['flagged']:.4f}            {y[-1]:.4f}     " + "   ".join(f"{str(x):>21s}" for x in fe) + f"   {tm:10.1f}    {mem:6.1f}")
    print(f"   thresholds: 2 and 1.25 times the larger of the best values ({ref:.4f}), so that every run reaches them")
else: print(f"   logs not found for every model in {args.models_dir}")
