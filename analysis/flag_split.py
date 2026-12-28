"""Flagged / unflagged split of the [[144,12,12]] test failures per arm and rate. Run from astra/.
   python ../analysis/flag_split.py            (reads results_deg/ and results_deg_lowp/, writes nothing)
flagged   = the output does not reproduce the syndrome after the last iteration (column 'flagged' of bb_test_deg.py)
unflagged = the syndrome is reproduced and the residual is a nontrivial logical operator (column 'unflagged'); flagged + unflagged = ler_total
p 0.04 and 0.05: pooled chunks of results_deg_lowp/ when the arm is there, else the 1e5-block test of results_deg/.
Ratios: ratio of geometric means over the seeds, Welch t interval on the per-seed log rate (pooled counts when a seed has a zero count)."""
import glob, json, math, os, re
import numpy as np
from scipy import stats
PAT = re.compile(r"BB_n144_k12_d12_(.+)_seed(\d+)_it30_p0\.18_n20000_best_200itr\.json$")
cnt = {}  # (arm, seed, p) -> [blocks, flagged, unflagged]
for fn in sorted(glob.glob("results_deg/*_best_200itr.json")):
    m = PAT.search(os.path.basename(fn))
    if not m: continue
    j = json.load(open(fn)); n = j["args"]["n_test"]
    for r in j["rows"]: cnt[(m.group(1), int(m.group(2)), round(r[0], 4))] = [n, round(r[2] * n), round(r[4] * n)]
low = {}
for pd in sorted(glob.glob("results_deg_lowp/p*")):
    p = round(float(os.path.basename(pd)[1:]), 4)
    for fn in sorted(glob.glob(os.path.join(pd, "c*", "*_best_200itr.json"))):
        m = PAT.search(os.path.basename(fn))
        if not m: continue
        j = json.load(open(fn)); n = j["args"]["n_test"]; r = j["rows"][0]
        e = low.setdefault((m.group(1), int(m.group(2)), p), [0, 0, 0]); e[0] += n; e[1] += round(r[2] * n); e[2] += round(r[4] * n)
cnt.update(low)
ARMS = ["noDeg", "sine_dense_astra", "boxplus_dense", "sine_sparse_astra", "boxplus_sparse"]
PS = sorted({k[2] for k in cnt})

def rates(arm, p, col):  # per-seed rate list, pooled count, pooled blocks
    ks = sorted(k for k in cnt if k[0] == arm and k[2] == p)
    return [cnt[k][col] / cnt[k][0] for k in ks], sum(cnt[k][col] for k in ks), sum(cnt[k][0] for k in ks)

def ratio(num, den, p, col):
    a, ka, na = rates(num, p, col); b, kb, nb = rates(den, p, col)
    if not a or not b: return "      n/a"
    if min(a) > 0 and min(b) > 0 and len(a) > 1 and len(b) > 1:
        la, lb = np.log(a), np.log(b); d = la.mean() - lb.mean(); va, vb = la.var(ddof=1) / len(a), lb.var(ddof=1) / len(b); se = math.sqrt(va + vb)
        df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)); t = stats.t.ppf(0.975, df)
        return f"{math.exp(d):7.2f} [{math.exp(d - t * se):6.2f},{math.exp(d + t * se):7.2f}]"
    if ka == 0 or kb == 0: return f"  pooled {ka}/{na} vs {kb}/{nb}"
    d = math.log(ka / na) - math.log(kb / nb); se = math.sqrt(1 / ka + 1 / kb)
    return f"{math.exp(d):7.2f} ({math.exp(d - 1.96 * se):6.2f},{math.exp(d + 1.96 * se):7.2f}) pooled"

print("# T1 mean rate over the seeds: flagged / unflagged / flagged share of the failures / wrong coset given a syndrome-consistent output; blocks pooled")
for arm in ARMS:
    print(arm)
    for p in PS:
        f, kf, n = rates(arm, p, 1); u, ku, _ = rates(arm, p, 2)
        if not f: continue
        cond = [uu / (1 - ff) for uu, ff in zip(u, f)]
        print(f"  p={p:<5g} flagged {np.mean(f):.3e} +- {np.std(f, ddof=1):.1e}   unflagged {np.mean(u):.3e} +- {np.std(u, ddof=1):.1e}   flagged share {kf / max(kf + ku, 1):.3f}"
              f"   coset error given convergence {np.mean(cond):.3e}   counts F {kf} U {ku} in {n}   per-seed U {[round(x * 1e5, 2) for x in u]} e-5")
for num, den in [("sine_dense_astra", "boxplus_dense"), ("noDeg", "boxplus_dense"), ("sine_sparse_astra", "boxplus_sparse"), ("sine_dense_astra", "noDeg")]:
    print(f"\n# T2 {num} / {den}: ratio of flagged rates | ratio of unflagged rates | removed flagged failures that reappear as unflagged (mean rates)")
    for p in PS:
        f1, _, _ = rates(num, p, 1); f2, _, _ = rates(den, p, 1); u1, _, _ = rates(num, p, 2); u2, _, _ = rates(den, p, 2)
        if not f1 or not f2: continue
        dF = np.mean(f1) - np.mean(f2); dU = np.mean(u2) - np.mean(u1)
        print(f"  p={p:<5g} flagged {ratio(num, den, p, 1)}   unflagged {ratio(num, den, p, 2)}   dF {dF:+.3e} dU {dU:+.3e} dU/dF {dU / dF if dF else float('nan'):+.3f}")
