"""Further statistics of the Astra comparison, from the count table printed by lowp_pool.py --allp (no model evaluation).
   python analysis/extra_stats.py analysis/out/astra_pool.txt"""
import re, math, sys
import numpy as np
from scipy import stats
F = sys.argv[1]
low = {}; ref = {}
sec = 0
for line in open(F):
    if line.startswith("# per arm"): sec = 1
    if line.startswith("# every point"): sec = 2
    if line.startswith("# ratios on those"): sec = 3
    if sec == 0:
        m = re.match(r"(\S+)\s+(\d)\s+([\d.]+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s", line)
        if m: low[(m.group(1), int(m.group(2)), float(m.group(3)))] = (int(m.group(6)), int(m.group(5)), int(m.group(7)))
    if sec == 2:
        m = re.match(r"(\S+)\s+p=\s*([\d.]+)\s+(.*)", line)
        if m:
            for s, k, n in re.findall(r"s(\d):\s*(\d+)/(\d+)", m.group(3)): ref[(m.group(1), int(s), float(m.group(2)))] = (int(k), int(n))
P = [0.2, 0.18, 0.16, 0.14, 0.12, 0.1, 0.08, 0.06, 0.05, 0.04]
def kn(arm, s, p):
    if (arm, s, p) in low: k, n, _ = low[(arm, s, p)]; return k, n
    return ref[(arm, s, p)]
def ler(arm, p): return np.array([kn(arm, s, p)[0] / kn(arm, s, p)[1] for s in (0, 1, 2)])
def welch(a, b):
    la, lb = np.log(a), np.log(b); d = la.mean() - lb.mean(); va, vb = la.var(ddof=1) / len(a), lb.var(ddof=1) / len(b); se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)); t = stats.t.ppf(0.975, df)
    return math.exp(d), math.exp(d - t * se), math.exp(d + t * se), df
A = {"Sd": "sine_dense_astra", "Bd": "boxplus_dense", "Ss": "sine_sparse_astra", "Bs": "boxplus_sparse", "N": "noDeg"}
print("# T1 LER mean +- sd over 3 seeds (p 0.04 and 0.05: evaluation with at least 100 failures per model)")
print("    p   " + "".join(f"{A[k]:>26s}" for k in ("Sd", "Bd", "Ss", "Bs")))
for p in P:
    print(f"{p:5g}   " + "".join(f"{ler(A[k], p).mean():13.4e} +- {ler(A[k], p).std(ddof=1):8.2e}" for k in ("Sd", "Bd", "Ss", "Bs")))
print("\n# T2 ratios of geometric means with seed-based 95 % intervals (Welch on log LER)")
print("    p   sine/boxplus dense         sine/boxplus sparse        boxplus sparse/dense       sine sparse/dense          sine/boxplus, both bases averaged per seed")
for p in P:
    cells = []
    for x, y in (("Sd", "Bd"), ("Ss", "Bs"), ("Bs", "Bd"), ("Ss", "Sd")):
        r, lo, hi, df = welch(ler(A[x], p), ler(A[y], p)); cells.append(f"{r:6.3f} [{lo:6.3f},{hi:7.3f}]")
    s2 = np.exp((np.log(ler(A["Sd"], p)) + np.log(ler(A["Ss"], p))) / 2); b2 = np.exp((np.log(ler(A["Bd"], p)) + np.log(ler(A["Bs"], p))) / 2)
    r, lo, hi, df = welch(s2, b2); cells.append(f"{r:6.3f} [{lo:6.3f},{hi:7.3f}] df {df:.1f}")
    print(f"{p:5g}   " + "   ".join(cells))
print("\n# T3 separation: smallest sine LER over seeds / largest boxplus LER over seeds (above 1 = every sine model worse than every boxplus model)")
for p in P:
    print(f"{p:5g}   dense {ler(A['Sd'], p).min() / ler(A['Bd'], p).max():7.3f}   sparse {ler(A['Ss'], p).min() / ler(A['Bs'], p).max():7.3f}   six sine vs six boxplus {min(ler(A['Sd'], p).min(), ler(A['Ss'], p).min()) / max(ler(A['Bd'], p).max(), ler(A['Bs'], p).max()):7.3f}")
print("\n# T4 sampling error only (binomial): pooled counts, ratio and 95 % interval; standard error of one model-pair log-ratio")
for p in (0.04, 0.05, 0.06):
    for x, y in (("Sd", "Bd"), ("Ss", "Bs")):
        ks = sum(kn(A[x], s, p)[0] for s in (0, 1, 2)); ns = sum(kn(A[x], s, p)[1] for s in (0, 1, 2)); kb = sum(kn(A[y], s, p)[0] for s in (0, 1, 2)); nb = sum(kn(A[y], s, p)[1] for s in (0, 1, 2))
        r = (ks / ns) / (kb / nb); se = math.sqrt(1 / ks - 1 / ns + 1 / kb - 1 / nb)
        pair = [math.sqrt(1 / kn(A[x], s, p)[0] + 1 / kn(A[y], t, p)[0]) for s in (0, 1, 2) for t in (0, 1, 2)]
        print(f"{p:5g} {A[x]:18s}/{A[y]:15s} pooled {ks}/{ns} vs {kb}/{nb}: ratio {r:6.2f} [{r * math.exp(-1.96 * se):6.2f}, {r * math.exp(1.96 * se):6.2f}]; se of one pair log-ratio {min(pair):.3f} to {max(pair):.3f}; boxplus failures per model {[kn(A[y], s, p)[0] for s in (0, 1, 2)]}")
print("\n# T5 standard errors of the first test (1e5 blocks): se of one pair log-ratio, dense arms")
for p in (0.08, 0.06, 0.05, 0.04):
    pair = [math.sqrt(1 / ref[(A['Sd'], s, p)][0] + 1 / ref[(A['Bd'], t, p)][0]) for s in (0, 1, 2) for t in (0, 1, 2)]
    print(f"{p:5g}  {min(pair):.3f} to {max(pair):.3f}; boxplus failures {[ref[(A['Bd'], s, p)][0] for s in (0, 1, 2)]}")
print("\n# T6 no-term arm: ratios to boxplus dense / sparse and of sine to no term")
for p in P:
    if (A["N"], 0, p) not in ref: continue
    cells = []
    for x, y in (("N", "Bd"), ("N", "Bs"), ("Sd", "N"), ("Ss", "N")):
        r, lo, hi, df = welch(ler(A[x], p), ler(A[y], p)); cells.append(f"{x}/{y} {r:6.3f} [{lo:6.3f},{hi:7.3f}]")
    print(f"{p:5g}   " + "   ".join(cells))
