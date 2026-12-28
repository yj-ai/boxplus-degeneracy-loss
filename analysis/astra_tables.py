# Astra [[144,12,12]]: numbers of the results table, the control table and the row-set table,
# from the count table printed by lowp_pool.py --allp (no model evaluation).
#   python analysis/astra_tables.py [count table, default analysis/out/astra_pool.txt]
import os, re, math, sys, numpy as np
from stats_util import welch, count_ci, sci
F = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "astra_pool.txt")
low, ref, sec = {}, {}, 0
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
P = [0.04, 0.05, 0.06, 0.08, 0.1, 0.12, 0.14, 0.16, 0.18, 0.2]
A = {"Sd": "sine_dense_astra", "Bd": "boxplus_dense", "Ss": "sine_sparse_astra", "Bs": "boxplus_sparse", "N": "noDeg"}
def kn(a, s, p):
    if (A[a], s, p) in low: k, n, _ = low[(A[a], s, p)]; return k, n
    return ref[(A[a], s, p)]
ler = lambda a, p: np.array([kn(a, s, p)[0] / kn(a, s, p)[1] for s in (0, 1, 2)])
W3 = lambda a, b, p: welch(np.log(ler(a, p)), np.log(ler(b, p)))
print("TABLE rows (dense = Gaussian-elimination row set): p & sine & boxplus & ratio [CI] | relsd% sine box | failures/blocks per seed")
for p in P:
    s, b = ler("Sd", p), ler("Bd", p); r, lo, hi = W3("Sd", "Bd", p)
    print(f"{p:.2f} & {sci(s.mean(), s.std(ddof=1))} & {sci(b.mean(), b.std(ddof=1))} & {r:.4g} [{lo:.4g}, {hi:.4g}] | {100*s.std(ddof=1)/s.mean():.1f} {100*b.std(ddof=1)/b.mean():.1f} | S " + " ".join("%d/%d" % kn("Sd", k, p) for k in range(3)) + " | B " + " ".join("%d/%d" % kn("Bd", k, p) for k in range(3)))
print("\nper-seed LER dense"); 
for p in P[:3]: print(f" {p:.2f} sine " + " ".join(f"{x:.4e}" for x in ler("Sd", p)) + " | box " + " ".join(f"{x:.4e}" for x in ler("Bd", p)))
print("\nseparation min sine / max box (dense; nine pairs): " + "; ".join(f"{p:.2f}: {ler('Sd', p).min() / ler('Bd', p).max():.3f}" for p in P))
print("separation sparse: " + "; ".join(f"{p:.2f}: {ler('Ss', p).min() / ler('Bs', p).max():.3f}" for p in P))
print("separation six vs six: " + "; ".join(f"{p:.2f}: {min(ler('Sd', p).min(), ler('Ss', p).min()) / max(ler('Bd', p).max(), ler('Bs', p).max()):.3f}" for p in P))
print("\nrow sets: p | S/B dense | S/B sparse | B sparse/dense | S sparse/dense")
for p in P:
    print(f"{p:.2f} | " + " | ".join("%.3f [%.3f, %.3f]" % W3(x, y, p) for x, y in (("Sd", "Bd"), ("Ss", "Bs"), ("Bs", "Bd"), ("Ss", "Sd"))))
print("\npooled counts (sampling error only), dense: " + "; ".join(f"{p:.2f}: %d/%d vs %d/%d -> %.2f [%.2f, %.2f]" % ((lambda fs, ns, fb, nb: (fs, ns, fb, nb) + count_ci(fs, ns, fb, nb))(*[sum(kn(a, s, p)[i] for s in range(3)) for a in ("Sd", "Bd") for i in (0, 1)])) for p in P[:4]))
rng = [0.06, 0.08, 0.1, 0.12, 0.14]
L = lambda a: np.array([np.mean([math.log(kn(a, s, p)[0] / kn(a, s, p)[1]) for p in rng]) for s in range(3)])
print("\ncontrols, ratio over p 0.06-0.14: sine/box %.3f [%.3f, %.3f]; none/box %.3f [%.3f, %.3f]; sine/none %.3f [%.3f, %.3f]" % (welch(L("Sd"), L("Bd")) + welch(L("N"), L("Bd")) + welch(L("Sd"), L("N"))))
for a in ("N", "Sd", "Bd"): x = ler(a, 0.06); print(f" LER at 0.06 {a}: {x.mean():.5f} +- {x.std(ddof=1):.5f}  per seed " + " ".join(f"{v:.5f}" for v in x) + "  blocks " + " ".join(str(kn(a, s, 0.06)[1]) for s in range(3)))
print("none arm rates available:", sorted(p for (a, s, p) in list(low) + list(ref) if a == "noDeg" and s == 0))
