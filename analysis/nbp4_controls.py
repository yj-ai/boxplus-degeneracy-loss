# NBP4, toric [[200,2,10]]: row-set ablation, second row set, loss-scale sweep of the boxplus loss, NOBP4 (from the simulator outputs).
import sys, math, numpy as np
from stats_util import load_fer, welch, count_ci, mc_ci
ps = [round(0.02 + 0.01 * i, 2) for i in range(12)]; lo, hi = ps[:6], ps[6:]
T = {"S": "nbp4_L10_m198_it25_sine_seed%d", "B": "nbp4_L10_m198_it25_boxplus_seed%d",
     "SH": "nbp4_L10_m198_it25_sine_rowsH_seed%d", "BH": "nbp4_L10_m198_it25_boxplus_rowsH_seed%d",
     "SL": "nbp4_L10_m198_it25_sine_rowsL_seed%d", "BL": "nbp4_L10_m198_it25_boxplus_rowsL_seed%d",
     "S2": "nbp4_L10_m198_it25_sine_basisHL_seed%d", "B2": "nbp4_L10_m198_it25_boxplus_basisHL_seed%d",
     "B0.1": "nbp4_L10_boxplus_s0.1_seed%d", "B0.38": "nbp4_L10_boxplus_scaled_seed%d", "B3": "nbp4_L10_boxplus_s3_seed%d"}
D = {a: [load_fer(t % k) for k in range(3)] for a, t in T.items()}
for a, v in D.items(): assert all(len(x) == 12 for x in v), a
L = lambda a, pl: np.array([np.mean([math.log(D[a][k][p][0]) for p in pl]) for k in range(3)])
G = lambda a, pl: math.exp(L(a, pl).mean())
R = lambda a, b, pl: "%.3f [%.3f, %.3f]" % welch(L(a, pl), L(b, pl)) + "  per seed " + " ".join(f"{math.exp(x - y):.3f}" for x, y in zip(L(a, pl), L(b, pl)))
print("geometric-mean FER over p<=0.07 (3 seeds): " + "; ".join(f"{a} {G(a, lo):.5f}" for a in D))
print("\nrow sets, p<=0.07")
for a, b in (("S", "B"), ("SH", "BH"), ("SL", "BL"), ("BH", "B"), ("BL", "B"), ("SH", "S"), ("SL", "S")): print(f"  {a:3s}/{b:3s} {R(a, b, lo)}")
print("\nsecond row set (102 rows per type), p<=0.07")
for a, b in (("S2", "B2"), ("B2", "B"), ("S2", "S")): print(f"  {a:3s}/{b:3s} {R(a, b, lo)}")
print("  seed-rate pairs with boxplus below sine, second set, p<=0.07: %d of 18" % sum(D["B2"][k][p][0] < D["S2"][k][p][0] for k in range(3) for p in lo))
print("\nboxplus loss scale, p<=0.07: FER, ratio sine(scale 1)/boxplus(scale), ratio to boxplus scale 1")
for a in ("B0.1", "B0.38", "B", "B3"): print(f"  {a:6s} {G(a, lo):.5f}  S/x {R('S', a, lo)}   x/B {R(a, 'B', lo)}")
x = [G(a, lo) for a in ("B0.1", "B0.38", "B", "B3")]; print("  max/min boxplus FER over scales: %.3f" % (max(x) / min(x)))
print("\nper-rate geometric-mean FER, row sets (p = 0.02..0.07):")
for a in ("S", "B", "SH", "BH", "SL", "BL", "S2", "B2"): print(f"  {a:3s} " + " ".join(f"{G(a, [p]):.5f}" for p in lo))
print("\nfailures and unflagged, p<=0.07 pooled: " + "; ".join(f"{a} {sum(D[a][k][p][1] for k in range(3) for p in lo)}/{sum(D[a][k][p][3] for k in range(3) for p in lo)}" for a in D))
# NOBP4
Tn = {"S": "nobp4_L10_m600_it18_sine_seed%d", "B": "nobp4_L10_m600_it18_boxplus_seed%d"}
Dn = {a: [load_fer(t % k, "simdir/fer_it18_ep00.45.txt") for k in range(3)] for a, t in Tn.items()}
Ln = lambda a, pl: np.array([np.mean([math.log(Dn[a][k][p][0]) for p in pl]) for k in range(3)])
tr = [0.06, 0.07, 0.08, 0.09, 0.1, 0.11]
print("\nNOBP4 (3 seeds): rates", sorted(Dn["S"][0]))
for name, pl in (("p 0.02-0.13", ps), ("p 0.06-0.11 (training rates)", tr), ("p<=0.07", lo)):
    print(f"  sine/boxplus {name}: %.3f [%.3f, %.3f]" % welch(Ln("S", pl), Ln("B", pl)) + "  per seed " + " ".join(f"{math.exp(x - y):.3f}" for x, y in zip(Ln("S", pl), Ln("B", pl))))
print("  per-rate geometric-mean FER sine: " + " ".join(f"{math.exp(Ln('S', [p]).mean()):.5f}" for p in ps))
print("  per-rate geometric-mean FER box : " + " ".join(f"{math.exp(Ln('B', [p]).mean()):.5f}" for p in ps))
print("  per-rate ratio: " + " ".join(f"{math.exp(Ln('S', [p]).mean() - Ln('B', [p]).mean()):.3f}" for p in ps))
for a in Dn: f = sum(Dn[a][k][p][1] for k in range(3) for p in ps); fl = sum(Dn[a][k][p][2] for k in range(3) for p in ps); print(f"  NOBP4 {a}: failures {f}, flagged {fl} ({100 * fl / f:.1f}%), unflagged {f - fl}")
for a in Dn: f = sum(Dn[a][k][p][1] for k in range(3) for p in tr); fl = sum(Dn[a][k][p][2] for k in range(3) for p in tr); print(f"  NOBP4 {a} training rates: failures {f}, flagged {fl} ({100 * fl / f:.1f}%)")
