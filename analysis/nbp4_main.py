# NBP4, toric [[200,2,10]], loss scale 1, three seeds: numbers of the results table and of the text.
import math, numpy as np, sys
from stats_util import load_fer, welch, count_ci, sci
T = {"sine": "nbp4_L10_m198_it25_sine_seed%d", "box": "nbp4_L10_m198_it25_boxplus_seed%d"}
D = {a: [load_fer(t % k) for k in range(3)] for a, t in T.items()}
ps = [round(0.02 + 0.01 * i, 2) for i in range(12)]
F = {a: np.array([[D[a][k][p][0] for p in ps] for k in range(3)]) for a in D}
print("per-seed FER (rows = seeds)")
for a in D:
    for k in range(3): print(f" {a:5s} s{k} " + " ".join(f"{x:.5f}" for x in F[a][k]))
print("\np | sine mean+-sd | box mean+-sd | gm ratio | Welch seed CI | count CI (pooled failures) | seeds with box<sine")
for i, p in enumerate(ps):
    s, b = F["sine"][:, i], F["box"][:, i]; r, lo, hi = welch(np.log(s), np.log(b))
    fs = sum(D["sine"][k][p][1] for k in range(3)); ns = sum(D["sine"][k][p][4] for k in range(3))
    fb = sum(D["box"][k][p][1] for k in range(3)); nb = sum(D["box"][k][p][4] for k in range(3)); c = count_ci(fs, ns, fb, nb)
    print(f"{p:.2f} | {sci(s.mean(), s.std(ddof=1))} | {sci(b.mean(), b.std(ddof=1))} | {r:.3f} | [{lo:.3f}, {hi:.3f}] | {c[0]:.3f} [{c[1]:.3f}, {c[2]:.3f}] | {int((b < s).sum())}/3 | relsd {100*s.std(ddof=1)/s.mean():.1f} {100*b.std(ddof=1)/b.mean():.1f}")
def rng(name, idx):
    la = np.log(F["sine"][:, idx]).mean(1); lb = np.log(F["box"][:, idx]).mean(1); r, lo, hi = welch(la, lb)
    print(f"{name}: {r:.3f} [{lo:.3f}, {hi:.3f}] per seed " + " ".join(f"{math.exp(x - y):.3f}" for x, y in zip(la, lb)))
print(); rng("p 0.02-0.07", list(range(6))); rng("p 0.02-0.04", [0, 1, 2]); rng("p 0.05-0.07", [3, 4, 5]); rng("p 0.08-0.13", list(range(6, 12))); rng("p 0.08-0.09", [6, 7]); rng("p 0.10-0.13", [8, 9, 10, 11])
print("pairs box<sine: p<=0.07", int((F["box"][:, :6] < F["sine"][:, :6]).sum()), "of 18; p<=0.09", int((F["box"][:, :8] < F["sine"][:, :8]).sum()), "of 24; all", int((F["box"] < F["sine"]).sum()), "of 36")
print("min/max per-pair same-seed ratio p<=0.07:", (F["sine"][:, :6] / F["box"][:, :6]).min().round(3), (F["sine"][:, :6] / F["box"][:, :6]).max().round(3))
for a in D:
    f = sum(D[a][k][p][1] for k in range(3) for p in ps[:6]); u = sum(D[a][k][p][3] for k in range(3) for p in ps[:6])
    print(f"{a}: failures p<=0.07 {f}, unflagged {u}; failures per point min {min(D[a][k][p][1] for k in range(3) for p in ps)} max {max(D[a][k][p][1] for k in range(3) for p in ps)}; unflagged per point max {max(D[a][k][p][3] for k in range(3) for p in ps)}")
