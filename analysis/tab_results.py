# Results table as LaTeX: two tabulars (Astra, NBP4).
# Astra half: failure and block counts from analysis/out/astra_tables.txt (astra_tables.py); ratio between geometric means over
# three seeds, Welch 95% interval.
# NBP4 half (loss scale 1): simulator outputs; ratio between geometric means, 95% interval of the sampling error.
# Writes analysis/out/tab_results_body.tex.
import os, re, math, sys, numpy as np
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
from stats_util import load_fer, welch, sci, mc_ci
def sf3(x):
    """three significant digits from 1 upward, two decimals below 1; decimal rounding half up"""
    from decimal import Decimal, ROUND_HALF_UP
    d = 2 - int(math.floor(math.log10(abs(x)))) if x >= 1 else 2
    return str(Decimal(repr(round(x, 6))).quantize(Decimal(1).scaleb(-max(d, 0)), rounding=ROUND_HALF_UP))
def cell(r, lo, hi):
    print(f"   exact {r:.5f} [{lo:.5f}, {hi:.5f}]", file=sys.stderr)
    return f"{sf3(r)} [{sf3(lo)}, {sf3(hi)}]"
A = []
for line in open(OUT + "/astra_tables.txt").read().split("\n")[1:11]:
    c = line.split("|"); t = [x.strip() for x in c[0].split("&")]
    S = [int(a) / int(b) for a, b in re.findall(r"(\d+)/(\d+)", c[2])]; B = [int(a) / int(b) for a, b in re.findall(r"(\d+)/(\d+)", c[3])]
    assert len(S) == 3 and len(B) == 3
    assert sci(np.mean(S), np.std(S, ddof=1)) == t[1] and sci(np.mean(B), np.std(B, ddof=1)) == t[2], line[:40]
    A.append(f"{t[0]} & {t[1]} & {t[2]} & {cell(*welch(np.log(S), np.log(B)))} \\\\")
T = {"sine": "nbp4_L10_m198_it25_sine_seed%d", "box": "nbp4_L10_m198_it25_boxplus_seed%d"}
D = {a: [load_fer(t % k) for k in range(3)] for a, t in T.items()}
Nrows = []
for p in [round(0.02 + 0.01 * i, 2) for i in range(12)]:
    s = np.array([D["sine"][k][p][0] for k in range(3)]); b = np.array([D["box"][k][p][0] for k in range(3)])
    f = [D[a][k][p][1] for a in D for k in range(3)]; g, lo, hi, se = mc_ci(s / b, f)
    Nrows.append(f"{p:.2f} & {sci(s.mean(), s.std(ddof=1))} & {sci(b.mean(), b.std(ddof=1))} & {cell(g, lo, hi)} \\\\")
    if abs(p - 0.07) < 1e-9: Nrows.append("\\midrule")
def tab(title, rows):
    return "\n".join(["\\begin{tabular}[t]{@{}lccc@{}}", "\\toprule", "\\multicolumn{4}{c}{%s} \\\\" % title, "\\midrule",
                      "$p$ & sine & boxplus & ratio \\\\", " & & & [95\\% interval] \\\\", "\\midrule"] + rows + ["\\bottomrule", "\\end{tabular}"])
out = tab("Astra, $[[144,12,12]]$", A) + "\\hfill\n" + tab("NBP4, toric $[[200,2,10]]$", Nrows) + "\n"
open(OUT + "/tab_results_body.tex", "w").write(out); print(out)
