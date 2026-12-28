# Shared helpers of the table scripts: reader of the simulator outputs, ratio intervals, number format.
import math, os, numpy as np
from scipy import stats
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = os.path.join(ROOT, "nbp4", "training_results", "deg", "")

def load_fer(tag, fn="simdir/fer_it25_ep00.1.txt"):
    """NBP4 simulator output -> {p: (FER, failures, flagged, unflagged, blocks)}"""
    rows = [l.split() for l in open(N + tag + "/" + fn) if l.strip() and l.strip()[0].isdigit()]
    return {round(float(r[0]), 2): (float(r[1]), int(float(r[4])), int(float(r[5])), int(float(r[6])), int(float(r[7]))) for r in rows}

def welch(la, lb):
    """ratio of geometric means exp(mean la - mean lb) with Welch 95% interval; la, lb = per-seed log values"""
    la, lb = np.asarray(la, float), np.asarray(lb, float); d = la.mean() - lb.mean()
    va, vb = la.var(ddof=1) / len(la), lb.var(ddof=1) / len(lb); se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(la) - 1) + vb ** 2 / (len(lb) - 1)); t = stats.t.ppf(0.975, df)
    return math.exp(d), math.exp(d - t * se), math.exp(d + t * se)

def count_ci(fa, na, fb, nb):
    """ratio of pooled failure rates (fa/na)/(fb/nb) with 95% interval from the counts (log-normal approximation)"""
    r = (fa / na) / (fb / nb); se = math.sqrt(1 / fa - 1 / na + 1 / fb - 1 / nb)
    return r, r * math.exp(-1.96 * se), r * math.exp(1.96 * se)

def sci(m, s):
    """mean +- sd as LaTeX: three decimals from 0.07 upward, scientific notation below"""
    if m >= 0.07: return f"${m:.3f}\\pm{s:.3f}$"
    e = math.floor(math.log10(m)); return f"$({m / 10 ** e:.2f}\\pm{s / 10 ** e:.2f})\\times10^{{{e}}}$"

def mc_ci(per_seed_ratios, failures):
    """geometric mean g of the per-seed ratios with the 95% interval of its sampling error: standard error of log g
    from the failure counts f of the 2 x K decoders, se = sqrt(sum 1/f)/K; g*exp(+-1.96 se)"""
    k = len(per_seed_ratios); g = math.exp(np.mean(np.log(per_seed_ratios))); se = math.sqrt(sum(1.0 / f for f in failures)) / k
    return g, g * math.exp(-1.96 * se), g * math.exp(1.96 * se), se
