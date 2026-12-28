"""Pools the chunked low-rate evaluation written by run_eval_lowp.sh and prints counts, LER and 95 % intervals. Run from astra/.
   python ../analysis/lowp_pool.py                         low-rate points in results_deg_lowp/ (all arms found there)
   python ../analysis/lowp_pool.py --allp                  also every point of the 1e5-block results in results_deg/ (counts + Wilson intervals)
  options: --root DIR  --ref DIR  --arms "a b ..."  --pairs "num/den num/den ..."
LER = total logical error rate (column ler_total of bb_test_deg.py); failures = round(LER * blocks).
Intervals: Wilson score interval per model (sampling error of one model); seed-based intervals of a ratio use the per-seed log LER (Welch t)."""
import argparse, glob, json, math, os, re, sys
import numpy as np
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="results_deg_lowp"); ap.add_argument("--ref", default="results_deg"); ap.add_argument("--allp", action="store_true")
ap.add_argument("--arms", default=""); ap.add_argument("--pairs", default="sine_dense_astra/boxplus_dense sine_sparse_astra/boxplus_sparse boxplus_sparse/boxplus_dense sine_sparse_astra/sine_dense_astra")
args = ap.parse_args()
PAT = re.compile(r"BB_n144_k12_d12_(.+)_seed(\d+)_it30_p0\.18_n20000_best_200itr\.json$")

def wilson(k, n, z=1.959964):
    if n == 0: return (float("nan"),) * 2
    ph = k / n; den = 1 + z * z / n; c = (ph + z * z / (2 * n)) / den; h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)

def ref_rows(d):  # {(arm, seed, p): (failures, blocks)} of a plain result folder
    out = {}
    for fn in sorted(glob.glob(os.path.join(d, "*_best_200itr.json"))):
        m = PAT.search(os.path.basename(fn))
        if not m: continue
        j = json.load(open(fn)); n = j["args"]["n_test"]
        for r in j["rows"]: out[(m.group(1), int(m.group(2)), round(r[0], 4))] = (round(r[3] * n), n)
    return out

def ratio_line(num, den, p, per):  # per[(arm, p)] = list of (seed, failures, blocks)
    a, b = per.get((num, p), []), per.get((den, p), [])
    if not a or not b: return None
    la = np.log([k / n for _, k, n in a if k > 0]); lb = np.log([k / n for _, k, n in b if k > 0])
    if len(la) != len(a) or len(lb) != len(b): return f"{num}/{den}  p={p}: a model with zero failures, no ratio"
    d = la.mean() - lb.mean(); ka, kb = sum(k for _, k, _ in a), sum(k for _, k, _ in b)
    s = f"{num} / {den}  p={p:g}: ratio of geometric means {math.exp(d):7.3f}"
    if len(la) > 1 and len(lb) > 1:
        va, vb = la.var(ddof=1) / len(la), lb.var(ddof=1) / len(lb); se = math.sqrt(va + vb)
        df = (va + vb) ** 2 / (va ** 2 / (len(la) - 1) + vb ** 2 / (len(lb) - 1)) if se > 0 else 1
        t = stats.t.ppf(0.975, df); s += f"  seed-based 95 % [{math.exp(d - t * se):.3f}, {math.exp(d + t * se):.3f}] (df {df:.1f})"
    return s + f"  | failures {ka} vs {kb}"

ref = ref_rows(args.ref) if os.path.isdir(args.ref) else {}
low = {}  # (arm, seed, p) -> [failures, blocks, chunks, flagged failures]
for pd in sorted(glob.glob(os.path.join(args.root, "p*"))):
    p = round(float(os.path.basename(pd)[1:]), 4)
    for fn in sorted(glob.glob(os.path.join(pd, "c*", "*_best_200itr.json"))):
        m = PAT.search(os.path.basename(fn))
        if not m: continue
        j = json.load(open(fn)); n = j["args"]["n_test"]; r = j["rows"][0]
        e = low.setdefault((m.group(1), int(m.group(2)), p), [0, 0, 0, 0]); e[0] += round(r[3] * n); e[1] += n; e[2] += 1; e[3] += round(r[2] * n)
arms = args.arms.split() or sorted({k[0] for k in low})
ps = sorted({k[2] for k in low})
print(f"# low-p evaluation pooled from {args.root}/ (stop rule: chunks until the failures of a point reach the target)")
print(f"{'arm':20s} seed     p  chunks    blocks  failures  flagged        LER   Wilson 95 % interval      | first 1e5-block test: failures")
per = {}
for arm in arms:
    for p in ps:
        for seed in sorted({k[1] for k in low if k[0] == arm and k[2] == p}):
            k, n, c, fl = low[(arm, seed, p)]; lo, hi = wilson(k, n); per.setdefault((arm, p), []).append((seed, k, n))
            old = ref.get((arm, seed, p)); olds = f"{old[0]} / {old[1]}" if old else "-"
            print(f"{arm:20s} {seed:4d} {p:5g} {c:7d} {n:9d} {k:9d} {fl:8d} {k / n:10.3e}   [{lo:.3e}, {hi:.3e}]   | {olds}")
print("\n# per arm: mean +- sd over the seeds, geometric mean, pooled counts")
for arm in arms:
    for p in ps:
        v = per.get((arm, p), [])
        if not v: continue
        l = np.array([k / n for _, k, n in v]); K = sum(k for _, k, _ in v); N = sum(n for _, _, n in v); lo, hi = wilson(K, N)
        sd = l.std(ddof=1) if len(l) > 1 else float("nan"); gm = math.exp(np.log(l).mean()) if (l > 0).all() else float("nan")
        print(f"{arm:20s} p={p:5g}  seeds {len(l)}  mean {l.mean():.3e} +- {sd:.2e}  geometric mean {gm:.3e}  pooled {K}/{N} = {K / N:.3e} [{lo:.3e}, {hi:.3e}]  min failures per model {min(k for _, k, _ in v)}")
print("\n# ratios")
for pr in args.pairs.split():
    num, den = pr.split("/")
    for p in ps:
        s = ratio_line(num, den, p, per)
        if s: print(s)
if args.allp:
    print(f"\n# every point of {args.ref}/ (fixed block count per point): failures per seed and Wilson 95 % interval of the LER")
    rarms = args.arms.split() or sorted({k[0] for k in ref}); perr = {}
    for arm in rarms:
        for p in sorted({k[2] for k in ref if k[0] == arm}, reverse=True):
            seeds = sorted({k[1] for k in ref if k[0] == arm and k[2] == p}); cells = []
            for s_ in seeds:
                k, n = ref[(arm, s_, p)]; lo, hi = wilson(k, n); perr.setdefault((arm, p), []).append((s_, k, n)); cells.append(f"s{s_}: {k:6d}/{n} {k / n:.3e} [{lo:.2e}, {hi:.2e}]")
            print(f"{arm:20s} p={p:5g}  " + "   ".join(cells))
    print("\n# ratios on those points")
    for pr in args.pairs.split():
        num, den = pr.split("/")
        for p in sorted({k[1] for k in perr if k[0] == num}, reverse=True):
            s = ratio_line(num, den, p, perr)
            if s: print(s)
