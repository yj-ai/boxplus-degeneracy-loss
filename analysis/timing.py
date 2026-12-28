"""Training time, from the files written by run_timing.sh. Run from astra/.
   Astra   : seconds per epoch (2e4 training patterns and the validation pass on 1e3 blocks) = differences of the cumulative
             time_s in <tag>_log.json; the first epoch (start-up) is dropped; mean +- sd over the runs of an arm (per-run means).
             Time to the validation target: epochs to the first validation LER <= 0.1 in the main training logs (3 seeds)
             times the measured seconds per epoch.
   NBP4    : seconds per batch = (t at batch B1 - t at batch B0) / (B1 - B0) from the times printed in <tag>.train.log
             (B0 = 10, B1 = the last batch; whole seconds; the evaluation after the last batch is not included).
             Arms: sine = the released loss code (Python loop over the blocks of a batch), sinevec = the same function
             vectorized over the batch like the boxplus term, boxplus.
   python ../analysis/timing.py
   Options for other files: --astra_glob, --first_epochs, --nbp_glob, --nbp_b0, --nbp_b1, --main_logs, --target."""
import argparse, ast, glob, json, math, os, re
import numpy as np
N0 = "../nbp4/training_results/timing/"
ap = argparse.ArgumentParser()
ap.add_argument("--astra_glob", default="trained_models_deg_timing/timing_*_log.json")
ap.add_argument("--first_epochs", type=int, default=0, help="use only the first N epochs of each log (0 = all)")
ap.add_argument("--nbp_glob", default=N0 + "t_*_r*.train.log")
ap.add_argument("--nbp_b0", type=int, default=10); ap.add_argument("--nbp_b1", type=int, default=0, help="0 = the last printed batch")
ap.add_argument("--main_logs", default="trained_models_deg_shuff/BB_n144_k12_d12_%s_seed%d_it30_p0.18_n20000_log.json")
ap.add_argument("--target", type=float, default=0.1)
args = ap.parse_args()
ms = lambda v: (f"{np.mean(v):.3f} +- {np.std(v, ddof=1):.3f}" if len(v) > 1 else f"{np.mean(v):.3f} (one run)")
OUT = {}

# Astra: seconds per epoch
print("=== Astra [[144,12,12]]: seconds per epoch (training on 2e4 patterns and the validation pass)")
fs = sorted(glob.glob(args.astra_glob)); T = {}
for f in fs:
    J = json.load(open(f)); a = J["args"] if isinstance(J["args"], dict) else ast.literal_eval(J["args"])
    t = [e["time_s"] for e in J["epochs"]]; t = t[:args.first_epochs] if args.first_epochs else t
    if len(t) < 3: print(f"  [skipped, fewer than 3 epochs] {os.path.basename(f)}"); continue
    d = np.diff(t); arm = a["loss"]; T.setdefault(arm, []).append(d)
    notes = [f"{k}={a[k]}" for k in ("grad_log_every", "resume") if a.get(k)] + (["resumed"] if J.get("resumed") else [])
    notes += [f"{k}={a.get(k)}" for k, v in (("basis", "dense"), ("batch_size", 64), ("len_train_set", 20000), ("d", 12)) if a.get(k) != v]
    print(f"  {os.path.basename(f)[:52]:52s} loss {arm:8s} first epoch {t[0]:6.1f} (dropped)  next {len(d)}: " + " ".join(f"{x:.1f}" for x in d[:8]) + (" ..." if len(d) > 8 else "")
          + ("   [NOTE " + ", ".join(notes) + "]" if notes else ""))
if not T: print("  no file matches", args.astra_glob)
for arm in ("none", "sine", "boxplus"):
    if arm in T:
        runs = [float(np.mean(d)) for d in T[arm]]; allv = np.concatenate(T[arm]); OUT["A_" + arm] = runs
        print(f"  {arm:8s} {ms(runs)} s per epoch over {len(runs)} run(s)   per run " + " ".join(f"{x:.2f}" for x in runs) + f"   all epochs: median {np.median(allv):.2f}, min {allv.min():.2f}, max {allv.max():.2f}")
def ratio(key_a, key_b, label):
    if key_a in OUT and key_b in OUT:
        a, b = OUT[key_a], OUT[key_b]; r = np.mean(a) / np.mean(b)
        per = " ".join(f"{x / y:.3f}" for x, y in zip(a, b)) if len(a) == len(b) else ""
        print(f"  ratio {label:34s} {r:.3f}" + (f"   per repetition {per}" if per else "")); return r
xA = ratio("A_boxplus", "A_sine", "boxplus / sine"); ratio("A_boxplus", "A_none", "boxplus / none"); ratio("A_sine", "A_none", "sine / none")
print(f"\n  epochs to the first validation LER <= {args.target} (main training logs, 1e3 validation blocks at p = 0.08)")
EP = {}
for arm in ("boxplus_dense", "sine_dense_astra"):
    v = []
    for s in (0, 1, 2):
        f = args.main_logs % (arm, s)
        if not os.path.isfile(f): continue
        y = np.array([e["ler_total"] for e in json.load(open(f))["epochs"]]); v.append(int(np.where(y <= args.target)[0][0]) + 1 if (y <= args.target).any() else None)
    EP[arm] = v; print(f"  {arm:18s} per seed {v}" + (f"   {np.mean(v):.1f} +- {np.std(v, ddof=1):.1f}" if v and None not in v and len(v) > 1 else ""))
b, s_ = EP.get("boxplus_dense"), EP.get("sine_dense_astra")
if b and s_ and None not in b + s_ and len(b) == len(s_):
    rg = math.exp(np.mean([math.log(x / y) for x, y in zip(s_, b)])); rm = np.mean(s_) / np.mean(b)
    print(f"  epochs, sine / boxplus: geometric mean of the per-seed ratios {rg:.3f}, mean of the per-seed ratios {np.mean([x / y for x, y in zip(s_, b)]):.3f}, ratio of the means {rm:.3f}")
    if xA:
        tb, ts = np.mean(OUT["A_boxplus"]), np.mean(OUT["A_sine"])
        print(f"  time to the target: boxplus {np.mean(b) * tb / 60:.1f} min, sine {np.mean(s_) * ts / 60:.1f} min (mean epochs x seconds per epoch)")
        print(f"  time to the target, sine / boxplus: {rg / xA:.2f} (per-seed geometric mean) , {rm / xA:.2f} (ratio of the means)"); OUT["y"] = rg / xA; OUT["rg"] = rg

# NBP4: seconds per batch
print("\n=== NBP4 [[200,2,10]]: seconds per batch of 120 patterns")
pat = re.compile(r"^batch (\d+)/(\d+) .*\[(\d+)s\]"); fs = sorted(glob.glob(args.nbp_glob)); B = {}
for f in fs:
    t = {}
    for l in open(f):
        m = pat.match(l)
        if m: t[int(m.group(1))] = int(m.group(3))
    name = os.path.basename(f).replace(".train.log", ""); m = re.match(r"t_(\w+?)_r(\d+)$", name); arm = m.group(1) if m else name
    b1 = args.nbp_b1 or (max(t) if t else 0); b0 = args.nbp_b0
    if b0 not in t or b1 not in t or b1 <= b0: print(f"  [skipped, batches {b0} and {b1} not both printed] {name}"); continue
    v = (t[b1] - t[b0]) / (b1 - b0); B.setdefault(arm, []).append(v)
    print(f"  {name[:46]:46s} arm {arm[:30]:30s} t({b0}) = {t[b0]} s, t({b1}) = {t[b1]} s   {v:.4f} s per batch (resolution {1 / (b1 - b0):.4f})")
if not B: print("  no file matches", args.nbp_glob)
for arm in ("sine", "sinevec", "boxplus"):
    if arm in B: OUT["N_" + arm] = B[arm]; print(f"  {arm:8s} {ms(B[arm])} s per batch over {len(B[arm])} run(s)")
zN = ratio("N_boxplus", "N_sinevec", "boxplus / sine (both vectorized)"); ratio("N_boxplus", "N_sine", "boxplus / sine (released loop)"); ratio("N_sinevec", "N_sine", "sine vectorized / released loop")
d0 = os.path.dirname(args.nbp_glob)
if os.path.isfile(d0 + "/t_sine_r1/log.json") and os.path.isfile(d0 + "/t_sinevec_r1/log.json"):
    la, lb = (np.array(json.load(open(d0 + f"/t_{a}_r1/log.json"))["loss"]) for a in ("sine", "sinevec")); n = min(len(la), len(lb))
    print(f"  check, same sine loss values in the two implementations (repetition 1, {n} batches): max relative difference {np.max(np.abs(la[:n] - lb[:n]) / np.abs(la[:n])):.2e}")

# values of the timing table
g = lambda k, f="%.1f": (f % np.mean(OUT[k]) + (" +- " + f % np.std(OUT[k], ddof=1) if len(OUT[k]) > 1 else "")) if k in OUT else "[missing]"
print("\n=== values of the timing table (mean +- sd over the repetitions)")
print(f"  None     Astra {g('A_none')} s per epoch    NBP4 not applicable")
print(f"  Sine     Astra {g('A_sine')} s per epoch    NBP4 {g('N_sinevec', '%.3f')} s per batch (vectorized; released loop implementation {g('N_sine', '%.3f')})")
print(f"  Boxplus  Astra {g('A_boxplus')} s per epoch    NBP4 {g('N_boxplus', '%.3f')} s per batch")
if xA: print(f"  Astra: epoch time boxplus / sine = {xA:.2f}" + (f"; epochs to the target sine / boxplus = {OUT['rg']:.2f}; time to the target sine / boxplus = {OUT['y']:.2f}" if "y" in OUT else ""))
if zN: print(f"  NBP4: time per batch boxplus / sine (both vectorized) = {zN:.3f}, a change of {100 * (zN - 1):+.1f}%")
