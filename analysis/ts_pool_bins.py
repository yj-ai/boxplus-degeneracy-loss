"""Training-time pooled statistics by row-confidence bin (Astra gradient records, three seeds).
   python analysis/ts_pool_bins.py"""
import json, glob, os, sys
import numpy as np
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "astra", "")
ARMS = {"box_dense": "trained_models_deg_gradlog/*boxplus_dense_seed%d*_grad.jsonl", "sine_dense": "trained_models_deg_gradlog/*sine_dense_astra_seed%d*_grad.jsonl",
        "box_sparse": "trained_models_deg_shuff/*boxplus_sparse_seed%d*_grad.jsonl"}
first = True
for a, pat in ARMS.items():
    recs = []
    for s in (0, 1, 2):
        fs = sorted(glob.glob(R + pat % s)); assert len(fs) == 1
        recs += [json.loads(x) for x in open(fs[0])]
    if first:
        print("bin keys:", sorted(recs[5]["rows"]["x"]["viol_by_conf"][0].keys())); first = False
    for name, lo, hi in (("all", 0, 9999), ("ep1-299", 1, 299), ("ep101-299", 101, 299), ("ep300-999", 300, 999)):
        rr = [r for r in recs if lo <= r["epoch"] <= hi]
        if not rr: continue
        n = np.zeros(5); gb = np.zeros(5); gs = np.zeros(5); zb = np.zeros(5); zs = np.zeros(5); NA = GA_b = GA_s = NV = 0.0
        for r in rr:
            for sd in ("x", "z"):
                x = r["rows"][sd]; NA += x["all"]["n"]; GA_b += x["all"]["n"] * x["all"]["G_box"]; GA_s += x["all"]["n"] * x["all"]["G_sin"]; NV += x["violated"]["n"]
                for i, b in enumerate(x["viol_by_conf"]):
                    if b["n"]:
                        n[i] += b["n"]; gb[i] += b["n"] * b["G_box"]; gs[i] += b["n"] * b["G_sin"]
                        zb[i] += b["n"] * b.get("nzG2_box", float("nan")); zs[i] += b["n"] * b.get("nzG2_sin", float("nan"))
        with np.errstate(invalid="ignore", divide="ignore"):
            f = lambda v: " ".join(f"{t:.3g}" for t in v)
            print(f"{a:10s} {name:9s} records {len(rr)} viol/all {NV / NA:.4f} | share of violated {f(n / n.sum())} | share of all rows {f(n / NA)}")
            print(f"{'':21s}G_box {f(gb / n)} | G_sin {f(gs / n)} | nz_box {f(zb / n)} | nz_sin {f(zs / n)}")
            print(f"{'':21s}share of total box grad {f(gb / GA_b)} (violated total {gb.sum() / GA_b:.3f}) | share of total sin grad {f(gs / GA_s)} (violated total {gs.sum() / GA_s:.3f})")
            print(f"{'':21s}overall violated: nz_box {zb.sum() / n.sum():.3f} nz_sin {zs.sum() / n.sum():.3f} G_box {gb.sum() / n.sum():.3f} G_sin {gs.sum() / n.sum():.3f}")
