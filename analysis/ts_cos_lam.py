"""Training-time mean reliability and gradient cosines (Astra gradient records, dense row set, three seeds per loss).
   python analysis/ts_cos_lam.py

Per record: param_grad_cos.sine_ce / boxplus_ce = cosine between the parameter gradient of the row term (sine or boxplus,
both evaluated on the same decoder state) and the parameter gradient of the cross-entropy loss; rows.{x,z}.lam.mean_abs =
mean |lambda| of the output LLRs. Arms: decoder trained with the boxplus loss / with the sine loss.
"""
import json, glob, os
import numpy as np
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "astra", "")
ARMS = {"boxplus-trained": "trained_models_deg_gradlog/*boxplus_dense_seed%d*_grad.jsonl", "sine-trained": "trained_models_deg_gradlog/*sine_dense_astra_seed%d*_grad.jsonl"}
BINS = ((0, 0), (1, 2), (3, 5), (6, 10), (11, 20), (21, 50), (51, 100), (101, 200), (201, 299), (1, 299))
for a, pat in ARMS.items():
    allv = {}
    for s in (0, 1, 2):
        fs = sorted(glob.glob(R + pat % s)); assert len(fs) == 1
        ep = []; lam = []; cs = []; cb = []
        with open(fs[0]) as fh:
            for line in fh:
                r = json.loads(line)
                ep.append(r["epoch"]); lam.append(0.5 * (r["rows"]["x"]["lam"]["mean_abs"] + r["rows"]["z"]["lam"]["mean_abs"]))
                cs.append(r["param_grad_cos"]["sine_ce"]); cb.append(r["param_grad_cos"]["boxplus_ce"])
        ep = np.array(ep); lam = np.array(lam); cs = np.array(cs); cb = np.array(cb)
        print(f"{a} seed {s}: records {len(ep)}, epochs {ep.min()}-{ep.max()}")
        for lo, hi in BINS:
            m = (ep >= lo) & (ep <= hi)
            v = (lam[m].mean(), cs[m].mean(), cb[m].mean()); allv.setdefault((lo, hi), []).append(v)
            print(f"   epochs {lo:3d}-{hi:3d}: n {m.sum():4d}  mean|lam| {v[0]:7.3f}  cos(sine, CE) {v[1]:+.3f}  cos(boxplus, CE) {v[2]:+.3f}")
    print(f"{a}: three-seed summary (mean of the seed values; min and max over seeds)")
    for b, vs in allv.items():
        vs = np.array(vs)
        print(f"   epochs {b[0]:3d}-{b[1]:3d}: mean|lam| {vs[:, 0].mean():7.3f} [{vs[:, 0].min():.3f}, {vs[:, 0].max():.3f}]  cos(sine, CE) {vs[:, 1].mean():+.3f} [{vs[:, 1].min():+.3f}, {vs[:, 1].max():+.3f}]"
              f"  cos(boxplus, CE) {vs[:, 2].mean():+.3f} [{vs[:, 2].min():+.3f}, {vs[:, 2].max():+.3f}]")
    rng = np.array([np.mean(vs, axis=0) for b, vs in allv.items() if b[0] >= 1 and b != (1, 299)])
    print(f"   range of the three-seed mean over the epoch bins from epoch 1: cos(sine, CE) {rng[:, 1].max():+.2f} to {rng[:, 1].min():+.2f}; cos(boxplus, CE) {rng[:, 2].min():+.2f} to {rng[:, 2].max():+.2f}")
