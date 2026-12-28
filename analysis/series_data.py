"""Per-epoch training-time series from the Astra gradient-logging runs (dense row set, three seeds per loss).
Reads three quantities per record: epoch, mean |lambda| of the outputs at the last GNN iteration (mean of the X- and Z-type values),
and the cosines between the weight gradient of each degeneracy term and that of the cross-entropy terms.
Writes analysis/out/series_data.json: arm -> seed -> {"epoch": [...], "n": [...], "lam": [...], "cos_sine": [...], "cos_box": [...]}
(per-epoch means over the records of the epoch).
   python analysis/series_data.py"""
import json, glob, os
HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(os.path.dirname(HERE), "astra", "trained_models_deg_gradlog", "")
ARMS = {"boxplus": "*boxplus_dense_seed%d*_grad.jsonl", "sine": "*sine_dense_astra_seed%d*_grad.jsonl"}
out = {}
for arm, pat in ARMS.items():
    out[arm] = {}
    for s in (0, 1, 2):
        fs = sorted(glob.glob(R + pat % s)); assert len(fs) == 1, fs
        acc = {}
        with open(fs[0]) as fh:
            for line in fh:
                r = json.loads(line)
                a = acc.setdefault(int(r["epoch"]), [0, 0.0, 0.0, 0.0])
                a[0] += 1; a[1] += 0.5 * (r["rows"]["x"]["lam"]["mean_abs"] + r["rows"]["z"]["lam"]["mean_abs"])
                a[2] += r["param_grad_cos"]["sine_ce"]; a[3] += r["param_grad_cos"]["boxplus_ce"]
        ep = sorted(acc)
        out[arm][str(s)] = {"epoch": ep, "n": [acc[e][0] for e in ep], "lam": [acc[e][1] / acc[e][0] for e in ep],
                            "cos_sine": [acc[e][2] / acc[e][0] for e in ep], "cos_box": [acc[e][3] / acc[e][0] for e in ep]}
        print(arm, "seed", s, "records", sum(acc[e][0] for e in ep), "epochs", ep[0], "-", ep[-1], "n per epoch", min(acc[e][0] for e in ep), "-", max(acc[e][0] for e in ep))
os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
with open(os.path.join(HERE, "out", "series_data.json"), "w") as fh: json.dump(out, fh)
print("written out/series_data.json")
