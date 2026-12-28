"""Training-time row gradients by row weight (Astra gradient records, three seeds pooled).
   python analysis/byw.py <arm[,arm]> <first epoch> <last epoch> [existing folder for the json output]
   arms: box_dense, box_sparse, sine_dense, sine_sparse (the arm names the training loss; both row functions are evaluated on its outputs)
   columns: J = sum_i |d(row argument)/d lambda_i|, f = |d loss_r / d(row argument)|, G = sum_i |d loss_r / d lambda_i| = f J,
   viol = rows with odd residual parity, cviol = violated rows with every member |lambda_i| >= 4, nz = share of rows with G < 1e-2."""
import json, glob, os, sys
import numpy as np
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "astra", "")
ARMS = {"box_dense": "trained_models_deg_gradlog/*boxplus_dense_seed%d*_grad.jsonl", "box_sparse": "trained_models_deg_shuff/*boxplus_sparse_seed%d*_grad.jsonl",
        "sine_dense": "trained_models_deg_gradlog/*sine_dense_astra_seed%d*_grad.jsonl", "sine_sparse": "trained_models_deg_shuff/*sine_sparse_astra_seed%d*_grad.jsonl"}
arms = sys.argv[1].split(","); lo, hi = int(sys.argv[2]), int(sys.argv[3])
KEYS = [("G_box", "n"), ("J_box", "n"), ("G_sin", "n"), ("J_sin", "n"), ("G_box_viol", "n_viol"), ("J_box_viol", "n_viol"), ("f_box_viol", "n_viol"), ("nzG2_box_viol", "n_viol"),
        ("G_sin_viol", "n_viol"), ("J_sin_viol", "n_viol"), ("f_sin_viol", "n_viol"), ("nzG2_sin_viol", "n_viol"), ("G_box_cviol", "n_cviol"), ("G_sin_cviol", "n_cviol")]
for a in arms:
    acc = {}; nrec = 0
    for s in (0, 1, 2):
        fs = sorted(glob.glob(R + ARMS[a] % s)); assert len(fs) == 1
        with open(fs[0]) as fh:
            for line in fh:
                r = json.loads(line)
                if not (lo <= r["epoch"] <= hi): continue
                nrec += 1
                for sd in ("x", "z"):
                    for d in r["rows"][sd]["by_weight"]:
                        t = acc.setdefault(d["w"], {"n": 0., "n_viol": 0., "n_cviol": 0., **{k: 0. for k, _ in KEYS}})
                        for c in ("n", "n_viol", "n_cviol"): t[c] += d[c]
                        for k, c in KEYS:
                            if k in d and d[c]: t[k] += d[c] * d[k]
    print(f"== {a} epochs {lo}-{hi} records {nrec}")
    print("    w        n   viol%  cviol%of_viol |  J_all   G_all  | J_viol  f_viol  G_viol  G_viol/w  nz_viol | G_cviol G_cviol/w | sine: G_all  G_viol  nz_viol G_cviol")
    def line(lab, ws):
        T = {k: sum(acc[w][k] for w in ws) for k in acc[ws[0]]}
        n, nv, nc = T["n"], T["n_viol"], T["n_cviol"]
        wm_v = sum(w * acc[w]["n_viol"] for w in ws) / max(nv, 1); wm_c = sum(w * acc[w]["n_cviol"] for w in ws) / max(nc, 1)
        gv = T["G_box_viol"] / max(nv, 1); gc = T["G_box_cviol"] / nc if nc else float("nan")
        # per-input: mean over rows of G_r / w, computed per weight then pooled
        gvw = sum(acc[w]["G_box_viol"] / w for w in ws) / max(nv, 1); gcw = sum(acc[w]["G_box_cviol"] / w for w in ws) / nc if nc else float("nan")
        print(f"{lab:>7s} {int(n):9d} {100 * nv / n:6.2f} {100 * nc / max(nv, 1):7.2f}       | {T['J_box'] / n:6.3f} {T['G_box'] / n:7.4f} | {T['J_box_viol'] / max(nv, 1):6.3f} {T['f_box_viol'] / max(nv, 1):6.3f} {gv:7.4f} {gvw:8.5f} {T['nzG2_box_viol'] / max(nv, 1):7.3f} | {gc:7.4f} {gcw:8.5f} |"
              f" {T['G_sin'] / n:7.3f} {T['G_sin_viol'] / max(nv, 1):7.3f} {T['nzG2_sin_viol'] / max(nv, 1):7.3f} {(T['G_sin_cviol'] / nc if nc else float('nan')):9.2e}")
    ws = sorted(acc)
    if len(ws) <= 6:
        for w in ws: line(str(w), [w])
    else:
        for lab, a0, a1 in (("6", 6, 6), ("7-12", 7, 12), ("13-20", 13, 20), ("21-30", 21, 30), ("31-42", 31, 42)):
            g = [w for w in ws if a0 <= w <= a1]
            if g: line(lab, g)
    line("all", ws)
    if len(sys.argv) > 4:
        out = {str(w): {"n": acc[w]["n"], "n_viol": acc[w]["n_viol"], "n_cviol": acc[w]["n_cviol"],
                        **{k: (acc[w][k] / acc[w][c] if acc[w][c] else None) for k, c in KEYS}} for w in ws}
        with open(f"{sys.argv[4]}/byw_{a}_{lo}_{hi}.json", "w") as fh: json.dump({"arm": a, "epochs": [lo, hi], "records": nrec, "by_weight": out}, fh, indent=1)
    print("   weights present:", ws)
