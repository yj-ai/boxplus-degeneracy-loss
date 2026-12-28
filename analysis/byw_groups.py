"""Row-gradient statistics by row-weight group, from the per-weight json files written by byw.py into analysis/out/byw_json/.
   Weighted means: all-row columns by n, violated-row columns by n_viol, confidently-violated columns by n_cviol.
   python analysis/byw_groups.py"""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
SETS = [("box_dense_0_299", [(6, 12), (13, 20), (21, 30), (31, 42), (6, 42)]),
        ("box_sparse_0_299", [(6, 6), (12, 16), (6, 16)]),
        ("box_sparse_0_999", [(6, 6), (12, 16), (6, 16)])]
COLS = [("J_box", "n"), ("G_box", "n"), ("J_box_viol", "n_viol"), ("f_box_viol", "n_viol"), ("G_box_viol", "n_viol"),
        ("G_sin_viol", "n_viol"), ("G_box_cviol", "n_cviol"), ("G_sin_cviol", "n_cviol")]
for name, groups in SETS:
    J = json.load(open(os.path.join(HERE, "out", "byw_json", f"byw_{name}.json"))); bw = {int(k): v for k, v in J["by_weight"].items()}
    print(f"# {name}: arm {J['arm']}, records {J['records']}, row weights present {sorted(bw)}")
    print("  weights          n   viol %   n_cviol " + " ".join(f"{c:>12s}" for c, _ in COLS))
    for lo, hi in groups:
        ws = [w for w in bw if lo <= w <= hi]; n = sum(bw[w]["n"] for w in ws); nv = sum(bw[w]["n_viol"] for w in ws); nc = sum(bw[w]["n_cviol"] for w in ws)
        vals = []
        for c, wk in COLS:
            den = sum(bw[w][wk] for w in ws); vals.append(sum(bw[w][c] * bw[w][wk] for w in ws if bw[w][wk] > 0) / den if den > 0 else float("nan"))
        print(f"  {lo:2d}-{hi:2d} {int(n):12d} {100 * nv / n:8.2f} {int(nc):9d} " + " ".join(f"{v:12.5f}" for v in vals))
    print()
