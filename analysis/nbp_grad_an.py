# NBP4, toric [[200,2,10]], loss scale 1: summary of the grad.jsonl files of the gradient-logging runs (both losses, three seeds).
# Run from nbp4/:  python ../analysis/nbp_grad_an.py
import json, numpy as np, sys
R = "training_results/deg_gradlog/nbp4_L10_m198_it25_%s_seed%d/grad.jsonl"
W = {"step 1": (1, 1), "50-200": (50, 200), "250-1000": (250, 1000), "1050-2000": (1050, 2000)}
D = {(l, s): [json.loads(x) for x in open(R % (l, s)) if x.strip()] for l in ("boxplus", "sine") for s in range(3)}
def recs(l, w): a, b = W[w]; return [x for s in range(3) for x in D[(l, s)] if a <= x["step"] <= b]
def m(rs, f):
    v = np.array([f(x) for x in rs], float); return np.nanmean(v)
def P(*a): print(*a)
for l in ("boxplus", "sine"):
    P(f"\n=== trajectory trained with {l} (3 seeds pooled; values are means over the records of the window)")
    P("T1 objective and gradient      " + " ".join(f"{w:>10s}" for w in W))
    rows = [("records", lambda x: 1), ("Lmin box", lambda x: x["loss"]["min_box"]), ("Lmin sin", lambda x: x["loss"]["min_sin"]),
            ("argmin iter box", lambda x: x["loss"]["argmin_box_mean"]), ("argmin iter sin", lambda x: x["loss"]["argmin_sin_mean"]),
            ("argmin=last box", lambda x: x["loss"]["argmin_box_last"]), ("argmin same", lambda x: x["loss"]["argmin_same"]),
            ("nonzero share", lambda x: x["grad"]["box"]["n_nonzero"] / x["grad"]["box"]["n"]),
            ("|g| box", lambda x: x["grad"]["box"]["norm"]), ("|g| sin", lambda x: x["grad"]["sin"]["norm"]),
            ("median|g| box", lambda x: x["grad"]["box"]["median_abs_nz"]), ("median|g| sin", lambda x: x["grad"]["sin"]["median_abs_nz"]),
            ("max|g| box", lambda x: x["grad"]["box"]["max_abs"]), ("max|g| sin", lambda x: x["grad"]["sin"]["max_abs"])]
    for k in ("box", "sin"):
        for s in ("0.1", "0.38", "1.0", "3.0"): rows.append((f"clip share {k} s{s}", lambda x, k=k, s=s: x["grad"][k][f"frac_clip_s{s}"]))
    rows += [("cos raw", lambda x: x["grad"]["pair"]["cos_clipped"]), ("sign agree", lambda x: x["grad"]["pair"]["sign_clipped"])]
    for g in ("llr", "vn", "cn", "llr_free"): rows.append((f"sign agree {g}", lambda x, g=g: x["grad"]["pair"][f"sign_{g}"]))
    rows += [("cosU box1,sin1", lambda x: x["grad"]["pair"]["cos_upd_box1_sin1"]), ("cosU box.38,sin1", lambda x: x["grad"]["pair"]["cos_upd_box0.38_sin1"]),
             ("cosU box.38,box1", lambda x: x["grad"]["pair"]["cos_upd_box0.38_box1"]),
             ("free share box", lambda x: x["grad"]["box"]["free_share_s1.0"]), ("free share sin", lambda x: x["grad"]["sin"]["free_share_s1.0"]),
             ("|free| box", lambda x: x["grad"]["box"]["norm_llr_free"]), ("|free| sin", lambda x: x["grad"]["sin"]["norm_llr_free"]),
             ("|upd| box", lambda x: x["grad"]["box"]["upd_norm_s1.0"]), ("|upd| sin", lambda x: x["grad"]["sin"]["upd_norm_s1.0"])]
    for name, f in rows:
        P(f"  {name:28s}" + " ".join(f"{(len(recs(l, w)) if name == 'records' else m(recs(l, w), f)):10.4g}" for w in W))
    view = "min_box" if l == "boxplus" else "min_sin"
    for vw in (view, "last"):
        for rset in ("all", "stab", "logc"):
            P(f"T2 rows, view {vw}, set {rset:5s}   " + " ".join(f"{w:>10s}" for w in W))
            def pooled(w, cls, key):       # n-weighted over records
                num = den = 0.
                for x in recs(l, w):
                    r = x["rows"][vw][rset]; n = r["n_rows"] * (1. if cls == "all" else r.get(f"frac_{cls}", 0.)); v = r.get(f"{cls}_{key}")
                    if n > 0 and v is not None and v == v: num += n * v; den += n
                return num / den if den else float("nan")
            def frac(w, cls): return sum(x["rows"][vw][rset]["n_rows"] * x["rows"][vw][rset].get(f"frac_{cls}", 0.) for x in recs(l, w)) / sum(x["rows"][vw][rset]["n_rows"] for x in recs(l, w))
            P(f"  {'violated share':28s}" + " ".join(f"{frac(w, 'violated'):10.4g}" for w in W))
            P(f"  {'conf. violated share':28s}" + " ".join(f"{frac(w, 'conf_violated'):10.4g}" for w in W))
            for k in ("box", "sin"):
                P(f"  {'loss share of violated ' + k:28s}" + " ".join(f"{frac(w, 'violated') * pooled(w, 'violated', 'l_' + k) / pooled(w, 'all', 'l_' + k):10.4g}" for w in W))
            for cls in ("violated", "satisfied", "conf_violated"):
                for key in ("G_box", "G_sin", "nzG2_box", "nzG2_sin", "mean_f_box", "mean_f_sin", "J_box", "J_sin"):
                    if cls != "violated" and key.startswith(("J", "mean_f")): continue
                    P(f"  {cls + ' ' + key:28s}" + " ".join(f"{pooled(w, cls, key):10.4g}" for w in W))
            # share of the total input-level gradient mass sum_r G_r carried by violated rows
            for k in ("box", "sin"):
                P(f"  {'G mass share violated ' + k:28s}" + " ".join(f"{frac(w, 'violated') * pooled(w, 'violated', 'G_' + k) / pooled(w, 'all', 'G_' + k):10.4g}" for w in W))
    # violated rows by row confidence (min_i |lambda_i|), view of the trained loss, all rows, pooled over all records after step 1
    for vw in (view, "last"):
        P(f"T3 violated rows by confidence bin, view {vw}, all rows, steps 50-2000: lo n G_box G_sin f_box f_sin nzG2_box nzG2_sin J_box J_sin")
        acc = {}
        for x in [y for s in range(3) for y in D[(l, s)] if y["step"] >= 50]:
            for d in x["rows"][vw]["all"]["viol_by_conf"]:
                a = acc.setdefault(d["lo"], {"n": 0}); a["n"] += d["n"]
                for k, v in d.items():
                    if k not in ("lo", "n") and v == v: a[k] = a.get(k, 0.) + d["n"] * v
        for lo in sorted(acc):
            a = acc[lo]; n = max(a["n"], 1)
            P(f"  {lo:4.0f} {a['n']:7d} " + " ".join(f"{a.get(k, float('nan')) / n:8.4g}" for k in ("G_box", "G_sin", "f_box", "f_sin", "nzG2_box", "nzG2_sin", "J_box", "J_sin")))
    P(f"T4 by row weight, view {view}, all rows, steps 50-2000: w n n_viol G_box G_sin | violated: G_box G_sin J_box J_sin f_box f_sin")
    acc = {}
    for x in [y for s in range(3) for y in D[(l, s)] if y["step"] >= 50]:
        for d in x["rows"][view]["all"]["by_weight"]:
            a = acc.setdefault(d["w"], {"n": 0, "n_viol": 0}); a["n"] += d["n"]; a["n_viol"] += d["n_viol"]
            for k in ("G_box", "G_sin"): a[k] = a.get(k, 0.) + d["n"] * d[k]
            for k in ("G_box_viol", "G_sin_viol", "J_box_viol", "J_sin_viol", "f_box_viol", "f_sin_viol"):
                if k in d and d[k] == d[k]: a[k] = a.get(k, 0.) + d["n_viol"] * d[k]
    for w in sorted(acc):
        a = acc[w]; nv = max(a["n_viol"], 1)
        P(f"  {w:4d} {a['n']:8d} {a['n_viol']:6d} {a['G_box'] / a['n']:9.4g} {a['G_sin'] / a['n']:9.4g} | " + " ".join(f"{a.get(k, float('nan')) / nv:8.4g}" for k in ("G_box_viol", "G_sin_viol", "J_box_viol", "J_sin_viol", "f_box_viol", "f_sin_viol")))
    P("T5 per BP iteration index (mean over steps 250-2000): i |g|box |g|sin clip_box clip_sin sign")
    rs = [y for s in range(3) for y in D[(l, s)] if y["step"] >= 250]
    B = {k: np.nanmean(np.array([x["grad"]["by_iter"][k] for x in rs], float), 0) for k in ("norm_box", "norm_sin", "clip_box", "clip_sin", "sign")}
    for i in range(len(B["sign"])): P(f"  {i:3d} " + " ".join(f"{B[k][i]:8.4g}" for k in B))
chk = [x["check"] for v in D.values() for x in v]
P("\nmax row-sum check box", max(c["rowsum_box_rel"] for c in chk), "sin", max(c["rowsum_sin_rel"] for c in chk))
tl = [abs(x["train_loss_min"] - x["loss"]["min_box" if l == "boxplus" else "min_sin"]) / max(abs(x["train_loss_min"]), 1e-9) for (l, s), v in D.items() for x in v]
P("max relative difference measured vs trained loss", max(tl))
