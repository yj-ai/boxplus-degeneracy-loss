"""Per-row statistics of the input-level gradients of two row losses, on the same rows and the same decoder output
(host independent: grad_stats_deg.py uses it for the Astra GNN, grad_stats_nbp4.py for NBP4; the two copies are identical).

For a row r with support S_r, decoder output lambda_i (LLR that qubit i is not flipped) and true flips e_i:
  boxplus : l_r = softplus(-Lambda_r),  Lambda_r = boxplus_{i in S_r} (1 - 2 e_i) lambda_i       exact parity NLL under a factorised posterior
  sine    : l_r = |sin(pi/2 x_r)|,      x_r = sum_{i in S_r} q_i(lambda_i, e_i)                  q_i: the per-bit soft residual of the host
Every edge (r, i) of the row matrix belongs to one row only, so differentiating sum_r l_r with respect to per-edge copies of the inputs
gives d l_r / d lambda_i for every edge in one backward pass. Reported per class of rows:
  f_r = |d l_r / d(row argument)|          boxplus: sigma(-Lambda_r) (max 1);  sine: (pi/2)|cos(pi x_r / 2)| (max pi/2)
  J_r = sum_i |d(row argument) / d lambda_i|    L1 norm of the row Jacobian (boxplus: <= 1, softmin-like weights when the row is confident)
  G_r = sum_i |d l_r / d lambda_i| = f_r J_r    L1 norm of the input-level gradient of the row loss
together with near-zero rates of f_r and G_r and the largest single-edge share of G_r.
Rows are 'violated' when the hard decisions of the residual have odd parity on the row, 'confident' when every qubit of the row
has |lambda_i| >= tau. All quantities are per row and unscaled: they do not depend on the host's mean/sum reduction or loss weight.
"""
import math
import numpy as np
import torch
import torch.nn.functional as F

CONF_EDGES = (0., 1., 2., 4., 8.)     # lower edges of the bins of the row confidence min_i |lambda_i| (last bin is open)
NZ_G = (1e-2, 1e-3)                   # absolute near-zero thresholds for G_r (keys nzG2_*, nzG3_*)
CLASSES = ("all", "violated", "conf_violated", "unconf_violated", "satisfied", "conf_satisfied")
KINDS = ("box", "sin")


def _r(x, nd=5):
    """python float rounded to nd significant digits (keeps the JSON records small)"""
    x = float(x)
    return float(f"{x:.{nd}g}") if math.isfinite(x) else x


def edge_grads(lam, e, row, vn, num_rows, phi, sine_form="astra"):
    """lam [B, N]: LLRs of 'not flipped'; e [B, N]: true flips in {0, 1}; row, vn [E] (long): edges of the row matrix; phi: the host's
    phi(x) = log((e^x + 1)/(e^x - 1)). Returns detached tensors: v [B, E] residual LLR per edge; h, x, l_box, l_sin [B, R];
    g_box, g_sin [B, E] = d l_r / d lambda_i;  j_box, j_sin [B, E] = d Lambda_r / d lambda_i, d x_r / d lambda_i."""
    B = lam.shape[0]; dt, dev = lam.dtype, lam.device
    lam_e = lam.detach()[:, vn]; e_e = e[:, vn].to(dt); sgn = 1. - 2. * e_e
    def rsum(t): return torch.zeros(B, num_rows, dtype=dt, device=dev).index_add_(1, row, t)
    with torch.enable_grad():
        v = (sgn * lam_e).clone().requires_grad_(True)                       # residual-bit LLR, one copy per edge
        parity = rsum((v.detach() < 0).to(dt)) % 2
        h = (1. - 2. * parity) * phi(rsum(phi(v.abs())))                     # row LLR Lambda_r
        l_box = F.softplus(-h)
        j_box = torch.autograd.grad(h.sum(), v, retain_graph=True)[0]
        g_box = torch.autograd.grad(l_box.sum(), v)[0]
        u = lam_e.clone().requires_grad_(True); p = torch.sigmoid(-u)        # P(flip)
        if sine_form == "astra": q = torch.abs(torch.sin(math.pi / 2 * (e_e + p)))      # Astra ler_loss (double sine)
        elif sine_form == "lp": q = e_e + p                                               # Liu-Poulin
        elif sine_form == "nbp4": q = e_e * (1. - p) + (1. - e_e) * p                     # NBP4: P(residual bit = 1)
        else: raise ValueError(sine_form)
        x = rsum(q); l_sin = torch.abs(torch.sin(math.pi / 2 * x))
        j_sin = torch.autograd.grad(x.sum(), u, retain_graph=True)[0]
        g_sin = torch.autograd.grad(l_sin.sum(), u)[0]
    return {"v": v.detach(), "h": h.detach(), "x": x.detach(), "l_box": l_box.detach(), "l_sin": l_sin.detach(),
            "g_box": (sgn * g_box).detach(), "g_sin": g_sin.detach(), "j_box": (sgn * j_box).detach(), "j_sin": j_sin.detach()}


def row_stats(c, lam, row, vn, num_rows, weights, tau=4.0, nz_f=1e-2, nz_q=1e-3):
    """Statistics dict (python numbers only) from the output c of edge_grads; lam [B, N] as passed to edge_grads, weights [R] row weights."""
    B, R = c["h"].shape; N = lam.shape[1]; dt, dev = c["h"].dtype, c["h"].device
    idx = row.unsqueeze(0).expand(B, -1)
    def rsum(t): return torch.zeros(B, R, dtype=dt, device=dev).index_add_(1, row, t)
    def rmax(t): return torch.zeros(B, R, dtype=dt, device=dev).scatter_reduce(1, idx, t, reduce="amax", include_self=True)
    with torch.no_grad():
        ab = {"box": c["g_box"].abs(), "sin": c["g_sin"].abs()}
        G = {k: rsum(ab[k]) for k in KINDS}
        J = {"box": rsum(c["j_box"].abs()), "sin": rsum(c["j_sin"].abs())}
        S = {k: rmax(ab[k]) / G[k].clamp_min(1e-30) for k in KINDS}
        f = {"box": torch.sigmoid(-c["h"]), "sin": (math.pi / 2) * torch.abs(torch.cos(math.pi / 2 * c["x"]))}
        fmax = {"box": 1., "sin": math.pi / 2}
        l = {"box": c["l_box"], "sin": c["l_sin"]}
        conf = torch.full((B, R), float("inf"), dtype=dt, device=dev).scatter_reduce(1, idx, c["v"].abs(), reduce="amin", include_self=True)
        violated = c["h"] < 0                                               # odd number of residual flips under the hard decisions
        masks = {"all": torch.ones_like(violated), "violated": violated, "conf_violated": violated & (conf >= tau), "unconf_violated": violated & (conf < tau),
                 "satisfied": ~violated, "conf_satisfied": (~violated) & (conf >= tau)}

        def cls(mask):
            n = int(mask.sum())
            if n == 0: return {"n": 0}
            d = {"n": n}
            for k in KINDS:
                g = G[k][mask].double(); fk = f[k][mask].double()
                d[f"mean_f_{k}"] = _r(fk.mean()); d[f"nz_{k}"] = _r((fk < nz_f * fmax[k]).double().mean())
                d[f"G_{k}"] = _r(g.mean()); d[f"G_{k}_med"] = _r(g.median()); d[f"J_{k}"] = _r(J[k][mask].double().mean())
                d[f"nzG2_{k}"] = _r((g < NZ_G[0]).double().mean()); d[f"nzG3_{k}"] = _r((g < NZ_G[1]).double().mean())
                pos = g > 1e-30
                if bool(pos.any()): d[f"share_{k}"] = _r(S[k][mask].double()[pos].mean())   # largest single-edge share of G_r (rows with G_r > 0)
                d[f"l_{k}"] = _r(l[k][mask].double().mean())
            return d

        la = lam.detach().abs()
        out = {"n_rows": B * R, "row_weight_median": float(np.median(np.asarray(weights))),
               "lam": {"mean_abs": _r(la.mean()), "median_abs": _r(la.median()), "max_abs": _r(la.max()), "frac_conf": _r((la >= tau).float().mean()),
                       "frac_gt40": _r((la > 40.).float().mean()), "frac_ge80": _r((la >= 80.).float().mean())}}
        for name in CLASSES: out[name] = cls(masks[name])

        # qubit level: total gradient of sum_r l_r with respect to lambda_i (signed sum over the rows through qubit i)
        gq = {k: torch.zeros(B, N, dtype=dt, device=dev).index_add_(1, vn, c["g_" + k]).abs() for k in KINDS}
        def qubits(rmask):
            m = torch.zeros(B, N, dtype=dt, device=dev).index_add_(1, vn, rmask.to(dt)[:, row]) > 0
            n = int(m.sum())
            if n == 0: return {"n": 0}
            a, s = gq["box"][m], gq["sin"][m]
            return {"n": n, "mean_g_box": _r(a.mean()), "mean_g_sin": _r(s.mean()), "median_g_box": _r(a.median()), "median_g_sin": _r(s.median()),
                    "nz_box": _r((a < nz_q).float().mean()), "nz_sin": _r((s < nz_q).float().mean())}
        out["qubits_in_violated"] = qubits(violated); out["qubits_in_conf_violated"] = qubits(masks["conf_violated"])

        # by row weight: mean G_r, J_r over all / violated / confidently violated rows of each weight
        w_np = np.asarray(weights).astype(np.int64); uw = np.unique(w_np); wi_np = np.searchsorted(uw, w_np); K = len(uw)
        widx = torch.as_tensor(wi_np, device=dev); cnt = np.bincount(wi_np, minlength=K).astype(np.float64) * B
        def agg(t): return torch.zeros(K, dtype=torch.float64, device=dev).index_add_(0, widx, t.double().sum(0)).cpu().numpy()
        vf, cvf = violated.double(), masks["conf_violated"].double(); nv, ncv = agg(vf), agg(cvf)
        acc = {k: {"G": agg(G[k]), "J": agg(J[k]), "Gv": agg(G[k] * vf), "Jv": agg(J[k] * vf), "fv": agg(f[k] * vf), "nzv": agg((G[k] < NZ_G[0]).double() * vf),
                   "Gc": agg(G[k] * cvf), "nzc": agg((G[k] < NZ_G[0]).double() * cvf)} for k in KINDS}
        bw = []
        for i, w in enumerate(uw):
            d = {"w": int(w), "n": int(cnt[i]), "n_viol": int(round(nv[i])), "n_cviol": int(round(ncv[i]))}
            for k in KINDS:
                a = acc[k]; d[f"G_{k}"] = _r(a["G"][i] / cnt[i]); d[f"J_{k}"] = _r(a["J"][i] / cnt[i])
                if d["n_viol"]:
                    d[f"G_{k}_viol"] = _r(a["Gv"][i] / nv[i]); d[f"J_{k}_viol"] = _r(a["Jv"][i] / nv[i]); d[f"f_{k}_viol"] = _r(a["fv"][i] / nv[i]); d[f"nzG2_{k}_viol"] = _r(a["nzv"][i] / nv[i])
                if d["n_cviol"]:
                    d[f"G_{k}_cviol"] = _r(a["Gc"][i] / ncv[i]); d[f"nzG2_{k}_cviol"] = _r(a["nzc"][i] / ncv[i])
            bw.append(d)
        out["by_weight"] = bw

        # violated rows by row confidence min_i |lambda_i|
        edges = list(CONF_EDGES) + [float("inf")]; vc = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = violated & (conf >= lo) & (conf < hi); n = int(m.sum()); d = {"lo": lo, "n": n}
            if n:
                for k in KINDS:
                    g = G[k][m].double()
                    d[f"G_{k}"] = _r(g.mean()); d[f"J_{k}"] = _r(J[k][m].double().mean()); d[f"f_{k}"] = _r(f[k][m].double().mean()); d[f"nzG2_{k}"] = _r((g < NZ_G[0]).double().mean())
            vc.append(d)
        out["viol_by_conf"] = vc
    return out


# pooling of the records of several batches / error types
def _wmean(parts, path, key, w="n"):
    num = den = 0.
    for p in parts:
        d = p
        for k in path: d = d.get(k, {})
        if d.get(w, 0) > 0 and key in d: num += d[key] * d[w]; den += d[w]
    return num / den if den else float("nan")


def _merge_lists(parts, name, key, weights_of):
    """n-weighted merge of the per-part lists parts[i][name] (lists of dicts identified by d[key]); weights_of(stat) -> name of its count."""
    acc = {}
    for p in parts:
        for d in p.get(name, []):
            a = acc.setdefault(d[key], {"cnt": {}, "num": {}, "den": {}})
            for k, v in d.items():
                if k == key: continue
                if k == "n" or k.startswith("n_"): a["cnt"][k] = a["cnt"].get(k, 0) + v
                else:
                    wn = d.get(weights_of(k), 0)
                    if wn > 0: a["num"][k] = a["num"].get(k, 0.) + v * wn; a["den"][k] = a["den"].get(k, 0.) + wn
    out = []
    for kv in sorted(acc):
        a = acc[kv]; d = {key: kv}; d.update(a["cnt"]); d.update({k: a["num"][k] / a["den"][k] for k in a["num"]}); out.append(d)
    return out


def pool_parts(parts):
    """Pool row_stats dicts (batches and error types): shares of each row class, n-weighted means of the class statistics (medians are
    pooled as n-weighted means of the per-batch medians), merged by-weight and by-confidence lists."""
    n_rows = sum(p["n_rows"] for p in parts); out = {"n_rows": n_rows}
    for c in CLASSES:
        n_c = sum(p.get(c, {}).get("n", 0) for p in parts)
        if c != "all" and any(c in p for p in parts): out[f"frac_{c}"] = n_c / n_rows
        keys = sorted({k for p in parts for k in p.get(c, {}) if k != "n"})
        for k in keys: out[f"{c}_{k}"] = _wmean(parts, (c,), k)
    for k in ("mean_abs", "median_abs", "max_abs", "frac_conf", "frac_gt40", "frac_ge80"):     # parts have equal size -> plain mean; max for max
        v = [p["lam"][k] for p in parts]; out[f"lam_{k}"] = float(np.max(v)) if k == "max_abs" else float(np.mean(v))
    for grp in ("qubits_in_violated", "qubits_in_conf_violated"):
        for k in ("mean_g_box", "mean_g_sin", "nz_box", "nz_sin"): out[f"{grp}_{k}"] = _wmean(parts, (grp,), k)
        out[f"{grp}_n"] = sum(p.get(grp, {}).get("n", 0) for p in parts)
    if any("by_weight" in p for p in parts):
        out["by_weight"] = _merge_lists(parts, "by_weight", "w", lambda k: "n_cviol" if k.endswith("_cviol") else ("n_viol" if k.endswith("_viol") else "n"))
    if any("viol_by_conf" in p for p in parts):
        out["viol_by_conf"] = _merge_lists(parts, "viol_by_conf", "lo", lambda k: "n")
    return out
