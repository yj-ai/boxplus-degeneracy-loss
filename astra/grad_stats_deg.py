"""Gradient statistics of the two degeneracy losses at a given network state (Astra, BB codes).

On the same batch, the same network weights and the same rows, for the sine surrogate (Astra form) and the boxplus parity likelihood:
  * ||dL/dtheta||      of the iteration-averaged degeneracy term (as used in training) and of the CE(error) / CE(syndrome) terms, and the
                       cosines between these parameter gradients;
  * ||dL/dlogits||     at the last GNN iteration;
  * row level (last iteration; rowgrad_core.py): share of violated rows (hard decisions of the residual violate the row) and of confidently
    violated rows (every qubit of the row has |LLR| >= tau); per class of rows the row-function derivative f_r (boxplus sigma(-Lambda_r),
    sine (pi/2)|cos(pi x_r/2)|), the L1 norm G_r of the input-level gradient d l_r / d lambda_i, the L1 norm J_r of the row Jacobian
    (G_r = f_r J_r) and their near-zero rates; the same by row weight and, for violated rows, by row confidence;
  * qubit level: for qubits that belong to at least one (confidently) violated row, mean/median |d sum_r l_r / d lambda_i| and its near-zero rate.
The forward pass for the statistics is an eval-mode (no dropout) float32 pass; it uses no random numbers and leaves the weights and
.grad buffers untouched, so switching it on inside bb_panq_deg.py does not change the training trajectory. cuDNN is switched off inside
the pass because its RNN backward only exists in training mode (the GRU then runs on the native kernels).

  python grad_stats_deg.py --d 12 --model trained_models_deg_shuff/<tag>_best.pth --basis dense --p 0.04,0.06,0.08,0.12 --n 2048
  python grad_stats_deg.py --d 12 --model <tag>_best.pth --basis dense --pmax_train 0.18 --n 2048     # training-like batch, p ~ U(0, 0.18)
  python grad_stats_deg.py --d 12 --model init --seed 0 --basis dense ...                              # weights at initialisation of seed 0
  python grad_stats_deg.py --summarize results_deg/gradstats/*.json                                    # pooled table of checkpoint statistics
  python grad_stats_deg.py --series trained_models_deg_gradlog/*_grad.jsonl --plot results_deg/gradlog_series.png   # training-time series, mean +- sd over seeds
"""
import argparse, os, json, math, glob, re
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from deg_loss import DegLoss, indicator_llrs, split_error_targets, boxplus_rows, node_layout, phi_exact
from rowgrad_core import edge_grads, row_stats, pool_parts


class GradStats:
    def __init__(self, code, basis="dense", device="cpu", tau=4.0, near_zero=1e-2, nz_q=1e-3):
        self.code, self.tau, self.nz, self.nz_q = code, float(tau), float(near_zero), float(nz_q)
        self.box = DegLoss(code, loss="boxplus", basis=basis, device=device, verbose=False)
        self.sin = DegLoss(code, loss="sine", basis=basis, sine_form="astra", device=device, verbose=False)
        self.size, self.error_index = node_layout(code)
        self.ce = nn.CrossEntropyLoss()
        self.info = dict(self.box.info); self.info.update(tau=self.tau, near_zero=self.nz, nz_q=self.nz_q)

    def to(self, device):
        self.box.to(device); self.sin.to(device); return self

    @staticmethod
    def _norm(loss, params):
        g = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        return float(torch.sqrt(sum((x.float() ** 2).sum() for x in g if x is not None)))

    @staticmethod
    def _flat(loss, params):
        """gradient of loss with respect to all parameters as one float64 vector (zeros where a parameter is unused)"""
        g = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        return torch.cat([(torch.zeros_like(p) if x is None else x).reshape(-1).double() for x, p in zip(g, params)])

    def measure(self, gnn, inputs, targets, src_ids, dst_ids, train_mode=False, max_blocks=None, row_iters=None):
        """One batch -> dict of python floats. Weights, .grad buffers and RNG state are left untouched.
        max_blocks: measure only the first k blocks of the collated batch (bounds the float32 graph memory; k*size nodes, k*E edges).
        row_iters : also report the row statistics at these GNN iterations (default: last iteration only)."""
        n_blocks = inputs.shape[0] // self.size
        if max_blocks is not None and max_blocks < n_blocks:
            k = max_blocks; E = src_ids.shape[0] // n_blocks
            inputs, targets, src_ids, dst_ids = inputs[:k * self.size], targets[:k * self.size], src_ids[:k * E], dst_ids[:k * E]
            n_blocks = k
        was_training = gnn.training
        gnn.train() if train_mode else gnn.eval()
        params = [p for p in gnn.parameters() if p.requires_grad]
        try:
            with torch.backends.cudnn.flags(enabled=False), torch.autocast(device_type=inputs.device.type, enabled=False):
                outputs = gnn(inputs, src_ids, dst_ids)                      # [n_iters, bs*size, C], float32
                n_it, C = outputs.shape[0], outputs.shape[-1]; size, ei = self.size, self.error_index
                L_box = sum(self.box(o, targets) for o in outputs) / n_it
                L_sin = sum(self.sin(o, targets) for o in outputs) / n_it
                L_err = L_syn = 0.
                for o in outputs:
                    v = o.view(-1, size, C); t = targets.view(-1, size)
                    L_err = L_err + self.ce(v[:, ei:].reshape(-1, C), t[:, ei:].flatten()); L_syn = L_syn + self.ce(v[:, :ei].reshape(-1, C), t[:, :ei].flatten())
                L_err = L_err / n_it; L_syn = L_syn / n_it
                g = {"boxplus": self._flat(L_box, params), "sine": self._flat(L_sin, params), "ce_err": self._flat(L_err, params), "ce_syn": self._flat(L_syn, params)}
                g["ce"] = g["ce_err"] + g["ce_syn"]
                nrm = {k: float(v.norm()) for k, v in g.items()}
                def cos(a, b): return float(torch.dot(g[a], g[b]) / (g[a].norm() * g[b].norm()).clamp_min(1e-300))
                rec = {"n_blocks": int(n_blocks),
                       "loss": {"boxplus": float(L_box), "sine": float(L_sin), "ce": float(L_err) + float(L_syn), "ce_err": float(L_err), "ce_syn": float(L_syn)},
                       "param_grad_norm": {k: nrm[k] for k in ("boxplus", "sine", "ce", "ce_err", "ce_syn")},
                       "param_grad_cos": {"boxplus_ce": cos("boxplus", "ce"), "sine_ce": cos("sine", "ce"), "boxplus_sine": cos("boxplus", "sine"),
                                          "boxplus_ce_err": cos("boxplus", "ce_err"), "sine_ce_err": cos("sine", "ce_err"),
                                          "boxplus_ce_syn": cos("boxplus", "ce_syn"), "sine_ce_syn": cos("sine", "ce_syn")}}
                del g
                out_last = outputs[-1].detach().requires_grad_(True)
                gb = torch.autograd.grad(self.box(out_last, targets), out_last)[0]
                gs = torch.autograd.grad(self.sin(out_last, targets), out_last)[0]
                rec["logit_grad_norm"] = {"boxplus": float(gb.norm()), "sine": float(gs.norm())}
                e_x, e_z = split_error_targets(targets, self.code)
                def rows_at(o):
                    lam_x, lam_z = indicator_llrs(o.detach(), self.code)
                    return {"x": self._part(lam_x, e_x, self.box.rs_x, self.sin.Mx_t), "z": self._part(lam_z, e_z, self.box.rs_z, self.sin.Mz_t)}
                rec["rows"] = rows_at(outputs[-1])
                if row_iters:
                    rec["rows_by_iter"] = {str(int(i)): rows_at(outputs[int(i)]) for i in row_iters}
            del outputs
        finally:
            gnn.train(was_training)
        return rec

    def _part(self, lam, e, rs, M=None):
        """Row- and qubit-level statistics of one error type from the indicator LLRs lam [bs, N] and true errors e [bs, N] (M is not needed)."""
        lam = lam.detach(); e = e.float()
        c = edge_grads(lam, e, rs.row, rs.vn, rs.num_rows, phi_exact, sine_form="astra")
        return row_stats(c, lam, rs.row, rs.vn, rs.num_rows, rs.weights, tau=self.tau, nz_f=self.nz, nz_q=self.nz_q)


# pooling / summary
def pool(batches):
    """Pool the per-batch records of one (model, p) or of one stretch of training: means of norms / cosines / losses over the batches,
    n-weighted means of the row and qubit statistics over batches and the x and z parts."""
    parts = [b["rows"][t] for b in batches for t in ("x", "z")]
    out = {"n_batches": len(batches)}; out.update(pool_parts(parts))
    for k in sorted({k for b in batches for k in b["param_grad_norm"]}):
        v = [b["param_grad_norm"][k] for b in batches if k in b["param_grad_norm"]]; out[f"param_grad_norm_{k}"] = float(np.mean(v)); out[f"param_grad_norm_{k}_sd"] = float(np.std(v))
    for k in sorted({k for b in batches for k in b["loss"]}):
        out[f"loss_{k}"] = float(np.mean([b["loss"][k] for b in batches if k in b["loss"]]))
    for k in sorted({k for b in batches for k in b.get("param_grad_cos", {})}):
        out[f"param_grad_cos_{k}"] = float(np.mean([b["param_grad_cos"][k] for b in batches if k in b.get("param_grad_cos", {})]))
    for k in ("boxplus", "sine"):
        out[f"logit_grad_norm_{k}"] = float(np.mean([b["logit_grad_norm"][k] for b in batches]))
    its = sorted({i for b in batches for i in b.get("rows_by_iter", {})}, key=int)
    if its:
        out["by_iter"] = {i: pool_parts([b["rows_by_iter"][i][t] for b in batches if i in b.get("rows_by_iter", {}) for t in ("x", "z")]) for i in its}
    return out

def _g(s, k):
    v = s.get(k, float("nan")); return float("nan") if v is None else v


class _Nan(dict):
    """pooled record whose missing statistics (row classes that never occur) read as nan"""
    def __missing__(self, k): return float("nan")

def summarize(files):
    h1 = ("model/state                                   dist        |g_theta| box     sine       ce | |g_out| box     sine | viol%  conf-viol%  conf-sat% | "
          "conf-violated rows: f_box  f_sin  nz_box nz_sin | conf-viol qubits: g_box     g_sin    nz_box nz_sin")
    h2 = ("    (2nd line) LLR: mean|l|  median|l|  max|l|  frac|l|>=tau  frac|l|>40  frac|l|>=80 | conf-satisfied rows: f_box  f_sin  nz_box nz_sin")
    h3 = ("    (3rd line) violated rows: G_box  G_sin  J_box  J_sin  nzG_box nzG_sin  share_box | conf-violated rows: G_box  G_sin  nzG_box nzG_sin | cos(box,ce) cos(sin,ce) cos(box,sin)")
    print(h1); print(h2); print(h3); print("-" * len(h1))
    for f in files:
        d = json.load(open(f)); name = d.get("tag") or os.path.basename(f)
        for rec in d["records"]:
            s = _Nan(rec.get("pooled") or pool(rec["batches"])); dist = rec.get("dist", "")
            print(f"{name[:45]:45s} {dist:10s} {s['param_grad_norm_boxplus']:9.3g} {s['param_grad_norm_sine']:8.3g} {s['param_grad_norm_ce']:8.3g} | "
                  f"{s['logit_grad_norm_boxplus']:9.3g} {s['logit_grad_norm_sine']:8.3g} | {100*s['frac_violated']:5.2f} {100*s['frac_conf_violated']:10.2f} {100*s['frac_conf_satisfied']:9.2f} | "
                  f"{s['conf_violated_mean_f_box']:19.3f} {s['conf_violated_mean_f_sin']:6.3f} {s['conf_violated_nz_box']:6.3f} {s['conf_violated_nz_sin']:6.3f} | "
                  f"{s['qubits_in_conf_violated_mean_g_box']:18.2e} {s['qubits_in_conf_violated_mean_g_sin']:8.2e} {s['qubits_in_conf_violated_nz_box']:6.3f} {s['qubits_in_conf_violated_nz_sin']:6.3f}")
            print(f"{'':45s} {'':10s} LLR: {s['lam_mean_abs']:8.2f} {s['lam_median_abs']:10.2f} {s['lam_max_abs']:7.1f} {s['lam_frac_conf']:13.3f} {s['lam_frac_gt40']:11.4f} {s['lam_frac_ge80']:12.5f} | "
                  f"{s['conf_satisfied_mean_f_box']:20.2e} {s['conf_satisfied_mean_f_sin']:6.3f} {s['conf_satisfied_nz_box']:6.3f} {s['conf_satisfied_nz_sin']:6.3f}")
            if "violated_G_box" in s:
                print(f"{'':45s} {'':10s} viol: {_g(s,'violated_G_box'):9.3g} {_g(s,'violated_G_sin'):9.3g} {_g(s,'violated_J_box'):8.3g} {_g(s,'violated_J_sin'):8.3g} {_g(s,'violated_nzG2_box'):7.3f} {_g(s,'violated_nzG2_sin'):7.3f} {_g(s,'violated_share_box'):7.3f} | "
                      f"{_g(s,'conf_violated_G_box'):9.3g} {_g(s,'conf_violated_G_sin'):9.3g} {_g(s,'conf_violated_nzG2_box'):7.3f} {_g(s,'conf_violated_nzG2_sin'):7.3f} | "
                      f"{_g(s,'param_grad_cos_boxplus_ce'):7.3f} {_g(s,'param_grad_cos_sine_ce'):7.3f} {_g(s,'param_grad_cos_boxplus_sine'):7.3f}")
    print("\nviol% / conf-viol% / conf-sat%: share of rows (last GNN iteration) whose hard-decision residual violates the row / violated with every qubit |LLR| >= tau / satisfied with every qubit |LLR| >= tau."
          "\nf_box = mean sigma(-Lambda_r) (|dL_r/dLambda_r|, max 1), f_sin = mean (pi/2)|cos(pi x_r/2)| (|dL_r/dx_r|, max pi/2); nz_* = share of those rows with derivative < 1% of its maximum."
          "\ng_box / g_sin: mean |dL/dlambda_i| (summed-row scale) over qubits that belong to a confidently violated row; nz_* = share below nz_q."
          "\nG = mean over rows of sum_i |d l_r/d lambda_i| (input-level gradient of the row loss), J = mean L1 norm of the row Jacobian (G_r = f_r J_r), nzG = share of rows with G_r < 1e-2, share = largest single-qubit share of G_r."
          "\nExpected pattern: on confidently violated rows f_sin -> 0 (nz_sin -> 1) while f_box -> 1; on confidently satisfied rows the sine keeps slope pi/2 (kink of |sin| at even integers) while the boxplus NLL and its gradient vanish.")


# training-time series (records written by bb_panq_deg.py --grad_log_every)
def load_grad_records(path):
    """records of one training run: <tag>_grad.jsonl (one JSON object per line), or an older <tag>_log.json that holds them in log['grad']"""
    if path.endswith(".jsonl"):
        recs = []
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line: continue
                try: recs.append(json.loads(line))
                except json.JSONDecodeError: pass                          # truncated last line of an interrupted run
        return recs
    return json.load(open(path)).get("grad", [])

SERIES_COLS = [("param_grad_norm_boxplus", "|g|box", 1.), ("param_grad_norm_sine", "|g|sin", 1.), ("param_grad_norm_ce", "|g|CE", 1.),
               ("param_grad_cos_boxplus_ce", "cos(box,CE)", 1.), ("param_grad_cos_sine_ce", "cos(sin,CE)", 1.),
               ("frac_violated", "viol%", 100.), ("frac_conf_violated", "cviol%", 100.),
               ("violated_G_box", "G_box|viol", 1.), ("violated_G_sin", "G_sin|viol", 1.), ("violated_nzG2_box", "nzG_box|viol", 1.), ("violated_nzG2_sin", "nzG_sin|viol", 1.),
               ("conf_violated_nz_box", "nzf_box|cviol", 1.), ("conf_violated_nz_sin", "nzf_sin|cviol", 1.), ("lam_mean_abs", "mean|LLR|", 1.)]

def series(files, bins="0,1,2,5,10,20,50,100,200,300,500,1000", out_json=None, plot=None, weight_bins=2):
    """Per arm (tag without _seed<k>) and per epoch bin: mean +- sd over seeds of the pooled statistics of that seed's records in the bin."""
    edges = [int(x) for x in bins.split(",")]; spans = list(zip(edges[:-1], edges[1:])); runs = {}
    for f in files:
        recs = load_grad_records(f)
        if not recs: print("[skip] no gradient records in", f); continue
        name = re.sub(r"_(grad\.jsonl|log\.json)$", "", os.path.basename(f)); m = re.search(r"_seed(\d+)", name)
        arm = re.sub(r"_seed\d+", "", name); seed = int(m.group(1)) if m else 0
        runs.setdefault(arm, {})[seed] = [pool(sel) if sel else None for sel in ([r for r in recs if lo <= r["epoch"] < hi] for lo, hi in spans)]
        print(f"[read] {f}: {len(recs)} records, epochs {recs[0]['epoch']}..{recs[-1]['epoch']}")
    keys = [c[0] for c in SERIES_COLS]; agg = {}
    for arm, by_seed in runs.items():
        agg[arm] = {"seeds": sorted(by_seed), "bins": spans, "mean": {k: [] for k in keys}, "sd": {k: [] for k in keys}, "n_seeds": []}
        for b in range(len(spans)):
            pooled = [by_seed[s][b] for s in sorted(by_seed) if by_seed[s][b] is not None]; agg[arm]["n_seeds"].append(len(pooled))
            for k in keys:
                v = [p[k] for p in pooled if k in p and p[k] is not None and math.isfinite(p[k])]
                agg[arm]["mean"][k].append(float(np.mean(v)) if v else None); agg[arm]["sd"][k].append(float(np.std(v, ddof=1)) if len(v) > 1 else None)
    def cell(m, s, scale):
        if m is None: return f"{'-':>15s}"
        return f"{scale*m:9.3g}" + (f"+-{scale*s:<4.2g}" if s is not None else "      ")
    for arm in sorted(agg):
        a = agg[arm]
        print(f"\n== {arm}   seeds {a['seeds']}  (cells: mean+-sd over seeds; statistics on the first blocks of training batches, last GNN iteration)")
        print(f"{'epochs':>10s} {'seeds':>5s} " + " ".join(f"{c[1]:>15s}" for c in SERIES_COLS))
        for b, (lo, hi) in enumerate(spans):
            if a["n_seeds"][b] == 0: continue
            print(f"{lo:4d}-{hi:<5d} {a['n_seeds'][b]:5d} " + " ".join(cell(a["mean"][k][b], a["sd"][k][b], sc) for k, _, sc in SERIES_COLS))
        # row-weight table for the first and the last populated bins (records pooled over the seeds)
        pop = [b for b in range(len(spans)) if a["n_seeds"][b] > 0]
        for b in (pop[:1] + pop[-1:] if len(pop) > 1 else pop)[:weight_bins]:
            bw = pool_parts([{"n_rows": p["n_rows"], "lam": {k: p["lam_" + k] for k in ("mean_abs", "median_abs", "max_abs", "frac_conf", "frac_gt40", "frac_ge80")}, "by_weight": p.get("by_weight", [])}
                             for p in (runs[arm][s][b] for s in a["seeds"]) if p is not None]).get("by_weight", [])
            if not bw: continue
            print(f"   by row weight, epochs {spans[b][0]}-{spans[b][1]} (violated rows): " + "  ".join(f"w{d['w']}: n {d.get('n_viol', 0)} G_box {d.get('G_box_viol', float('nan')):.3g} G_sin {d.get('G_sin_viol', float('nan')):.3g} J_box {d.get('J_box_viol', float('nan')):.3g}" for d in bw))
    print("\n|g|: parameter-gradient norm of the iteration-averaged loss term on the same batch and weights; viol% / cviol%: share of rows that are violated / violated with every qubit |LLR| >= tau;"
          "\nG|viol: mean input-level gradient L1 norm of the row loss over violated rows; nzG|viol: share of violated rows with G_r < 1e-2; nzf|cviol: share of confidently violated rows whose row-function derivative is < 1% of its maximum.")
    if out_json:
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        with open(out_json, "w") as f: json.dump({"bins": spans, "agg": agg, "runs": {arm: {str(s): v for s, v in by.items()} for arm, by in runs.items()}}, f)
        print("[saved]", out_json)
    if plot:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 3, figsize=(16, 4.6)); cols = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        xs = [max(lo, 0.5) * (hi / max(lo, 0.5)) ** 0.5 for lo, hi in spans]                 # geometric bin centres (first bin starts at 0.5)
        def line(ax, a, k, scale=1., **kw):
            pts = [(x, m, s) for x, m, s in zip(xs, a["mean"][k], a["sd"][k]) if m is not None]
            if not pts: return
            x, m = np.array([p[0] for p in pts]), np.array([p[1] for p in pts]) * scale; ax.plot(x, m, **kw)
            if all(p[2] is not None for p in pts):
                s = np.array([p[2] for p in pts]) * scale; ax.fill_between(x, m - s, m + s, color=kw.get("color"), alpha=0.15, lw=0)
        for i, arm in enumerate(sorted(agg)):
            a = agg[arm]; c = cols[i % len(cols)]; short = arm.replace("BB_n144_k12_d12_", "").replace("_it30_p0.18_n20000", "")
            line(axs[0], a, "param_grad_norm_boxplus", color=c, ls="-", marker="o", ms=3, label=f"{short}: boxplus term"); line(axs[0], a, "param_grad_norm_sine", color=c, ls="--", marker="s", ms=3, label=f"{short}: sine term")
            line(axs[0], a, "param_grad_norm_ce", color=c, ls=":", label=f"{short}: CE terms")
            line(axs[1], a, "violated_nzG2_box", color=c, ls="-", marker="o", ms=3, label=f"{short}: boxplus"); line(axs[1], a, "violated_nzG2_sin", color=c, ls="--", marker="s", ms=3, label=f"{short}: sine")
            line(axs[2], a, "frac_violated", 100., color=c, ls="-", marker="o", ms=3, label=f"{short}: violated"); line(axs[2], a, "frac_conf_violated", 100., color=c, ls="--", marker="s", ms=3, label=f"{short}: confidently violated")
        axs[0].set_yscale("log"); axs[0].set_ylabel("parameter-gradient norm"); axs[1].set_ylabel("share of violated rows with input gradient < 1e-2"); axs[2].set_ylabel("share of rows (%)")
        for ax in axs: ax.set_xscale("log"); ax.set_xlabel("training epoch"); ax.grid(alpha=0.3); ax.legend(fontsize=7)
        fig.tight_layout(); os.makedirs(os.path.dirname(os.path.abspath(plot)), exist_ok=True); fig.savefig(plot, dpi=150); print("[saved]", plot)
    return agg


# command line
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summarize", nargs="*", default=None, help="print a pooled table for these result JSON files (or a glob) and exit")
    ap.add_argument("--series", nargs="*", default=None, help="training-time series from <tag>_grad.jsonl files (or globs): table per arm with mean +- sd over seeds, then exit")
    ap.add_argument("--bins", default="0,1,2,5,10,20,50,100,200,300,500,1000", help="--series: epoch bin edges")
    ap.add_argument("--series_out", default="", help="--series: also save the pooled numbers to this JSON file"); ap.add_argument("--plot", default="", help="--series: also save a three-panel PNG to this path")
    ap.add_argument("--d", type=int, default=12); ap.add_argument("--model", default="init", help="checkpoint .pth, or 'init' for the initial weights of --seed")
    ap.add_argument("--basis", default="dense", choices=["dense", "sparse"], help="rows used by both losses (paper: dense)")
    ap.add_argument("--p", default="0.04,0.06,0.08,0.12", help="fixed physical error rates of the measured batches")
    ap.add_argument("--pmax_train", type=float, default=0., help=">0: draw a training-like batch instead, per-sample p ~ U(0, pmax_train) (paper: 0.18); overrides --p")
    ap.add_argument("--n", type=int, default=4096, help="blocks per distribution"); ap.add_argument("--batch_size", type=int, default=32, help="blocks per float32 measurement pass (memory ~ batch x 30 iterations)")
    ap.add_argument("--n_iters", type=int, default=30, help="GNN iterations (training value; the loss acts on every iteration)")
    ap.add_argument("--n_node_features", type=int, default=50); ap.add_argument("--n_edge_features", type=int, default=50); ap.add_argument("--msg_net_size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0, help="seed of the error samples; for --model init also the seed of the initial weights (same as training)")
    ap.add_argument("--tau", type=float, default=4.0); ap.add_argument("--nz_q", type=float, default=1e-3)
    ap.add_argument("--row_iters", default="", help="comma list of GNN iterations at which the row statistics are also reported (e.g. 0,9,19); default: last iteration only")
    ap.add_argument("--train_mode", action="store_true", help="keep dropout active (default: eval mode)")
    ap.add_argument("--cpu", action="store_true"); ap.add_argument("--out_dir", default="results_deg/gradstats"); ap.add_argument("--tag", default="")
    args = ap.parse_args()
    if args.summarize is not None:
        files = sorted(sum([glob.glob(x) for x in args.summarize], [])) or sorted(glob.glob(os.path.join(args.out_dir, "*.json")))
        summarize(files); return
    if args.series is not None:
        files = sorted(sum([glob.glob(x) for x in args.series], []))
        if not files: print("no files match", args.series); return
        series(files, bins=args.bins, out_json=args.series_out or None, plot=args.plot or None); return

    from bb_panq_functions import GNNDecoder, collate, surface_code_edges, generate_syndrome_error_volume, adapt_trainset, bb_code, load_model
    from torch.utils.data import DataLoader
    device = torch.device("cuda:0") if torch.cuda.is_available() and not args.cpu else torch.device("cpu")
    torch.manual_seed(args.seed); np.random.seed(args.seed)                      # same order as bb_panq_deg.py -> 'init' reproduces that seed's initial weights
    code = bb_code(args.d)
    gnn = GNNDecoder(dist=args.d, n_node_inputs=4, n_node_outputs=4, n_iters=args.n_iters, n_node_features=args.n_node_features,
                     n_edge_features=args.n_edge_features, msg_net_size=args.msg_net_size, msg_net_dropout_p=0.05, gru_dropout_p=0.05).to(device)
    src, tgt = surface_code_edges(code); GNNDecoder.surface_code_edges = (torch.LongTensor(src), torch.LongTensor(tgt))
    GNNDecoder.hxperp = torch.FloatTensor(code.hx_perp).to(device); GNNDecoder.hzperp = torch.FloatTensor(code.hz_perp).to(device); GNNDecoder.device = device
    if args.model != "init": load_model(gnn, args.model, device)
    gs = GradStats(code, basis=args.basis, device=device, tau=args.tau, nz_q=args.nz_q)
    row_iters = [int(x) for x in args.row_iters.split(",") if x.strip() != ""] or None
    error_model = [0.34, 0.32, 0.34]
    base = args.tag or (f"init_seed{args.seed}" if args.model == "init" else os.path.splitext(os.path.basename(args.model))[0])
    dists = [("trainU%g" % args.pmax_train, args.pmax_train, True)] if args.pmax_train > 0 else [("p%g" % p, p, False) for p in map(float, args.p.split(","))]
    out = {"args": vars(args), "tag": base, "basis_info": gs.info, "records": []}
    print(f"{base}  basis={args.basis} rows={gs.info['rows']}  device={device}  {'train' if args.train_mode else 'eval'} mode")
    for name, p, train_like in dists:
        vol = generate_syndrome_error_volume(code, error_model, p=p, batch_size=args.n, for_training=train_like)
        loader = DataLoader(adapt_trainset(vol, code, num_classes=4, for_training=False), batch_size=args.batch_size, collate_fn=collate, shuffle=False)
        batches = []
        for inputs, targets, src_ids, dst_ids in loader:
            batches.append(gs.measure(gnn, inputs.to(device), targets.to(device), src_ids.to(device), dst_ids.to(device), train_mode=args.train_mode, row_iters=row_iters))
        rec = {"dist": name, "p": p, "n": args.n, "pooled": pool(batches), "batches": batches}; out["records"].append(rec); s = _Nan(rec["pooled"])
        print(f"  {name:10s} |g_theta| box {s['param_grad_norm_boxplus']:.3g} sine {s['param_grad_norm_sine']:.3g} ce {s['param_grad_norm_ce']:.3g} | "
              f"rows violated {100*s['frac_violated']:.2f}% conf-violated {100*s['frac_conf_violated']:.2f}% conf-satisfied {100*s['frac_conf_satisfied']:.2f}% | "
              f"conf-violated rows: f_box {s['conf_violated_mean_f_box']:.3f} f_sin {s['conf_violated_mean_f_sin']:.3f} nz_sin {s['conf_violated_nz_sin']:.3f} | "
              f"violated rows: G_box {_g(s,'violated_G_box'):.3g} G_sin {_g(s,'violated_G_sin'):.3g} nzG_box {_g(s,'violated_nzG2_box'):.3f} nzG_sin {_g(s,'violated_nzG2_sin'):.3f} | "
              f"conf-satisfied rows: f_box {s['conf_satisfied_mean_f_box']:.2e} f_sin {s['conf_satisfied_mean_f_sin']:.3f} | mean|LLR| {s['lam_mean_abs']:.1f} max {s['lam_max_abs']:.0f}", flush=True)
    os.makedirs(args.out_dir, exist_ok=True)
    fn = os.path.join(args.out_dir, f"{base}_{args.basis}_{'-'.join(d[0] for d in dists)}.json")
    with open(fn, "w") as f: json.dump(out, f, indent=1)
    print("[saved]", fn)


if __name__ == "__main__":
    main()
