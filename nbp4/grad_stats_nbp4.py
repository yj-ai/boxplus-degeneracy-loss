"""Gradient statistics of the two degeneracy losses (boxplus, sine) in the NBP4 host, measured on the same decoder state and batch.

Modes
  train    the training loop of train_toric_deg.py (same seeds, error stream, optimizer, clipping, evaluation) plus a measurement on the
           training batch before the step at batch 1, every --meas_every batches and the last batch  -> <out>/grad.jsonl
  measure  the same measurement on saved weights (--weights <run folder>) or on the BP initialisation (--weights init)
  weights  movement of saved weights from their initial value 1 and sign agreement of the movement between runs (--runs A B ...)
  summary  compact table of grad.jsonl files (--runs <folder> ...)

Each record: both losses on all rows of S_perp=[Gx;Gz] with the per-sample minimum over iterations (the training objective), their
gradients with respect to all decoder weights (torch.autograd.grad, .grad untouched), norms per weight group, share of entries above the
clip threshold at several loss scales, cosine / sign agreement between the two losses, the clipped updates, and the per-row input-level
statistics of rowgrad_core.py at each sample's minimising iteration (of either loss) and at the last iteration, for all rows, the pure
stabilizer rows and the rows with a logical component. Output goes to --out_root (default training_results/deg_gradlog).
"""
import argparse, os, sys, json, time, math, glob
p = argparse.ArgumentParser()
p.add_argument('mode', choices=['train', 'measure', 'weights', 'summary'])
p.add_argument('--L', type=int, default=10); p.add_argument('--variant', choices=['nbp4', 'nobp4'], default='nbp4')
p.add_argument('--loss', choices=['sine', 'boxplus', 'boxplus_linear'], default='boxplus')
p.add_argument('--row_reduction', choices=['sum', 'mean'], default='sum'); p.add_argument('--rows', choices=['all', 'L', 'H'], default='all')
p.add_argument('--m', type=int, default=None); p.add_argument('--iters', type=int, default=None); p.add_argument('--n_batches', type=int, default=None)
p.add_argument('--eps', type=str, default=None); p.add_argument('--ep0', type=float, default=None); p.add_argument('--w_r', type=float, default=None)
p.add_argument('--batch', type=int, default=120); p.add_argument('--lr', type=float, default=1.0); p.add_argument('--lr_end', type=float, default=0.1)
p.add_argument('--sched_iters', type=int, default=None)
p.add_argument('--clip', type=float, default=1e-3); p.add_argument('--clip_all', action='store_true')
p.add_argument('--loss_scale', type=float, default=1.0)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--eval_every', type=int, default=100); p.add_argument('--eval_n', type=int, default=600); p.add_argument('--eval_eps', type=str, default='0.05,0.08')
p.add_argument('--out_root', default='training_results/deg_gradlog'); p.add_argument('--tag', default='')
p.add_argument('--gpu', type=str, default='0'); p.add_argument('--cpu', action='store_true')
p.add_argument('--meas_every', type=int, default=50, help='train: measure at batch 1, every this many batches and the last batch')
p.add_argument('--tau', type=float, default=4.0, help='row confidence threshold min_i |lambda_i| >= tau')
p.add_argument('--weights', default='init', help="measure: run folder holding toric_<n>_<k>_<m>/weights_*.pt, or 'init'")
p.add_argument('--meas_batches', type=int, default=5, help='measure: number of batches')
p.add_argument('--runs', nargs='*', default=[], help='weights / summary: run folders')
p.add_argument('--steps', type=str, default='1,100,500,1000,2000', help='summary: batches to print')
args = p.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = '' if args.cpu else args.gpu
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); os.chdir(HERE)

SCALES = (0.1, 0.38, 1.0, 3.0)                  # loss scales at which the share of entries above the clip threshold is reported
GROUPS = ('llr', 'vn', 'cn', 'llr_free')        # llr/vn/cn: indices < iters (clipped by the training loop); llr_free: weights_llr[iters] (not clipped)


def _f(x, nd=5):
    x = float(x); return float(f"{x:.{nd}g}") if math.isfinite(x) else float('nan')


def _flat(ts):
    return torch.cat([t.reshape(-1) for t in ts]) if len(ts) else torch.zeros(0)


def _cos(a, b):
    d = a.norm() * b.norm(); return _f((a * b).sum() / d) if float(d) > 0 else float('nan')


def _sign(a, b):
    m = (a != 0) & (b != 0); return _f((torch.sign(a[m]) == torch.sign(b[m])).float().mean()) if bool(m.any()) else float('nan')


# summary / weights modes
def load_w(run):
    d = glob.glob(os.path.join(run, 'toric_*', 'weights_llr.pt')); assert d, f'no weights under {run}'
    d = os.path.dirname(d[0]); return {k: [t.detach().float().cpu() for t in torch.load(os.path.join(d, f'weights_{k}.pt'), map_location='cpu')] for k in ('llr', 'vn', 'cn')}


def split_w(w):
    it = len(w['cn']); return {'llr': _flat(w['llr'][:it]), 'vn': _flat(w['vn'][:it]), 'cn': _flat(w['cn'][:it]), 'llr_free': _flat(w['llr'][it:])}


if args.mode == 'weights':
    D = {}
    for r in args.runs:
        d = {g: v - 1.0 for g, v in split_w(load_w(r)).items()}; D[r] = d
        cl = torch.cat([d['llr'], d['vn'], d['cn']]); mv = cl[cl != 0].abs()
        print(f"{os.path.basename(r.rstrip('/'))}: clipped weights moved {int((cl != 0).sum())}/{cl.numel()} max {_f(mv.max(), 3)} mean {_f(mv.mean(), 3)} median {_f(mv.median(), 3)}"
              f" | per group max " + " ".join(f"{g} {_f(d[g].abs().max(), 3)}" for g in GROUPS) + f" | llr_free mean {_f(d['llr_free'].abs().mean(), 3)}")
    rs = list(D)
    for i in range(len(rs)):
        for j in range(i + 1, len(rs)):
            a, b = D[rs[i]], D[rs[j]]; ca = torch.cat([a['llr'], a['vn'], a['cn']]); cb = torch.cat([b['llr'], b['vn'], b['cn']])
            print(f"  {os.path.basename(rs[i].rstrip('/'))} vs {os.path.basename(rs[j].rstrip('/'))}: clipped sign {_sign(ca, cb):.4f} cos {_cos(ca, cb):.4f} | "
                  + " | ".join(f"{g} sign {_sign(a[g], b[g]):.3f} cos {_cos(a[g], b[g]):.3f}" for g in GROUPS))
    sys.exit(0)

if args.mode == 'summary':
    want = [int(s) for s in args.steps.split(',')]
    for r in args.runs:
        f = r if r.endswith('.jsonl') else os.path.join(r, 'grad.jsonl')
        recs = [json.loads(l) for l in open(f) if l.strip()]; by = {x['step']: x for x in recs}
        print(f"== {r}  ({len(recs)} records)")
        print(" step   Lbox    Lsin  | |g|box   |g|sin  | clip% box@1 box@.38 sin@1 | cos   sign%  cosU(1,1) cosU(.38,1) | free share box sin | cviol% view=min_box: nzG box sin | G viol box sin")
        for s in want:
            if s not in by: continue
            x = by[s]; g = x['grad']; rw = x['rows']['min_box']['all']
            print(f"{s:5d} {x['loss']['min_box']:7.3f} {x['loss']['min_sin']:7.3f} | {g['box']['norm']:8.3g} {g['sin']['norm']:8.3g} | "
                  f"{100*g['box']['frac_clip_s1.0']:9.1f} {100*g['box']['frac_clip_s0.38']:7.1f} {100*g['sin']['frac_clip_s1.0']:5.1f} | "
                  f"{g['pair']['cos_clipped']:5.2f} {100*g['pair']['sign_clipped']:5.1f} {g['pair']['cos_upd_box1_sin1']:9.2f} {g['pair']['cos_upd_box0.38_sin1']:11.2f} | "
                  f"{g['box']['free_share_s1.0']:14.3f} {g['sin']['free_share_s1.0']:5.3f} | {100*rw.get('frac_conf_violated', float('nan')):6.2f} "
                  f"{rw.get('conf_violated_nzG2_box', float('nan')):18.3f} {rw.get('conf_violated_nzG2_sin', float('nan')):5.3f} | {rw.get('violated_G_box', float('nan')):8.3g} {rw.get('violated_G_sin', float('nan')):8.3g}")
    sys.exit(0)

# decoder set-up (as train_toric_deg.py)
from nbp_deg import NBP_deg
from deg_loss_nbp4 import phi_exact, boxplus_loss, sine_loss_ref, stabilizer_row_mask
from rowgrad_core import edge_grads, row_stats, pool_parts

TABLE1 = {4: (0.45, 1.0), 6: (0.35, 0.1), 8: (0.37, 0.1), 10: (0.45, 0.15)}
n, k = 2 * args.L * args.L, 2
if args.variant == 'nbp4':
    m = args.m if args.m is not None else n - k; iters = args.iters if args.iters is not None else 25; n_batches = args.n_batches if args.n_batches is not None else 2000
    eps = [float(x) for x in args.eps.split(',')] if args.eps else [round(0.02 + 0.01 * i, 4) for i in range(6)]
    ep0 = args.ep0 if args.ep0 is not None else 0.1; w_r = args.w_r
else:
    m = args.m if args.m is not None else 3 * n; iters = args.iters if args.iters is not None else 18; n_batches = args.n_batches if args.n_batches is not None else 200
    eps = [float(x) for x in args.eps.split(',')] if args.eps else [round(0.06 + 0.01 * i, 4) for i in range(6)]
    e0, wr = TABLE1.get(args.L, (0.45, 0.15)); ep0 = args.ep0 if args.ep0 is not None else e0; w_r = args.w_r if args.w_r is not None else wr
sched_iters = args.sched_iters or max(n_batches, 1)
assert args.batch % len(eps) == 0, 'batch must be a multiple of the number of training eps'
assert os.path.abspath(args.out_root) != os.path.abspath('training_results/deg'), 'use an output root other than the folder of the training runs'
sc = '' if args.loss_scale == 1.0 else f'_s{args.loss_scale:g}'
if args.mode == 'train':
    tag = args.tag or f"{args.variant}_L{args.L}_m{m}_it{iters}_{args.loss}{'' if args.rows == 'all' else '_rows' + args.rows}{sc}_seed{args.seed}"
else:
    src = 'init' if args.weights == 'init' else os.path.basename(args.weights.rstrip('/'))
    tag = args.tag or f"measure_{src}"
out_dir = os.path.join(args.out_root, tag); os.makedirs(out_dir, exist_ok=True)
torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed); rng_eval = np.random.default_rng(args.seed + 10_000)
fw = None
if args.mode == 'measure' and args.weights != 'init':
    fw = os.path.join(os.path.abspath(args.weights), f"toric_{n}_{k}_{m}", ""); assert os.path.exists(fw + 'weights_llr.pt'), fw
dec = NBP_deg(n, k, m, m // 2, m // 2, 'toric', iters, batch_size=args.batch, folder_weights=fw, loss_kind=args.loss, save_dir=out_dir, w_r=w_r, row_reduction=args.row_reduction, rows=args.rows)
device = dec.device


def depolarizing(n, ep, bs, gen=None):
    a = (gen or rng).random((bs, n))
    ex = (a <= 2.0 * ep / 3.0).astype(np.float32)
    ez = np.ones((bs, n), np.float32); ez[a < ep / 3.0] = 0; ez[a > ep] = 0
    return torch.from_numpy(ex), torch.from_numpy(ez)


def make_batch():
    per = args.batch // len(eps); xs, zs = [], []
    for e in eps:
        ex, ez = depolarizing(n, e, per); xs.append(ex); zs.append(ez)
    return torch.cat(xs), torch.cat(zs)


def evaluate(n_samples, ep_list):
    rows = []
    for e in ep_list:
        sm, sc_ = [], []
        for s0 in range(0, n_samples, 100):
            ex, ez = depolarizing(n, e, min(100, n_samples - s0), rng_eval)
            a, b, _ = dec.decode_eval(ex, ez, ep0); sm.append(a.cpu()); sc_.append(b.cpu())
        syn_match = torch.cat(sm); success = torch.cat(sc_)
        fl = (~syn_match).float().mean().item(); unfl = (syn_match & ~success).float().mean().item()
        rows.append({'eps': e, 'FER': 1 - success.float().mean().item(), 'flagged': fl, 'unflagged': unfl, 'n': int(success.numel())})
    return rows


# measurement
Gx_all, Gz_all = dec.Gx[0], dec.Gz[0]
mx = torch.from_numpy(stabilizer_row_mask(Gx_all.cpu().numpy(), dec.Hx[0].cpu().numpy())).to(Gx_all.device)
mz = torch.from_numpy(stabilizer_row_mask(Gz_all.cpu().numpy(), dec.Hz[0].cpu().numpy())).to(Gz_all.device)
ROWSETS = {'all': (Gx_all, Gz_all), 'stab': (Gx_all[mx], Gz_all[mz]), 'logc': (Gx_all[~mx], Gz_all[~mz])}   # logc: rows with a logical component


def bp_outputs(ex, ez):
    """The statements of NBP_oc.forward up to the per-iteration outputs; returns the list of Tau_all (one per iteration, with graph)."""
    dec.errorx = ex.to(device); dec.errorz = ez.to(device)
    dec.qx = torch.zeros_like(dec.errorx); dec.qz = torch.zeros_like(dec.errorx); dec.qy = torch.zeros_like(dec.errorx); dec.qi = torch.ones_like(dec.errorx)
    dec.qx[dec.errorx == 1] = 1; dec.qx[dec.errorz == 1] = 0
    dec.qz[dec.errorz == 1] = 1; dec.qz[dec.errorx == 1] = 0
    dec.qy[dec.errorz == 1] = 1; dec.qy[dec.errorx != dec.errorz] = 0
    dec.qi[dec.errorx == 1] = 0; dec.qi[dec.errorz == 1] = 0
    dec.syn = dec.calculate_self_syn()
    llr = np.log(3 * (1 - ep0) / ep0)
    c2v = torch.zeros((ex.shape[0], dec.m_oc, dec.n)).to(device); dec.batch_size = ex.shape[0]
    v2c, _, _ = dec.variable_node_update(c2v, llr, dec.weights_vn[0], dec.weights_llr[0])
    out = []
    for i in range(dec.n_iterations):
        c2v = dec.check_node_update(v2c, dec.weights_cn[i])
        v2c, Tau, Tau_all = dec.variable_node_update(c2v, llr, dec.weights_vn[i + 1], dec.weights_llr[i + 1])
        out.append(Tau_all)
    return out


def grad_stats(gb, gs):
    nl, nv = len(dec.weights_llr), len(dec.weights_vn)
    def split(g): return {'llr': g[:iters], 'vn': g[nl:nl + iters], 'cn': g[nl + nv:nl + nv + iters], 'llr_free': g[iters:nl], 'vn_free': g[nl + iters:nl + nv]}
    P = {'box': split(gb), 'sin': split(gs)}; F = {k_: {g: _flat(v) for g, v in d.items()} for k_, d in P.items()}
    C = {k_: torch.cat([F[k_]['llr'], F[k_]['vn'], F[k_]['cn']]) for k_ in P}                     # entries clipped by the training loop
    def upd(k_, s): return torch.clamp(s * C[k_], -args.clip, args.clip)
    def free(k_, s): return torch.clamp(s * F[k_]['llr_free'], -args.clip, args.clip) if args.clip_all else s * F[k_]['llr_free']
    out = {}
    for k_ in P:
        a = C[k_].abs(); nz = a[a > 0]; d = {'n': int(a.numel()), 'n_nonzero': int(nz.numel()), 'norm': _f(C[k_].norm()), 'max_abs': _f(a.max())}
        if nz.numel(): d['mean_abs_nz'] = _f(nz.mean()); d['median_abs_nz'] = _f(nz.median())
        for s in SCALES:
            d[f'frac_clip_s{s}'] = _f((nz * s > args.clip).float().mean()) if nz.numel() else float('nan')
            u2 = float(upd(k_, s).norm()) ** 2; f2 = float(free(k_, s).norm()) ** 2
            d[f'upd_norm_s{s}'] = _f(math.sqrt(u2)); d[f'free_share_s{s}'] = _f(f2 / (u2 + f2)) if u2 + f2 > 0 else float('nan')
        for g in GROUPS + ('vn_free',):
            d[f'norm_{g}'] = _f(F[k_][g].norm()); d[f'max_{g}'] = _f(F[k_][g].abs().max()) if F[k_][g].numel() else 0.0
        out[k_] = d
    pr = {'cos_clipped': _cos(C['box'], C['sin']), 'sign_clipped': _sign(C['box'], C['sin']),
          'cos_upd_box1_sin1': _cos(upd('box', 1.0), upd('sin', 1.0)), 'cos_upd_box0.38_sin1': _cos(upd('box', 0.38), upd('sin', 1.0)),
          'cos_upd_box0.38_box1': _cos(upd('box', 0.38), upd('box', 1.0))}
    for g in GROUPS: pr[f'cos_{g}'] = _cos(F['box'][g], F['sin'][g]); pr[f'sign_{g}'] = _sign(F['box'][g], F['sin'][g])
    out['pair'] = pr
    bi = {'norm_box': [], 'norm_sin': [], 'clip_box': [], 'clip_sin': [], 'sign': []}                                   # per BP iteration index (weights of index i)
    for i in range(iters):
        a = _flat([P['box'][g][i] for g in ('llr', 'vn', 'cn')]); b = _flat([P['sin'][g][i] for g in ('llr', 'vn', 'cn')])
        bi['norm_box'].append(_f(a.norm(), 4)); bi['norm_sin'].append(_f(b.norm(), 4)); bi['sign'].append(_f(_sign(a, b), 4))
        for nm, t in (('clip_box', a), ('clip_sin', b)):
            z = t.abs(); z = z[z > 0]; bi[nm].append(_f((z > args.clip).float().mean(), 4) if z.numel() else float('nan'))
    out['by_iter'] = bi
    return out


def measure(ex, ez):
    T = bp_outputs(ex, ez)
    box = torch.stack([boxplus_loss(t, dec.qx, dec.qz, dec.qy, Gx_all, Gz_all, "sum")[0] for t in T], 1)              # [B, iters]
    sin = torch.stack([sine_loss_ref(t, dec.qx, dec.qz, dec.qy, Gx_all, Gz_all)[0] for t in T], 1)
    ib = torch.min(box, dim=1)[1]; isn = torch.min(sin, dim=1)[1]                                                     # per-sample minimising iteration, as in NBP_oc.forward
    mb = box.gather(1, ib[:, None])[:, 0]; ms = sin.gather(1, isn[:, None])[:, 0]; Lb, Ls = mb.mean(), ms.mean()
    params = list(dec.weights_llr) + list(dec.weights_vn) + list(dec.weights_cn)
    gb = torch.autograd.grad(Lb, params, retain_graph=True, allow_unused=True)
    gs = torch.autograd.grad(Ls, params, allow_unused=True)
    gb = [torch.zeros_like(w) if g is None else g.detach() for g, w in zip(gb, params)]
    gs = [torch.zeros_like(w) if g is None else g.detach() for g, w in zip(gs, params)]
    last = iters - 1
    rec = {'loss': {'min_box': _f(Lb, 7), 'min_sin': _f(Ls, 7), 'mean_box': _f(box.mean()), 'mean_sin': _f(sin.mean()), 'last_box': _f(box[:, -1].mean()), 'last_sin': _f(sin[:, -1].mean()),
                    'argmin_box_mean': _f(ib.float().mean()), 'argmin_sin_mean': _f(isn.float().mean()), 'argmin_box_last': _f((ib == last).float().mean()),
                    'argmin_sin_last': _f((isn == last).float().mean()), 'argmin_same': _f((ib == isn).float().mean())},
           'grad': grad_stats(gb, gs)}
    # per-row statistics on the decoder outputs (no graph)
    Tst = torch.stack([t.detach().float() for t in T], 0); ar = torch.arange(Tst.shape[1], device=Tst.device)
    views = {'min_box': Tst[ib, ar], 'min_sin': Tst[isn, ar], 'last': Tst[-1]}
    eX = ((dec.qz + dec.qy) > 0).float(); eZ = ((dec.qx + dec.qy) > 0).float()
    rows = {}; chk = {}
    for vname, Tv in views.items():
        rows[vname] = {}
        for sname, (MX, MZ) in ROWSETS.items():
            parts = []; lb = 0.; ls = 0.
            for lam, e, M in ((Tv[:, 0, :], eX, MX), (Tv[:, 1, :], eZ, MZ)):
                row, vn = M.nonzero(as_tuple=True); R = M.shape[0]
                c = edge_grads(lam, e, row, vn, R, phi_exact, sine_form="nbp4")
                parts.append(row_stats(c, lam, row, vn, R, M.sum(1).cpu().numpy(), tau=args.tau))
                lb = lb + c['l_box'].sum(1); ls = ls + c['l_sin'].sum(1)
            rows[vname][sname] = pool_parts(parts)
            if sname == 'all' and vname == 'min_box': chk['rowsum_box_rel'] = _f(((lb - mb.detach()).abs() / mb.detach().abs().clamp_min(1e-6)).max(), 3)
            if sname == 'all' and vname == 'min_sin': chk['rowsum_sin_rel'] = _f(((ls - ms.detach()).abs() / ms.detach().abs().clamp_min(1e-6)).max(), 3)
    rec['rows'] = rows; rec['check'] = chk
    return rec


meta = {'args': vars(args), 'n': n, 'k': k, 'm': m, 'iters': iters, 'n_batches': n_batches, 'eps_train': eps, 'ep0': ep0, 'w_r': w_r, 'sched_iters': sched_iters, 'device': device, 'tag': tag,
        'G_rows': int(dec.G_rows), 'loss_rows': args.rows, 'loss_rows_per_type': dec.n_rows, 'weights_dir': dec.weights_path(),
        'rowsets_per_type': {s: [int(a.shape[0]), int(b.shape[0])] for s, (a, b) in ROWSETS.items()}, 'scales': SCALES}
print(json.dumps(meta, indent=1))

if args.mode == 'measure':
    for w in list(dec.weights_llr) + list(dec.weights_vn) + list(dec.weights_cn): w.requires_grad_(True)
    rng = np.random.default_rng(args.seed + 20_000)                                                                   # own error stream
    with open(os.path.join(out_dir, 'meta.json'), 'w') as f: json.dump(meta, f, indent=1)
    with open(os.path.join(out_dir, 'grad.jsonl'), 'w') as f:
        for j in range(1, args.meas_batches + 1):
            ex, ez = make_batch(); rec = measure(ex, ez); rec['step'] = j; f.write(json.dumps(rec) + '\n'); f.flush()
            g = rec['grad']
            print(f"batch {j}: Lbox {rec['loss']['min_box']:.4f} Lsin {rec['loss']['min_sin']:.4f} |g| {g['box']['norm']:.3g} {g['sin']['norm']:.3g} clip% {100*g['box']['frac_clip_s1.0']:.1f} {100*g['sin']['frac_clip_s1.0']:.1f}"
                  f" cos {g['pair']['cos_clipped']:.3f} sign {g['pair']['sign_clipped']:.3f} check {rec['check']}", flush=True)
    sys.exit(0)

# train mode
opt = torch.optim.SGD([{'params': dec.weights_llr, 'lr': args.lr}, {'params': dec.weights_vn, 'lr': args.lr}, {'params': dec.weights_cn, 'lr': args.lr}])
sched = torch.optim.lr_scheduler.LinearLR(opt, start_factor=1.0, end_factor=args.lr_end / args.lr, total_iters=sched_iters)
log = {'meta': meta, 'loss': [], 'loss_min': [], 'lr': [], 'eval': []}
eval_eps = [float(x) for x in args.eval_eps.split(',')]
fg = open(os.path.join(out_dir, 'grad.jsonl'), 'w')
t0 = time.time()
for b in range(1, n_batches + 1):
    ex, ez = make_batch()
    rec = None
    if b == 1 or b % args.meas_every == 0 or b == n_batches:
        rec = measure(ex, ez); rec['step'] = b; rec['lr'] = opt.param_groups[0]['lr']
    loss, loss_min = dec(ex, ez, ep0, batch_size=args.batch)
    opt.zero_grad(); (loss_min * args.loss_scale).backward()
    for i in range(iters):
        dec.weights_vn[i].grad.data.clamp_(-args.clip, args.clip); dec.weights_cn[i].grad.data.clamp_(-args.clip, args.clip); dec.weights_llr[i].grad.data.clamp_(-args.clip, args.clip)
    if args.clip_all and dec.weights_llr[iters].grad is not None:
        dec.weights_llr[iters].grad.data.clamp_(-args.clip, args.clip)
    opt.step(); sched.step()
    log['loss'].append(loss.item()); log['loss_min'].append(loss_min.item()); log['lr'].append(sched.get_last_lr()[1])
    if rec is not None:
        rec['train_loss_min'] = loss_min.item(); fg.write(json.dumps(rec) + '\n'); fg.flush()
    if b % 10 == 0 or b == 1:
        print(f"batch {b}/{n_batches} loss {loss.item():.4f} loss_min {loss_min.item():.4f} lr {sched.get_last_lr()[1]:.3f} [{time.time()-t0:.0f}s]", flush=True)
    if b % args.eval_every == 0 or b == n_batches:
        rows = evaluate(args.eval_n, eval_eps); log['eval'].append({'batch': b, 'rows': rows, 'time_s': time.time() - t0})
        print("  eval " + " | ".join(f"eps {r['eps']}: FER {r['FER']:.4f} flagged {r['flagged']:.4f} unflagged {r['unflagged']:.4f}" for r in rows), flush=True)
        dec.save_weights()
        with open(os.path.join(out_dir, 'log.json'), 'w') as f: json.dump(log, f, indent=1)
fg.close()
dec.save_weights(); log['time_s'] = time.time() - t0
with open(os.path.join(out_dir, 'log.json'), 'w') as f: json.dump(log, f, indent=1)
np.save(os.path.join(out_dir, 'loss_min.npy'), np.array(log['loss_min']))
print(f"done in {(time.time()-t0)/60:.1f} min; gradient records in {os.path.join(out_dir, 'grad.jsonl')}")
