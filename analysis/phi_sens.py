"""Numerical sensitivity of the phi-domain evaluation of the boxplus row term softplus(-Lambda_r). Run from astra/.
  python ../analysis/phi_sens.py                       (part A only)
  python ../analysis/phi_sens.py --astra               (parts A and C)
  python ../analysis/phi_sens.py --nbp4 ../nbp4        (parts A and B)
CPU only.
A  Synthetic rows. Float32 gradient of the row term with respect to the member LLRs against a float64 reference, for
     phi/Astra   sign * phi(sum phi(|l|)),  phi(x) = log1p(2/expm1(clamp(x, max=80) + 1e-15))      (deg_loss.py)
     phi/NBP4    the same with                phi(x) = log1p(2/expm1(clamp(x, 1e-15, 80)))            (deg_loss_nbp4.py)
     phi with other caps and floors,
     product     -log(clamp(1 - P_odd, e^-100)),  P_odd = (1 - prod_i (1 - 2 q_i)) / 2                 (probability product)
     tanh        softplus(-2 atanh(prod_i tanh(l_i / 2)))                                              (no clamp)
   G = sum_i |d softplus(-Lambda_r) / d lambda_i| is the row gradient.
C  (--astra) Outputs of Astra decoders at several training epochs on training-distribution blocks, all 30 GNN iterations (the loss acts on every iteration): same comparison.
B  Outputs of trained NBP4 decoders on training-distribution batches, at each sample's loss-minimising iteration (the training objective):
   the same comparison on the gradient of the summed row terms with respect to the decoder outputs, and how many rows reach the clamps."""
import argparse, math, os, sys, tempfile
ap = argparse.ArgumentParser(); ap.add_argument("--nbp4", default=""); ap.add_argument("--batches", type=int, default=5); ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--astra", action="store_true", help="part C: trained Astra decoders (run from astra/)"); ap.add_argument("--astra_blocks", type=int, default=256); ap.add_argument("--skip_a", action="store_true")
args = ap.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch
import torch.nn.functional as F
torch.set_num_threads(args.threads)


# implementations: (lam, e, M) -> row terms [B, R]
def phi_c(x, cap, floor, add):
    if cap is not None: x = torch.clamp(x, max=cap)
    x = x + floor if add else torch.clamp(x, min=floor)
    return torch.log1p(2. / torch.expm1(x))


def rows_phi(lam, e, M, cap=80., floor=1e-15, add=False):
    res = (1. - 2. * e) * lam; Mt = M.t()
    s = phi_c(res.abs(), cap, floor, add) @ Mt
    sign = 1. - 2. * torch.remainder((res < 0).to(lam.dtype) @ Mt, 2.)
    return F.softplus(-sign * phi_c(s, cap, floor, add))


def rows_product(lam, e, M):
    p = torch.sigmoid(-lam); q = e * (1. - p) + (1. - e) * p
    fac = 1. - 2. * M[:, None, :] * q[None, :, :]
    P_odd = 0.5 * (1. - torch.prod(fac, dim=-1))
    return (-torch.log(torch.clamp(1. - P_odd, min=math.exp(-100.)))).t()


def rows_tanh(lam, e, M):
    res = (1. - 2. * e) * lam
    t = torch.prod(1. - M[:, None, :] * (1. - torch.tanh(res / 2.))[None, :, :], dim=-1)
    return F.softplus(-2. * torch.atanh(t)).t()


IMPL = {"phi/Astra": lambda l, e, M: rows_phi(l, e, M, 80., 1e-15, True), "phi/NBP4": lambda l, e, M: rows_phi(l, e, M, 80., 1e-15, False),
        "product": rows_product, "tanh": rows_tanh}
VAR = {"cap 40": lambda l, e, M: rows_phi(l, e, M, 40., 1e-15, False), "cap 20": lambda l, e, M: rows_phi(l, e, M, 20., 1e-15, False),
       "no cap": lambda l, e, M: rows_phi(l, e, M, None, 1e-15, False), "floor 1e-7": lambda l, e, M: rows_phi(l, e, M, 80., 1e-7, False),
       "floor 1e-30": lambda l, e, M: rows_phi(l, e, M, 80., 1e-30, False), "floor 1e-37": lambda l, e, M: rows_phi(l, e, M, 80., 1e-37, False)}


def ref_rows(lam, e, M):  # float64, floor 1e-300, no cap
    return rows_phi(lam.double(), e.double(), M.double(), None, 1e-300, False)


def grad_of(fn, lam, e, M, dtype):
    l = lam.to(dtype).clone().requires_grad_(True)
    out = fn(l, e.to(dtype), M.to(dtype)); out.sum().backward()
    return l.grad.double(), out.detach().double()


def cmp(fn, lam, e, M):
    """float32 gradient against the float64 reference: (relative L2 error, G float32 per row-batch mean, G reference, nan/inf entries)."""
    g, _ = grad_of(fn, lam, e, M, torch.float32); gr, _ = grad_of(ref_rows, lam, e, M, torch.float64)
    bad = int((~torch.isfinite(g)).sum())
    err = float("nan") if bad else float((g - gr).norm() / gr.norm().clamp_min(1e-300))
    return err, (float("nan") if bad else float(g.abs().sum())), float(gr.abs().sum()), bad


def fmt(x):
    if x != x: return "     nan"
    if x == 0: return "       0"
    return f"{x:8.1e}" if (abs(x) < 1e-3 or abs(x) >= 1e3) else f"{x:8.4f}"


if not args.skip_a:
    # A0 reference against the closed form in 60 digits
    import mpmath as mp
    mp.mp.dps = 60
    worst = 0.
    for w, m in [(4, 3.), (6, 12.), (12, 25.), (36, 40.), (6, 60.)]:
        lam = torch.full((1, w), m, dtype=torch.float64); lam[0, 0] = -m; lam[0, 1:] += torch.arange(w - 1) * 0.37
        e = torch.zeros(1, w); M = torch.ones(1, w)
        gr, _ = grad_of(ref_rows, lam, e, M, torch.float64)
        ls = [mp.mpf(float(x)) for x in lam[0]]; T = mp.mpf(1)
        for x in ls: T *= mp.tanh(x / 2)
        Lam = 2 * mp.atanh(T)
        for i, x in enumerate(ls):
            exact = -(1 / (1 + mp.exp(Lam))) * mp.sinh(Lam) / mp.sinh(x)       # d softplus(-Lam)/d lam_i = -sigma(-Lam) sinh(Lam)/sinh(lam_i)
            worst = max(worst, abs(float((mp.mpf(float(gr[0, i])) - exact) / exact)))
    print(f"# A0 float64 reference against the closed form -sigma(-Lambda) sinh(Lambda)/sinh(lambda_i) in 60 digits: worst relative error {worst:.1e}")

    # A1 violated row, all members at the same confidence m
    MS = [2, 5, 8, 10, 12, 14, 15, 16, 17, 17.5, 18, 20, 25, 30, 33, 34, 35, 36, 37, 38, 40, 45, 50, 60, 70, 79, 81, 88, 90]
    names = list(IMPL) + list(VAR)
    for kind in ("e=0, wrong member has lam=-m", "e=1, wrong member has lam=+m"):
        for w in (4, 6, 12, 36):
            print(f"\n# A1 violated row, weight {w}, every |lam| = m, one wrong member ({kind}): reference G, then relative gradient error (float32 vs float64 reference); nan = non-finite gradient")
            print("     m   ref G  " + " ".join(f"{n:>11s}" for n in names))
            for m in MS:
                lam = torch.full((1, w), float(m)); e = torch.zeros(1, w); M = torch.ones(1, w)
                if kind.startswith("e=0"): lam[0, 0] = -m
                else: e[0, 0] = 1.
                cells = []; refG = None
                for n in names:
                    err, G, refG, bad = cmp({**IMPL, **VAR}[n], lam, e, M); cells.append(fmt(err))
                print(f"  {m:5g} {refG:7.4f}  " + " ".join(f"{c:>11s}" for c in cells))

    # A2 range of exactness on a fine grid
    print("\n# A2 violated row, every |lam| = m (grid 5 ... 100 in steps of 0.25, e=0; reference G >= 0.78 on the whole grid): largest m with relative gradient error <= 1e-4 / <= 1e-2 for all smaller m | smallest m where the float32 row gradient G is below 1 % of the reference or non-finite")
    grid = [0.25 * i for i in range(20, 401)]
    for n in names:
        cells = []
        for w in (4, 6, 12, 36):
            ok4 = ok2 = 0.; dead = None; f4 = f2 = True
            for m in grid:
                lam = torch.full((1, w), float(m)); lam[0, 0] = -m; e = torch.zeros(1, w); M = torch.ones(1, w)
                err, G, refG, bad = cmp({**IMPL, **VAR}[n], lam, e, M)
                if f4 and not bad and err <= 1e-4: ok4 = m
                else: f4 = False
                if f2 and not bad and err <= 1e-2: ok2 = m
                else: f2 = False
                if dead is None and (bad or G < 0.01 * refG): dead = m
            cells.append(f"w={w}: {ok4:6.2f} / {ok2:6.2f} | {'none' if dead is None else f'{dead:.2f}'}")
        print(f"  {n:12s} " + "   ".join(cells))

    # A3 satisfied rows
    print("\n# A3 satisfied row, every lam = +m (grid 5 ... 100): largest absolute gradient difference from the reference over the grid | first m with a non-finite gradient")
    for n in names:
        cells = []
        for w in (4, 6, 12, 36):
            worst = 0.; first_bad = None
            for m in grid:
                lam = torch.full((1, w), float(m)); e = torch.zeros(1, w); M = torch.ones(1, w)
                g, _ = grad_of({**IMPL, **VAR}[n], lam, e, M, torch.float32); gr, _ = grad_of(ref_rows, lam, e, M, torch.float64)
                if not bool(torch.isfinite(g).all()):
                    if first_bad is None: first_bad = m
                else: worst = max(worst, float((g - gr).abs().max()))
            cells.append(f"w={w}: {worst:8.1e} | {'none' if first_bad is None else f'{first_bad:.2f}'}")
        print(f"  {n:12s} " + "   ".join(cells))

    # A4 rows with unequal confidences
    print("\n# A4 2000 random violated rows per cell, |lam| uniform on [m, m+10], odd number of wrong members: median / maximum relative gradient error per row (float32 vs reference), non-finite rows")
    gen = torch.Generator().manual_seed(1)
    for w in (4, 6, 12, 36):
        print(f"  weight {w}")
        for m in (0, 5, 10, 15, 20, 25, 30, 40, 60):
            B = 2000; mag = m + 10. * torch.rand(B, w, generator=gen); wrong = torch.zeros(B, w)
            k = 1 + 2 * torch.randint(0, (w + 1) // 2, (B,), generator=gen)
            for b in range(B): wrong[b, torch.randperm(w, generator=gen)[:int(k[b])]] = 1.
            e = (torch.rand(B, w, generator=gen) < 0.5).float()
            lam = mag * (1. - 2. * wrong) * (1. - 2. * e)                       # residual (1-2e) lam is negative exactly on the wrong members
            cells = []
            for n in ("phi/Astra", "phi/NBP4", "product", "tanh"):
                out = []
                l32 = lam.clone().requires_grad_(True); r = IMPL[n](l32[:, None, :].reshape(B, w), e, torch.ones(1, w))
                # one row per sample: rows_* return [B, 1] for a single all-ones row
                r.sum().backward(); g = l32.grad.double()
                l64 = lam.double().clone().requires_grad_(True); ref_rows(l64, e, torch.ones(1, w)).sum().backward(); gr = l64.grad
                fin = torch.isfinite(g).all(1); rel = ((g - gr).norm(dim=1) / gr.norm(dim=1).clamp_min(1e-300))[fin]
                cells.append(f"{n}: {fmt(float(rel.median()) if rel.numel() else float('nan'))} / {fmt(float(rel.max()) if rel.numel() else float('nan'))} bad {int((~fin).sum()):4d}")
            print(f"    m={m:<3g} " + "   ".join(cells))


# C Astra decoders during and after training
if args.astra:
    sys.path.insert(0, os.getcwd())
    from bb_panq_functions import GNNDecoder, collate, surface_code_edges, generate_syndrome_error_volume, adapt_trainset, bb_code, load_model
    from torch.utils.data import DataLoader
    from deg_loss import DegLoss, indicator_llrs, split_error_targets
    device = torch.device("cpu"); code = bb_code(12)
    src, tgt = surface_code_edges(code); GNNDecoder.surface_code_edges = (torch.LongTensor(src), torch.LongTensor(tgt))
    GNNDecoder.hxperp = torch.FloatTensor(code.hx_perp); GNNDecoder.hzperp = torch.FloatTensor(code.hz_perp); GNNDecoder.device = device
    dl = DegLoss(code, loss="boxplus", basis="dense", device=device, verbose=False); MM = (dl.Mx_t, dl.Mz_t)
    T = "BB_n144_k12_d12_boxplus_dense_seed%d_it30_p0.18_n20000_%s.pth"
    CK = [(f"epoch {ep:<4s} seed {s}", os.path.join("trained_models_deg_gradlog", T % (s, "ep" + ep))) for ep in ("10", "20", "100", "300") for s in (0, 1, 2)]
    CK += [(f"final      seed {s}", os.path.join("trained_models_deg_shuff", T % (s, "best"))) for s in (0, 1, 2)]
    allnames = list(IMPL) + list(VAR)
    print(f"\n# C Astra [[144,12,12]], dense basis, {args.astra_blocks} blocks with p ~ U(0, 0.18) per decoder, outputs of all 30 GNN iterations")
    print("#   columns: rows | median |lam|, share of |lam| > 17.3, max | violated rows, of which min|lam| >= 4, >= 8, >= 13, largest min|lam|"
          " | relative error of the gradient against the float64 reference: " + ", ".join(allnames) + " (nan = non-finite entries)")
    for name, path in CK:
        if not os.path.exists(path): print(f"  {name:18s} missing {path}"); continue
        torch.manual_seed(0); np.random.seed(20261215)
        gnn = GNNDecoder(dist=12, n_node_inputs=4, n_node_outputs=4, n_iters=30, n_node_features=50, n_edge_features=50, msg_net_size=128, msg_net_dropout_p=0.05, gru_dropout_p=0.05)
        load_model(gnn, path, device); gnn.eval()
        vol = generate_syndrome_error_volume(code, [0.34, 0.32, 0.34], p=0.18, batch_size=args.astra_blocks, for_training=True)
        loader = DataLoader(adapt_trainset(vol, code, num_classes=4, for_training=False), batch_size=32, collate_fn=collate, shuffle=False)
        nrow = nviol = v4 = v8 = v13 = 0; maxm = 0.; absl = []; num = {n: 0. for n in allnames}; bad = {n: 0 for n in allnames}; den = 0.
        for inputs, targets, src_ids, dst_ids in loader:
            with torch.no_grad():
                outputs = gnn(inputs, src_ids, dst_ids)
                lx, lz, exs, ezs = [], [], [], []
                for o in outputs:
                    a_, b_ = indicator_llrs(o, code); c_, d_ = split_error_targets(targets, code)
                    lx.append(a_.float()); lz.append(b_.float()); exs.append(c_.float()); ezs.append(d_.float())
            for lam, e, M in ((torch.cat(lx), torch.cat(exs), MM[0]), (torch.cat(lz), torch.cat(ezs), MM[1])):
                res = (1. - 2. * e) * lam; absl.append(lam.abs().flatten())
                viol = torch.remainder(((res < 0).float() @ M.t()), 2.) > 0
                mmin = torch.stack([res.abs()[:, M[r] > 0].min(1)[0] for r in range(M.shape[0])], 1)
                nrow += viol.numel(); nviol += int(viol.sum()); mv = mmin[viol]
                if mv.numel(): v4 += int((mv >= 4).sum()); v8 += int((mv >= 8).sum()); v13 += int((mv >= 13).sum()); maxm = max(maxm, float(mv.max()))
                gr, _ = grad_of(ref_rows, lam, e, M, torch.float64); den += float((gr ** 2).sum())
                for nm in allnames:
                    g, _ = grad_of({**IMPL, **VAR}[nm], lam, e, M, torch.float32); fin = torch.isfinite(g)
                    bad[nm] += int((~fin).sum()); num[nm] += float(((torch.where(fin, g, gr) - gr) ** 2).sum())
        A = torch.cat(absl)
        cells = [f"{nm} " + (f"nan({bad[nm]})" if bad[nm] else f"{math.sqrt(num[nm] / den):.1e}") for nm in allnames]
        print(f"  {name:18s} rows {nrow} | {float(A.median()):5.1f} {float((A > 17.3).float().mean()):.4f} {float(A.max()):5.1f} | {nviol} {v4} {v8} {v13} {maxm:5.2f} | " + ", ".join(cells), flush=True)

if not args.nbp4: sys.exit(0)

# B trained NBP4 decoders
root = os.path.abspath(args.nbp4); os.chdir(root); sys.path.insert(0, root)
from nbp_deg import NBP_deg
from deg_loss_nbp4 import boxplus_loss
n, k, m_rows, iters, ep0, BS = 200, 2, 198, 25, 0.1, 120
EPS = [round(0.02 + 0.01 * i, 4) for i in range(6)]
scratch = tempfile.mkdtemp(prefix="phi_sens_")


def depolarizing(ep, bs, rng):
    a = rng.random((bs, n)); ex = (a <= 2.0 * ep / 3.0).astype(np.float32)
    ez = np.ones((bs, n), np.float32); ez[a < ep / 3.0] = 0; ez[a > ep] = 0
    return torch.from_numpy(ex), torch.from_numpy(ez)


def bp_outputs(dec, ex, ez):  # as grad_stats_nbp4.py
    device = dec.device; dec.errorx = ex.to(device); dec.errorz = ez.to(device)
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


RUNS = [("BP initialisation", None)] + [(f"{loss} seed {s}", f"training_results/deg/nbp4_L10_m198_it25_{loss}_seed{s}") for loss in ("boxplus", "sine") for s in (0, 1, 2)]
print(f"\n# B NBP4 [[200,2,10]], {args.batches} batches of {BS} blocks at p = 0.02 ... 0.07 per decoder, outputs at each block's loss-minimising iteration (boxplus term)")
print("#   columns: rows | median |lam|, share of |lam| > 17.3, > 35.2, >= 80, max | share of rows with every member above 17.3 | share of rows whose row sum is below the floor 1e-15 (satisfied, violated)"
      " | violated rows, their largest min|lam| | relative error of the batch gradient against the float64 reference: " + ", ".join(list(IMPL) + list(VAR)) + " (nan = non-finite entries)")
for name, run in RUNS:
    fw = None if run is None else os.path.join(os.path.abspath(run), f"toric_{n}_{k}_{m_rows}", "")
    with torch.no_grad():
        dec = NBP_deg(n, k, m_rows, m_rows // 2, m_rows // 2, "toric", iters, batch_size=BS, folder_weights=fw, loss_kind="boxplus", save_dir=scratch)
        Gx, Gz = dec.Gx[0].float(), dec.Gz[0].float()
        rng = np.random.default_rng(20261215)
        lams, es, Ms = [], [], []
        for b in range(args.batches):
            xs, zs = zip(*[depolarizing(e_, BS // len(EPS), rng) for e_ in EPS]); ex, ez = torch.cat(xs), torch.cat(zs)
            T = bp_outputs(dec, ex, ez)
            box = torch.stack([boxplus_loss(t, dec.qx, dec.qz, dec.qy, Gx, Gz, "sum")[0] for t in T], 1); ib = torch.min(box, dim=1)[1]
            Tv = torch.stack([t.float() for t in T], 0)[ib, torch.arange(BS)]
            eX = ((dec.qz + dec.qy) > 0).float(); eZ = ((dec.qx + dec.qy) > 0).float()
            lams += [Tv[:, 0, :].clone(), Tv[:, 1, :].clone()]; es += [eX.clone(), eZ.clone()]; Ms += [Gx, Gz]
    A = torch.cat([l.abs().flatten() for l in lams])
    nrow = 0; all17 = 0; sat_s = 0; sat_v = 0; nviol = 0; maxm = 0.
    g32 = {nm: [] for nm in list(IMPL) + list(VAR)}; g64 = []
    for lam, e, M in zip(lams, es, Ms):
        res = (1. - 2. * e) * lam; sup = M[None, :, :] > 0                                   # [1, R, n]
        mag = torch.where(sup, res.abs()[:, None, :], torch.full((1, 1, 1), float("inf"))); mmin = mag.min(-1)[0]      # [B, R]
        viol = torch.remainder(((res < 0).float() @ M.t()), 2.) > 0
        S = phi_c(res.abs().double(), None, 1e-300, False) @ M.double().t()
        nrow += viol.numel(); all17 += int((mmin > 17.3).sum()); sat_s += int(((S < 1e-15) & ~viol).sum()); sat_v += int(((S < 1e-15) & viol).sum())
        nviol += int(viol.sum()); maxm = max(maxm, float(mmin[viol].max()) if viol.any() else 0.)
        gr, _ = grad_of(ref_rows, lam, e, M, torch.float64); g64.append(gr.flatten())
        for nm in g32: g32[nm].append(grad_of({**IMPL, **VAR}[nm], lam, e, M, torch.float32)[0].flatten())
    gr = torch.cat(g64); cells = []
    for nm in g32:
        g = torch.cat(g32[nm]); bad = int((~torch.isfinite(g)).sum())
        cells.append(f"{nm} " + (f"nan({bad})" if bad else f"{float((g - gr).norm() / gr.norm()):.1e}"))
    print(f"  {name:18s} rows {nrow} | {float(A.median()):5.1f} {float((A > 17.3).float().mean()):.3f} {float((A > 35.2).float().mean()):.3f} {float((A >= 80).float().mean()):.3f} {float(A.max()):5.1f}"
          f" | {all17 / nrow:.3f} | {sat_s / nrow:.3f} {sat_v / nrow:.1e} | {nviol} {maxm:5.2f} | " + ", ".join(cells))
