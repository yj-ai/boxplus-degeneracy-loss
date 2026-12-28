"""Train the NBP4 decoder of Miao et al. on a code of the PCMs folder (toric or generalized bicycle, GB) with the original
sine loss or the boxplus degeneracy loss. This file is train_toric_deg.py with the code made selectable; the decoder, the node updates,
the min-over-iterations objective, the optimizer, the schedule, the gradient clipping and the weight files are unchanged (nbp_deg.py, nbp_orig.py).

  --code GB --n 126 --k 28   GB-A2 [[126,28,8]]   checks: PCMs/GB_126_28/GB_126_28_H_98.alist  (m = n - k, the default)
  --code GB --n 254 --k 28   GB-A1 [[254,28]]     checks: PCMs/GB_254_28/GB_254_28_H_226.alist
  --code toric --L 10        toric [[200,2,10]]   (same run as train_toric_deg.py --variant nbp4; tag differs)

Miao et al. report trained NBP4 on toric codes only. GB settings: the NBP4 training setup of their Table 3
(batch 120 = 6 rates x 20 patterns, rates 0.02 .. 0.07, plain SGD lr 1 -> 0.1 linear over 2000 batches, gradient clip 1e-3, loss =
min over iterations) with loss scale 1, and the decoder of their BP4 curves on these codes (Fig. 7: 32 iterations, eps0 = 0.1).
Toric: 25 iterations, rates 0.02 .. 0.07, as in train_toric_deg.py. Only the row function differs between the two losses.

  python train_code_deg.py --code GB --n 126 --k 28 --loss boxplus --seed 0 --gpu 0
  python train_code_deg.py --code GB --n 126 --k 28 --loss sine    --seed 0 --gpu 0
Outputs: <out_root>/<tag>/<code>_<n>_<k>_<m>/weight_{cn,vn,llr}.txt + weights_*.pt (C++ simulator format), <out_root>/<tag>/log.json
"""
import argparse, os, sys, json, time
p = argparse.ArgumentParser()
p.add_argument('--code', choices=['GB', 'toric'], default='GB'); p.add_argument('--n', type=int, default=None); p.add_argument('--k', type=int, default=None)
p.add_argument('--L', type=int, default=10, help='toric only'); p.add_argument('--variant', choices=['nbp4'], default='nbp4')
p.add_argument('--loss', choices=['sine', 'boxplus', 'boxplus_linear'], default='boxplus')
p.add_argument('--row_reduction', choices=['sum', 'mean'], default='sum', help="boxplus: sum over S_perp rows (matches the original sum of |sin|)")
p.add_argument('--rows', choices=['all', 'L', 'H'], default='all', help="rows of the loss: all = S_perp = [Gx; Gz] (original), L = logical rows only, H = stabilizer rows only")
p.add_argument('--m', type=int, default=None); p.add_argument('--iters', type=int, default=None); p.add_argument('--n_batches', type=int, default=None)
p.add_argument('--eps', type=str, default=None, help='comma list of training error rates'); p.add_argument('--ep0', type=float, default=None); p.add_argument('--w_r', type=float, default=None)
p.add_argument('--batch', type=int, default=120); p.add_argument('--lr', type=float, default=1.0); p.add_argument('--lr_end', type=float, default=0.1)
p.add_argument('--sched_iters', type=int, default=None, help='LinearLR total_iters (default = n_batches; the demo script used 1200)')
p.add_argument('--clip', type=float, default=1e-3); p.add_argument('--clip_all', action='store_true', help='also clip weights_llr[iters] (the original optimization_step clips only range(iters))')
p.add_argument('--loss_scale', type=float, default=1.0, help='loss scale: factor applied to the loss before backward (1 = as is)')
p.add_argument('--seed', type=int, default=0)
p.add_argument('--eval_every', type=int, default=100); p.add_argument('--eval_n', type=int, default=600); p.add_argument('--eval_eps', type=str, default=None, help='default: GB 0.04,0.06; toric 0.05,0.08')
p.add_argument('--out_root', default='training_results/deg_gb'); p.add_argument('--tag', default='')
p.add_argument('--gpu', type=str, default='0'); p.add_argument('--cpu', action='store_true')
args = p.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = '' if args.cpu else args.gpu
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); os.chdir(os.path.dirname(os.path.abspath(__file__)))
from nbp_deg import NBP_deg

TABLE1 = {4: (0.45, 1.0), 6: (0.35, 0.1), 8: (0.37, 0.1), 10: (0.45, 0.15)}   # (eps0, w_r) for the overcomplete decoder
if args.code == 'toric':
    n, k = 2 * args.L * args.L, 2; eps_default = [round(0.02 + 0.01 * i, 4) for i in range(6)]; code_tag = f'L{args.L}'
else:
    assert args.n is not None and args.k is not None, '--code GB needs --n and --k (126 28 or 254 28)'
    n, k = args.n, args.k; eps_default = [round(0.02 + 0.01 * i, 4) for i in range(6)]; code_tag = f'GB{n}_{k}'
if args.eval_eps is None: args.eval_eps = '0.05,0.08' if args.code == 'toric' else '0.04,0.06'
if args.variant == 'nbp4':
    m = args.m if args.m is not None else n - k; iters = args.iters if args.iters is not None else (25 if args.code == 'toric' else 32); n_batches = args.n_batches if args.n_batches is not None else 2000
    eps = [float(x) for x in args.eps.split(',')] if args.eps else eps_default
    ep0 = args.ep0 if args.ep0 is not None else 0.1; w_r = args.w_r
else:
    m = args.m if args.m is not None else 3 * n; iters = args.iters if args.iters is not None else 18; n_batches = args.n_batches if args.n_batches is not None else 200
    eps = [float(x) for x in args.eps.split(',')] if args.eps else [round(0.06 + 0.01 * i, 4) for i in range(6)]
    e0, wr = TABLE1.get(args.L, (0.45, 0.15)); ep0 = args.ep0 if args.ep0 is not None else e0; w_r = args.w_r if args.w_r is not None else wr
sched_iters = args.sched_iters or max(n_batches, 1)
assert args.batch % len(eps) == 0, 'batch must be a multiple of the number of training eps'
tag = args.tag or f"{args.variant}_{code_tag}_m{m}_it{iters}_{args.loss}{'' if args.rows == 'all' else '_rows' + args.rows}_seed{args.seed}"
out_dir = os.path.join(args.out_root, tag); os.makedirs(out_dir, exist_ok=True)

torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed); rng_eval = np.random.default_rng(args.seed + 10_000)   # separate stream: eval settings never change the training errors
dec = NBP_deg(n, k, m, m // 2, m // 2, args.code, iters, batch_size=args.batch, loss_kind=args.loss, save_dir=out_dir, w_r=w_r, row_reduction=args.row_reduction, rows=args.rows)
device = dec.device
opt = torch.optim.SGD([{'params': dec.weights_llr, 'lr': args.lr}, {'params': dec.weights_vn, 'lr': args.lr}, {'params': dec.weights_cn, 'lr': args.lr}])
sched = torch.optim.lr_scheduler.LinearLR(opt, start_factor=1.0, end_factor=args.lr_end / args.lr, total_iters=sched_iters)

def depolarizing(n, ep, bs, gen=None):
    """same rule as the original addDeploarizationErrorGiveEp, but from a seeded generator"""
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
        sm, sc = [], []
        for s0 in range(0, n_samples, 100):                       # chunks of <=100: decode_eval needs ~6 MB/sample at m=600
            ex, ez = depolarizing(n, e, min(100, n_samples - s0), rng_eval)
            a, b, _ = dec.decode_eval(ex, ez, ep0); sm.append(a.cpu()); sc.append(b.cpu())
        syn_match = torch.cat(sm); success = torch.cat(sc)
        fl = (~syn_match).float().mean().item(); unfl = (syn_match & ~success).float().mean().item()
        rows.append({'eps': e, 'FER': 1 - success.float().mean().item(), 'flagged': fl, 'unflagged': unfl, 'n': int(success.numel())})
    return rows

meta = {'args': vars(args), 'code': args.code, 'n': n, 'k': k, 'm': m, 'iters': iters, 'n_batches': n_batches, 'eps_train': eps, 'ep0': ep0, 'w_r': w_r, 'sched_iters': sched_iters, 'device': device, 'tag': tag,
        'G_rows': int(dec.G_rows), 'loss_rows': args.rows, 'loss_rows_per_type': dec.n_rows, 'weights_dir': dec.weights_path()}
print(json.dumps(meta, indent=1)); log = {'meta': meta, 'loss': [], 'loss_min': [], 'lr': [], 'eval': []}
eval_eps = [float(x) for x in args.eval_eps.split(',')]
t0 = time.time()
for b in range(1, n_batches + 1):
    ex, ez = make_batch()
    loss, loss_min = dec(ex, ez, ep0, batch_size=args.batch)
    opt.zero_grad(); (loss_min * args.loss_scale).backward()
    for i in range(iters):
        dec.weights_vn[i].grad.data.clamp_(-args.clip, args.clip); dec.weights_cn[i].grad.data.clamp_(-args.clip, args.clip); dec.weights_llr[i].grad.data.clamp_(-args.clip, args.clip)
    if args.clip_all and dec.weights_llr[iters].grad is not None:
        dec.weights_llr[iters].grad.data.clamp_(-args.clip, args.clip)
    opt.step(); sched.step()
    log['loss'].append(loss.item()); log['loss_min'].append(loss_min.item()); log['lr'].append(sched.get_last_lr()[1])
    if b % 10 == 0 or b == 1:
        print(f"batch {b}/{n_batches} loss {loss.item():.4f} loss_min {loss_min.item():.4f} lr {sched.get_last_lr()[1]:.3f} [{time.time()-t0:.0f}s]", flush=True)
    if b % args.eval_every == 0 or b == n_batches:
        rows = evaluate(args.eval_n, eval_eps); log['eval'].append({'batch': b, 'rows': rows, 'time_s': time.time() - t0})
        print("  eval " + " | ".join(f"eps {r['eps']}: FER {r['FER']:.4f} flagged {r['flagged']:.4f} unflagged {r['unflagged']:.4f}" for r in rows), flush=True)
        dec.save_weights()
        with open(os.path.join(out_dir, 'log.json'), 'w') as f: json.dump(log, f, indent=1)
dec.save_weights(); log['time_s'] = time.time() - t0
with open(os.path.join(out_dir, 'log.json'), 'w') as f: json.dump(log, f, indent=1)
np.save(os.path.join(out_dir, 'loss_min.npy'), np.array(log['loss_min']))
print(f"done in {(time.time()-t0)/60:.1f} min; weights (C++ format) in {dec.weights_path()}")
