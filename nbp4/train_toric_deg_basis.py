"""train_toric_deg.py with one addition: --basis <folder> replaces the rows of both losses by a second generating set of the
normalizer, stored as toric_<n>_2_Gx_HL.npy / _Gz_HL.npy (see basis_HL/make_basis_HL.py). The decoder, the training loop, the
evaluation and the weight files are unchanged. The sine loss is evaluated by sine_loss_ref on the new rows.

Defaults follow Miao et al., IEEE Access, 2025 (Tables 1 and 3):

  variant nbp4 : H = full-rank (n-k) checks, 25 iterations, 2000 batches, eps in {0.02,...,0.07}, eps0 = 0.1, w_c init 1
  variant nobp4: H = 3n overcomplete checks, 18 iterations, 200 batches, eps in {0.06,...,0.11}, (eps0, w_r) from Table 1
                 d=6 (0.35, 0.1), d=8 (0.37, 0.1), d=10 (0.45, 0.15); d=4: eps0 0.45, w_r 1
  batch 120 = 6 eps x 20 patterns, plain SGD lr 1 -> 0.1 linear over the run, gradient clip 1e-3, loss = min over iterations.

  python train_toric_deg_basis.py --L 10 --variant nbp4 --loss boxplus --basis basis_HL --gpu 0
  python train_toric_deg_basis.py --L 10 --variant nbp4 --loss sine    --basis basis_HL --gpu 1
Outputs: <out_root>/<tag>/toric_<n>_2_<m>/weight_{cn,vn,llr}.txt + weights_*.pt (C++ simulator format), <out_root>/<tag>/log.json
"""
import argparse, os, sys, json, time
p = argparse.ArgumentParser()
p.add_argument('--L', type=int, default=10); p.add_argument('--variant', choices=['nbp4', 'nobp4'], default='nobp4')
p.add_argument('--loss', choices=['sine', 'boxplus', 'boxplus_linear'], default='boxplus')
p.add_argument('--row_reduction', choices=['sum', 'mean'], default='sum', help="boxplus: sum over S_perp rows (matches the original sum of |sin|)")
p.add_argument('--rows', choices=['all', 'L', 'H'], default='all', help="rows of the loss: all = S_perp = [Gx; Gz] (original), L = logical rows only, H = stabilizer rows only")
p.add_argument('--basis', required=True, help='folder with toric_<n>_2_Gx_HL.npy and _Gz_HL.npy: rows of both losses (replace the original S_perp)')
p.add_argument('--m', type=int, default=None); p.add_argument('--iters', type=int, default=None); p.add_argument('--n_batches', type=int, default=None)
p.add_argument('--eps', type=str, default=None, help='comma list of training error rates'); p.add_argument('--ep0', type=float, default=None); p.add_argument('--w_r', type=float, default=None)
p.add_argument('--batch', type=int, default=120); p.add_argument('--lr', type=float, default=1.0); p.add_argument('--lr_end', type=float, default=0.1)
p.add_argument('--sched_iters', type=int, default=None, help='LinearLR total_iters (default = n_batches; the demo script used 1200)')
p.add_argument('--clip', type=float, default=1e-3); p.add_argument('--clip_all', action='store_true', help='also clip weights_llr[iters] (the original optimization_step clips only range(iters))')
p.add_argument('--loss_scale', type=float, default=1.0, help='loss scale: factor applied to the loss before backward (1 = as is)')
p.add_argument('--seed', type=int, default=0)
p.add_argument('--eval_every', type=int, default=100); p.add_argument('--eval_n', type=int, default=600); p.add_argument('--eval_eps', type=str, default='0.05,0.08')
p.add_argument('--out_root', default='training_results/deg'); p.add_argument('--tag', default='')
p.add_argument('--gpu', type=str, default='0'); p.add_argument('--cpu', action='store_true')
args = p.parse_args()
assert args.rows == 'all' and args.loss != 'boxplus_linear', '--basis replaces the full row set; use --rows all and loss sine/boxplus'
BASIS_NAME = os.path.basename(args.basis.rstrip('/')); BASIS_NAME = BASIS_NAME[6:] if BASIS_NAME.startswith('basis_') else BASIS_NAME
os.environ['CUDA_VISIBLE_DEVICES'] = '' if args.cpu else args.gpu
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); os.chdir(os.path.dirname(os.path.abspath(__file__)))
from nbp_deg import NBP_deg

TABLE1 = {4: (0.45, 1.0), 6: (0.35, 0.1), 8: (0.37, 0.1), 10: (0.45, 0.15)}   # (eps0, w_r) for the overcomplete decoder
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
tag = args.tag or f"{args.variant}_L{args.L}_m{m}_it{iters}_{args.loss}_basis{BASIS_NAME}_seed{args.seed}"
out_dir = os.path.join(args.out_root, tag); os.makedirs(out_dir, exist_ok=True)

torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed); rng_eval = np.random.default_rng(args.seed + 10_000)   # separate stream: eval settings never change the training errors
dec = NBP_deg(n, k, m, m // 2, m // 2, 'toric', iters, batch_size=args.batch, loss_kind=args.loss, save_dir=out_dir, w_r=w_r, row_reduction=args.row_reduction, rows=args.rows)
bx = np.load(os.path.join(args.basis, f'toric_{n}_2_Gx_HL.npy')); bz = np.load(os.path.join(args.basis, f'toric_{n}_2_Gz_HL.npy'))
assert bx.shape[1] == n and bz.shape[1] == n and set(np.unique(bx)) <= {0, 1} and set(np.unique(bz)) <= {0, 1}
dec.Gx2 = torch.from_numpy(bx).float().to(dec.device); dec.Gz2 = torch.from_numpy(bz).float().to(dec.device)
dec.rows = 'basis' + BASIS_NAME     # not 'all': NBP_deg.loss then uses sine_loss_ref / boxplus_loss on dec.Gx2, dec.Gz2
dec.n_rows = (int(bx.shape[0]), int(bz.shape[0]))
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

meta = {'args': vars(args), 'n': n, 'k': k, 'm': m, 'iters': iters, 'n_batches': n_batches, 'eps_train': eps, 'ep0': ep0, 'w_r': w_r, 'sched_iters': sched_iters, 'device': device, 'tag': tag,
        'G_rows': int(dec.G_rows), 'loss_rows': 'basis:' + args.basis, 'loss_rows_per_type': dec.n_rows, 'weights_dir': dec.weights_path()}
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
