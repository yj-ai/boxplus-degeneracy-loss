# fig_grad.py OUT.pdf : gradient of the row term (three panels); torch is needed for panel (c) only.
# (a) closed form: per-input gradient on a violated row whose w members all have reliability |lambda| (one wrong member), boxplus and sine, w = 4, 19, 32.
# (b) measured: mean row gradient G_r against row weight on the outputs of the boxplus-trained Astra decoders (three seeds, epochs 0-299),
#     dense and sparse row set. Input analysis/out/byw_json/byw_box_{dense,sparse}_0_299.json (written by byw.py).
# (c) single-precision evaluations of G_r for a violated row of weight 4 against the member reliability.
import json, math, os, sys
import numpy as np, torch, torch.nn.functional as F, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
torch.set_num_threads(2)
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = sys.argv[1]
C = {'sine': '#1f77b4', 'boxplus': '#d62728'}
plt.rcParams.update({'font.size': 7.5, 'axes.labelsize': 8, 'legend.fontsize': 6.3, 'axes.titlesize': 8, 'lines.linewidth': 1.3, 'axes.grid': True,
                     'grid.alpha': 0.3, 'grid.linewidth': 0.4, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'pdf.fonttype': 42,
                     'font.family': 'Times New Roman', 'mathtext.fontset': 'stix'})
LEG = dict(loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, columnspacing=1.0, handlelength=2.3, borderaxespad=0.2)
phi = lambda x: np.log1p(2. / np.expm1(x))
sig = lambda x: 1. / (1. + np.exp(-x))
def box_per_input(lam, w):
    a = phi(lam); A = w * a; return sig(phi(A)) * np.sinh(a) / np.sinh(A)
def sin_per_input(lam, w):
    q = sig(lam); x = q + (w - 1) * (1. - q); return (math.pi / 2) * np.abs(np.cos(math.pi * x / 2)) * q * (1. - q)
fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.95), gridspec_kw=dict(width_ratios=[1., 1., 1.08]))
# (a)
a = ax[0]; lam = np.linspace(0.2, 10., 4000); LS = {4: '-', 19: '--', 32: ':'}
for w in (4, 19, 32):
    a.semilogy(lam, box_per_input(lam, w), LS[w], color=C['boxplus'], lw=1.5)
    a.semilogy(lam, sin_per_input(lam, w), LS[w], color=C['sine'], lw=1.0)
    a.text(10.15, (1. / w) * {4: 1., 19: 1.5, 32: 0.62}[w], f'$1/{w}$', fontsize=6.3, va='center', ha='left', color=C['boxplus'])
a.set_xlim(0, 10); a.set_ylim(1e-6, 3.); a.set_yticks([1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.])
a.set_xlabel(r'member reliability $|\lambda|$'); a.set_ylabel(r'per-input gradient $|\partial f_r/\partial\lambda_i|$')
a.legend(handles=[Line2D([], [], color=C['boxplus'], lw=1.5, label='boxplus'), Line2D([], [], color=C['sine'], lw=1.0, label='sine'), Line2D([], [], color='none', label=' ')]
         + [Line2D([], [], color='0.3', ls=LS[w], lw=1.2, label=f'$w={w}$') for w in (4, 19, 32)], **LEG)
print('(a) per-input gradient, equal reliabilities, one wrong member (boxplus | sine)')
for x in (1., 2., 4., 6., 10.):
    print(f'  |lambda| {x:4.1f} ' + ''.join(f'  w={w}: {float(box_per_input(np.array(x), w)):9.2e} | {float(sin_per_input(np.array(x), w)):8.2e}' for w in (4, 19, 32)))
# (b)
b = ax[1]
D = {k: json.load(open(os.path.join(HERE, 'out', 'byw_json', f'byw_box_{k}_0_299.json')))['by_weight'] for k in ('dense', 'sparse')}
def series(k, key, nkey, nmin=200):
    ws = [int(w) for w, v in D[k].items() if v[nkey] >= nmin and v[key] is not None]; ws.sort(); return np.array(ws), np.array([D[k][str(w)][key] for w in ws])
MK = {'dense': dict(marker='o', ms=3.0, ls='-'), 'sparse': dict(marker='s', ms=3.4, ls='--', mfc='white')}
SER = (('G_box_cviol', 'n_cviol', C['boxplus'], 1.2, r'boxplus, $m\geq4$'), ('G_box_viol', 'n_viol', '#8c1c13', 1.0, 'boxplus, all'),
       ('G_sin_cviol', 'n_cviol', C['sine'], 1.0, r'sine, $m\geq4$'))
for key, nkey, col, lw, lab in SER:
    for k in ('dense', 'sparse'):
        x, y = series(k, key, nkey); b.semilogy(x, y, color=col, lw=lw, **MK[k])
        print(f'(b) {k:6s} {key:12s} ' + ' '.join(f'{int(u)}:{v:.3g}' for u, v in zip(x, y)))
b.set_xlim(4, 44); b.set_ylim(1e-3, 3.); b.set_xticks([6, 12, 18, 24, 30, 36, 42]); b.set_xlabel(r'row weight $w$'); b.set_ylabel(r'mean row gradient $G_r$')
b.legend(handles=[Line2D([], [], color=col, lw=lw, label=lab) for key, nkey, col, lw, lab in SER]
         + [Line2D([], [], color='0.3', lw=1.0, label='dense row set', **MK['dense']), Line2D([], [], color='0.3', lw=1.0, label='sparse row set', **MK['sparse'])], **LEG)
# (c)
def phi_c(x, cap, floor, add):
    if cap is not None: x = torch.clamp(x, max=cap)
    x = x + floor if add else torch.clamp(x, min=floor)
    return torch.log1p(2. / torch.expm1(x))
def row_phi(res, cap=80., floor=1e-15, add=False):          # res = (1 - 2e) lam, [B, w]
    sign = 1. - 2. * torch.remainder((res < 0).to(res.dtype).sum(1), 2.)
    return F.softplus(-sign * phi_c(phi_c(res.abs(), cap, floor, add).sum(1), cap, floor, add))
def row_product(res):                                        # probability-product form of the row term, e = 0
    q = torch.sigmoid(-res); P_odd = 0.5 * (1. - torch.prod(1. - 2. * q, dim=1))
    return -torch.log(torch.clamp(1. - P_odd, min=math.exp(-100.)))
def row_tanh(res):
    return F.softplus(-2. * torch.atanh(torch.prod(torch.tanh(res / 2.), dim=1)))
def G(fn, m, w, dtype):
    res = torch.full((len(m), w), 1., dtype=dtype) * torch.as_tensor(m, dtype=dtype)[:, None]; res[:, 0] = -res[:, 0]
    res.requires_grad_(True); fn(res).sum().backward()
    return res.grad.abs().sum(1).double().numpy()
c = ax[2]; m = np.arange(1., 50.01, 0.25); w = 4
CUR = [('double precision (reference)', lambda r: row_phi(r, None, 1e-300), torch.float64, dict(color='0.25', lw=2.4, alpha=0.45, ls='-')),
       (r'$\phi$ domain, limit added', lambda r: row_phi(r, 80., 1e-15, True), torch.float32, dict(color='#d62728', lw=1.4, ls='-')),
       (r'$\phi$ domain, limit clamped', lambda r: row_phi(r, 80., 1e-15, False), torch.float32, dict(color='#ff7f0e', lw=1.2, ls='-.')),
       ('probability product', row_product, torch.float32, dict(color='#1f77b4', lw=1.2, ls='--')),
       ('tanh product', row_tanh, torch.float32, dict(color='#2ca02c', lw=1.2, ls=':'))]
for name, fn, dt, st in CUR:
    g = G(fn, m, w, dt); ok = np.isfinite(g); c.plot(m[ok], g[ok], label=name, **st)
    if not ok.all(): c.plot([m[ok][-1]], [g[ok][-1]], 'x', color=st['color'], ms=5, mew=1.2)     # last finite point; non-finite beyond
    bad = m[~ok]; rel = np.abs(g - 1.)
    print(f'(c) {name:32s} G at m=5/10/15/20/30/40/50: ' + ' '.join(f'{g[list(m).index(v)]:.4f}' for v in (5., 10., 15., 20., 30., 40., 50.))
          + f' | first non-finite m: {bad.min() if len(bad) else None}; finite after it: {bool(len(bad) and np.isfinite(g[m > bad.min()]).any())}; largest m with G >= 0.99 for all smaller m: {m[np.cumprod(np.where(ok, g, 0.) >= 0.99).astype(bool) | (m < 5)].max()}')
c.axvspan(0., 10.9, color='0.85', alpha=0.5, lw=0)
c.text(12.2, 0.30, 'shaded: range\nreached by\nviolated rows', fontsize=6.3, ha='left', va='center', color='0.3')
c.set_xlim(0, 50); c.set_ylim(-0.04, 1.12); c.set_xlabel(r'member reliability $|\lambda|$'); c.set_ylabel(r'row gradient $G_r$')
c.legend(**LEG)
for a_, t in zip(ax, 'abc'):
    a_.grid(True, which='both'); a_.text(0.5, -0.27, f'({t})', transform=a_.transAxes, ha='center', va='top', fontsize=8)
fig.tight_layout(w_pad=1.2); fig.savefig(OUT); fig.savefig(OUT.replace('.pdf', '.png'), dpi=170); print('saved', OUT)
