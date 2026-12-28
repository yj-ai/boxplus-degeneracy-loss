# fig_series.py OUT.pdf : training-time series in Astra (first 300 epochs of the gradient-logging runs, dense row set, three seeds per loss).
# (a) mean reliability |lambda| of the outputs at the last GNN iteration on the training batches, per epoch;
# (b) on the boxplus-trained decoders: cosine between the weight gradient of each degeneracy term and that of the cross-entropy terms,
#     light lines = three-seed mean per epoch; markers = mean over each stage of training (horizontal bar = extent of the stage, vertical bar = range over the seeds).
# Epochs are numbered from 0; the logarithmic axis starts at epoch 1.
# Input: analysis/out/series_data.json (series_data.py). Prints the plotted ranges.
import json, sys, os, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = sys.argv[1]; WIN = 10
C = {'sine': '#1f77b4', 'boxplus': '#d62728'}
plt.rcParams.update({'font.size': 7.5, 'axes.labelsize': 8, 'legend.fontsize': 7, 'axes.titlesize': 8, 'lines.linewidth': 1.3, 'axes.grid': True,
                     'grid.alpha': 0.3, 'grid.linewidth': 0.4, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'pdf.fonttype': 42,
                     'font.family': 'Times New Roman', 'mathtext.fontset': 'stix'})
d = json.load(open(os.path.join(HERE, 'out', 'series_data.json')))
arr = lambda arm, k: np.array([d[arm][s][k] for s in '012'])
ep = np.arange(300); assert all(d[a][s]['epoch'] == list(range(300)) for a in d for s in '012')
fig, ax = plt.subplots(2, 1, figsize=(3.4, 3.75), sharex=True); a, b = ax
for arm in ('boxplus', 'sine'):
    L = arr(arm, 'lam'); a.semilogy(ep[1:], L.mean(0)[1:], color=C[arm], label=f'{arm}-trained decoders')
    a.fill_between(ep[1:], L.min(0)[1:], L.max(0)[1:], color=C[arm], alpha=0.25, lw=0)
    print(f'(a) {arm}-trained: mean |lambda| epoch 0 {L.mean(0)[0]:.3f}, epochs 201-299 {L.mean(0)[201:].mean():.3f}, min {L.mean(0).min():.3f}, max {L.mean(0).max():.3f}')
a.set_ylim(0.05, 40); a.set_ylabel(r'mean reliability $|\lambda|$'); a.legend(loc='center right', frameon=True, framealpha=0.9)
a.text(0.5, -0.07, '(a)', transform=a.transAxes, ha='center', va='top', fontsize=8)
STAGES = ((1, 2), (3, 5), (6, 10), (11, 20), (21, 50), (51, 100), (101, 200), (201, 299))     # the stages of training quoted in the text
nrec = lambda s: np.array(d['boxplus'][s]['n'], float)
for key, arm in (('cos_box', 'boxplus'), ('cos_sine', 'sine')):
    A = arr('boxplus', key); b.plot(ep[1:], A.mean(0)[1:], color=C[arm], lw=0.5, alpha=0.35)
    S = np.array([[(A[i, lo:hi + 1] * nrec(s)[lo:hi + 1]).sum() / nrec(s)[lo:hi + 1].sum() for lo, hi in STAGES] for i, s in enumerate('012')])   # record-weighted stage means per seed
    m = S.mean(0); xs = np.array([np.sqrt(lo * (hi + 1.)) for lo, hi in STAGES])
    b.errorbar(xs, m, yerr=[m - S.min(0), S.max(0) - m], xerr=[xs - [lo for lo, hi in STAGES], [hi + 1 for lo, hi in STAGES] - xs], color=C[arm], marker='o', ms=2.6, lw=1.2, elinewidth=0.7, capsize=0, label=f'{arm} term')
    print(f'(b) {arm} term on boxplus-trained decoders, three-seed mean per stage: ' + ' '.join(f'{v:+.3f}' for v in m) + f' | range {m.min():+.2f} to {m.max():+.2f}; seeds overall [{S.min():+.3f}, {S.max():+.3f}]')
b.axhline(0., color='k', lw=0.6); b.set_ylim(-1., 1.); b.set_xscale('log'); b.set_xlim(1, 300); b.set_xlabel('training epoch')
b.set_xticks([1, 3, 10, 30, 100, 300]); b.set_xticklabels(['1', '3', '10', '30', '100', '300'])
b.set_ylabel('cosine with the gradient\nof the cross-entropy terms'); b.legend(loc='upper right', ncol=2, frameon=True, framealpha=0.9)
b.text(0.5, -0.30, '(b)', transform=b.transAxes, ha='center', va='top', fontsize=8)
fig.tight_layout(h_pad=1.6); fig.savefig(OUT); fig.savefig(OUT.replace('.pdf', '.png'), dpi=170); print('saved', OUT)
