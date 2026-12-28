# fig_results.py OUT.pdf : validation LER of Astra and in-training FER of NBP4 (loss scale 1) during training.
# Also prints the convergence numbers quoted in the text.
import json, os, sys, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = sys.argv[1]
T = f'{ROOT}/astra/trained_models_deg_shuff/'; N = f'{ROOT}/nbp4/'
C = {'sine': '#1f77b4', 'boxplus': '#d62728'}; gm = lambda a: np.exp(np.log(a).mean(0))
def curve_astra(loss, seed):
    e = json.load(open(T + f'BB_n144_k12_d12_{loss}_seed{seed}_it30_p0.18_n20000_log.json'))['epochs']
    return np.array([r['epoch'] for r in e]) + 1, np.array([r['ler_total'] for r in e]), np.array([r['time_s'] for r in e])
def curve_nbp4(tag):
    E = json.load(open(N + f'training_results/deg/{tag}/log.json'))['eval']
    return np.array([e['batch'] for e in E]), {r['eps']: np.array([e['rows'][i]['FER'] for e in E]) for i, r in enumerate(E[0]['rows'])}
aC = {'sine': [curve_astra('sine_dense_astra', s) for s in range(3)], 'boxplus': [curve_astra('boxplus_dense', s) for s in range(3)]}
nC = {k: [curve_nbp4(f'nbp4_L10_m198_it25_{k}_seed{s}') for s in range(3)] for k in ('sine', 'boxplus')}
plt.rcParams.update({'font.size': 7.5, 'axes.labelsize': 8, 'legend.fontsize': 7, 'axes.titlesize': 8, 'lines.linewidth': 1.3, 'axes.grid': True,
                     'grid.alpha': 0.3, 'grid.linewidth': 0.4, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'pdf.fonttype': 42,
                     'font.family': 'Times New Roman', 'mathtext.fontset': 'stix'})
def first_cross(cs, thr):
    out = []
    for x, y, _ in cs:
        idx = np.where(y <= thr)[0]; out.append(x[idx[0]] if len(idx) else np.nan)
    return np.array(out, float)
fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.0)); a = ax[0]
for k in ('sine', 'boxplus'):
    cs = aC[k]; x = cs[0][0]; Y = np.array([c[1] for c in cs])
    for y in Y: a.semilogy(x, y, color=C[k], lw=0.5, alpha=0.3)
    a.semilogy(x, gm(Y), color=C[k], lw=1.5, label=f'{k} (geometric mean of 3 seeds)')
for thr in (0.1, 0.05):
    a.axhline(thr, color='k', ls=(0, (1, 2)), lw=0.7)
    for k in ('sine', 'boxplus'):
        e = first_cross(aC[k], thr)
        if np.isnan(e).any(): continue
        a.plot(e.mean(), thr, marker='D', ms=4, color=C[k], mec='k', mew=0.5, zorder=5)
        a.annotate(f'{e.mean():.0f}$\\pm${e.std(ddof=1):.0f}', (e.mean(), thr), xytext=(4, 4), textcoords='offset points', fontsize=7, color=C[k])
a.text(995, 0.1, '0.1', ha='right', va='bottom', fontsize=7); a.text(995, 0.05, '0.05', ha='right', va='bottom', fontsize=7)
a.set_xlim(0, 1000); a.set_ylim(0.02, 1.2); a.set_xlabel('training epoch'); a.set_ylabel('Logical error rate'); a.legend(loc='upper right')
a.text(0.5, -0.30, '(a)', transform=a.transAxes, ha='center', va='top', fontsize=8)
b = ax[1]
for k in ('sine', 'boxplus'):
    cs = nC[k]; x = cs[0][0]
    for e, ls in {0.08: '-', 0.05: '--'}.items():
        Y = np.array([c[1][e] for c in cs]); b.semilogy(x, gm(Y), ls, color=C[k], lw=1.5, label=f'{k}, $p={e}$')
        b.fill_between(x, Y.min(0), Y.max(0), color=C[k], alpha=0.12, lw=0)
b.set_xlim(0, 2000); b.set_ylim(0.04, 1.3); b.set_xlabel('training batch'); b.set_ylabel('Logical error rate'); b.legend(loc='upper right', ncol=2)
b.text(0.5, -0.30, '(b)', transform=b.transAxes, ha='center', va='top', fontsize=8)
for a_ in ax.flat: a_.grid(True, which='both')
ax[0].set_yticks([0.02, 0.05, 0.1, 0.2, 0.5, 1.0]); ax[0].set_yticklabels(['0.02', '0.05', '0.1', '0.2', '0.5', '1'])
ax[1].set_yticks([0.05, 0.1, 0.2, 0.5, 1.0]); ax[1].set_yticklabels(['0.05', '0.1', '0.2', '0.5', '1'])
fig.tight_layout(w_pad=1.5); fig.savefig(OUT); fig.savefig(OUT.replace('.pdf', '.png'), dpi=160); print('saved', OUT)
