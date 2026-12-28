# Convergence numbers quoted in the text: Astra validation curves and NBP4 in-training FER (loss scale 1).
import json, math, os, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); T = f'{ROOT}/astra/trained_models_deg_shuff/'; N = f'{ROOT}/nbp4/'
gm = lambda a: np.exp(np.log(a).mean(0))
def curve_astra(loss, seed):
    e = json.load(open(T + f'BB_n144_k12_d12_{loss}_seed{seed}_it30_p0.18_n20000_log.json'))['epochs']
    return np.array([r['epoch'] for r in e]) + 1, np.array([r['ler_total'] for r in e]), np.array([r['time_s'] for r in e])
f = lambda a: 'never' if np.isnan(a).any() else f'{np.mean(a):.1f} +- {np.std(a, ddof=1):.1f}'
print('Astra (validation LER at p=0.08, 1e3 blocks, 30 iterations; 1-based epochs)')
for k in ('sine_dense_astra', 'boxplus_dense', 'sine_sparse_astra', 'boxplus_sparse', 'noDeg'):
    cs = [curve_astra(k, s) for s in range(3)]; to1, to05, best, nep, arg = [], [], [], [], []
    for x, y, t in cs:
        i1 = np.where(y <= 0.1)[0]; i05 = np.where(y <= 0.05)[0]
        to1.append(x[i1[0]] if len(i1) else np.nan); to05.append(x[i05[0]] if len(i05) else np.nan); best.append(y.min()); nep.append(len(x)); arg.append(int(x[y.argmin()]))
    print(f'  {k:18s} epochs {nep} | to 0.1 {to1} -> {f(to1)} | to 0.05 {to05} -> {f(to05)} | best {np.round(best, 4)} -> {np.mean(best):.4f} +- {np.std(best, ddof=1):.4f} | best epoch {arg}')
def curve_nbp4(tag):
    E = json.load(open(N + f'training_results/deg/{tag}/log.json'))['eval']
    return np.array([e['batch'] for e in E]), {r['eps']: np.array([e['rows'][i]['FER'] for e in E]) for i, r in enumerate(E[0]['rows'])}
nC = {k: [curve_nbp4(f'nbp4_L10_m198_it25_{k}_seed{s}') for s in range(3)] for k in ('sine', 'boxplus')}
print('\nNBP4 scale 1, in-training FER (PyTorch decoder); batches:', nC['sine'][0][0][:3], '...', nC['sine'][0][0][-1], 'n_eval', len(nC['sine'][0][0]), 'rates', sorted(nC['sine'][0][1]))
for e in sorted(nC['sine'][0][1]):
    S = np.array([c[1][e] for c in nC['sine']]); B = np.array([c[1][e] for c in nC['boxplus']]); r = gm(S) / gm(B)
    print(f'  p={e}: ratio sine/boxplus first {r[0]:.3f} (batch {nC["sine"][0][0][0]}), second {r[1]:.3f}, min {r.min():.3f}, max {r.max():.3f}, last {r[-1]:.3f}, geometric mean over evals {math.exp(np.log(r).mean()):.3f}; n evals with ratio>1: {(r > 1).sum()}/{len(r)}; FER first sine {gm(S)[0]:.4f} box {gm(B)[0]:.4f}; last sine {gm(S)[-1]:.4f} box {gm(B)[-1]:.4f}')
