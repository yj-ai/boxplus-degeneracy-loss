#!/usr/bin/env python3
# Output confidence, violated rows by confidence, row gradients of the two losses and agreement of the two gradients on a
# decoder state. Reads the grad.jsonl files written by grad_stats_nbp4.py (measure or train mode). Run from nbp4/.
#   python ../analysis/nobp4_cond.py <folder with grad.jsonl> [...]      (optional: --steps=a-b pools only the records with a <= step <= b)
# With more than one training run of an arm (folder name contains _boxplus_ or _sine_), a pooled table follows: outputs of the
# decoders trained with that loss at the iteration that enters its training loss (view min_box for boxplus, min_sin for sine),
# records after step 1, n-weighted over records and seeds.
import json, sys, os, numpy as np
args = [a for a in sys.argv[1:] if not a.startswith('--')]
lo, hi = 0, 10**9
for a in sys.argv[1:]:
    if a.startswith('--steps='): lo, hi = [int(v) for v in a.split('=')[1].split('-')]
def mean(rs, f):
    v = np.array([f(x) for x in rs], float); return float(np.nanmean(v)) if len(v) else float('nan')
def pool_bins(rs, view, key='viol_by_conf', idx='lo'):
    acc = {}
    for x in rs:
        for b in x['rows'][view]['all'].get(key, []):
            d = acc.setdefault(b[idx], {'n': 0, 'G_box': 0., 'G_sin': 0., 'J_box': 0., 'J_sin': 0.})
            n = b['n']
            if n == 0: continue
            d['n'] += n
            for k in ('G_box', 'G_sin', 'J_box', 'J_sin'): d[k] += n * b[k]
    return {k: {q: (v[q] / v['n'] if q != 'n' and v['n'] else v[q]) for q in v} for k, v in sorted(acc.items())}
store = []
for r in args:
    f = r if r.endswith('.jsonl') else os.path.join(r, 'grad.jsonl')
    rs = [json.loads(l) for l in open(f) if l.strip()]; rs = [x for x in rs if lo <= x['step'] <= hi]
    store.append((os.path.basename(os.path.dirname(os.path.abspath(f))), rs))
    print(f"\n=== {os.path.basename(os.path.dirname(os.path.abspath(f)))}  ({len(rs)} records, steps {rs[0]['step']}..{rs[-1]['step']})")
    L = lambda k: mean(rs, lambda x: x['loss'][k]); G = lambda a, k: mean(rs, lambda x: x['grad'][a][k]); P = lambda k: mean(rs, lambda x: x['grad']['pair'][k])
    print(f"loss (min over iterations)  box {L('min_box'):.3f}  sin {L('min_sin'):.3f}   argmin = last iteration: box {L('argmin_box_last'):.3f} sin {L('argmin_sin_last'):.3f}")
    print(f"gradient norm (clipped weights)  box {G('box', 'norm'):.3g}  sin {G('sin', 'norm'):.3g}   share of entries above the clip: box {G('box', 'frac_clip_s1.0'):.3f} sin {G('sin', 'frac_clip_s1.0'):.3f}")
    print(f"agreement of the two gradients: sign {P('sign_clipped'):.3f}  cos {P('cos_clipped'):.3f}  cos of the clipped updates {P('cos_upd_box1_sin1'):.3f}")
    for view in ('min_box', 'min_sin', 'last'):
        R = lambda k: mean(rs, lambda x: x['rows'][view]['all'].get(k, float('nan')))
        nrow = sum(x['rows'][view]['all']['n_rows'] for x in rs)
        print(f"- view {view}: |lambda| median {R('lam_median_abs'):.2f} mean {R('lam_mean_abs'):.2f} max {max(x['rows'][view]['all']['lam_max_abs'] for x in rs):.1f}"
              f" share >= 4: {R('lam_frac_conf'):.3f} | rows {nrow}  violated share {R('frac_violated'):.5f}  violated G box {R('violated_G_box'):.3f} sin {R('violated_G_sin'):.3f}")
        B = pool_bins(rs, view); tot = sum(v['n'] for v in B.values())
        print("    min|lambda| bin:   n   share   G_box   G_sin   J_box")
        for k, v in B.items():
            if v['n']: print(f"    [{k:g}, ..) {v['n']:8d} {v['n'] / max(tot, 1):7.3f} {v['G_box']:7.3f} {v['G_sin']:7.4f} {v['J_box']:7.3f}")
        dec = sum(v['n'] for k, v in B.items() if k >= 1)
        print(f"    violated rows {tot}, decided (min|lambda| >= 1): {dec} = {dec / max(tot, 1):.3f}")
groups = {a: [rs for n, rs in store if f'_{a}_' in n and not n.startswith('measure')] for a in ('boxplus', 'sine')}
if any(len(g) > 1 for g in groups.values()):
    print("\n=== pooled over the training runs of each arm (records after step 1; n-weighted over records and seeds)")
    last = {}
    for a, g in groups.items():
        rs = [x for q in g for x in q if x['step'] > 1]
        if not rs: continue
        for view in ('min_box' if a == 'boxplus' else 'min_sin', 'last'):
            B = pool_bins(rs, view); tot = sum(v['n'] for v in B.values()); nrow = sum(x['rows'][view]['all']['n_rows'] for x in rs)
            print(f"- arm {a} ({len(g)} runs, {len(rs)} records, steps {min(x['step'] for x in rs)}..{max(x['step'] for x in rs)}), view {view}: rows {nrow}, violated {tot} = {tot / nrow:.5f}")
            print("    min|lambda| bin:   n   share   G_box   G_sin")
            for k, v in B.items():
                if v['n']: print(f"    [{k:g}, ..) {v['n']:8d} {v['n'] / max(tot, 1):7.3f} {v['G_box']:7.3f} {v['G_sin']:7.4f}")
            dec = sum(v['n'] for k, v in B.items() if k >= 1)
            print(f"    decided (min|lambda| >= 1): {dec} = {dec / max(tot, 1):.3f} of the violated rows")
            if view == 'last': last[a] = (tot, nrow, dec)
    if len(last) == 2:
        (ts, ns, ds), (tb, nb, db) = last['sine'], last['boxplus']
        print(f"violated rows at the last iteration, sine arm / boxplus arm: {(ts / ns) / (tb / nb):.3f}   (decided ones: {(ds / ns) / max(db / nb, 1e-30):.3f})")
