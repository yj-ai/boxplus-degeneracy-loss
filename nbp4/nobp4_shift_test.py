#!/usr/bin/env python3
# Constant-shift check (CPU, no training): the untrained decoder with one constant added to every clipped weight.
# Writes the decoder in the C++ format, to be evaluated with eval_fer_deg.sh.
#   usage: python nobp4_shift_test.py <delta> <out_dir> [nobp4|nbp4]      (nobp4: 600 checks, 18 iterations, w_r 0.15; nbp4: 198 checks, 25 iterations, plain BP4)
import sys, os, glob, torch
from nbp_deg import NBP_deg
delta, out = float(sys.argv[1]), sys.argv[2]; variant = sys.argv[3] if len(sys.argv) > 3 else 'nobp4'
n, k = 200, 2
m, iters, w_r = (600, 18, 0.15) if variant == 'nobp4' else (198, 25, None)
os.makedirs(out, exist_ok=True)
dec = NBP_deg(n, k, m, m // 2, m // 2, 'toric', iters, batch_size=120, folder_weights=None, loss_kind='sine', save_dir=out, w_r=w_r, row_reduction='sum', rows='all')
dec.save_weights()                                               # the untrained decoder (defines the edge mask)
d = os.path.dirname(glob.glob(os.path.join(out, 'toric_*', 'weights_llr.pt'))[0])
init = {g: [t.detach().float().cpu() for t in torch.load(os.path.join(d, f'weights_{g}.pt'), map_location='cpu')] for g in ('llr', 'vn', 'cn')}
with torch.no_grad():
    for g, ws in (('llr', dec.weights_llr), ('vn', dec.weights_vn), ('cn', dec.weights_cn)):
        for i in range(iters):                                   # the clipped weights: iterations 1..iters (the last llr/vn tensors stay at their initial values)
            mask = (init[g][i] != 0).to(ws[i].device)
            ws[i].data[mask] += delta
dec.save_weights()
new = {g: [t.detach().float().cpu() for t in torch.load(os.path.join(d, f'weights_{g}.pt'), map_location='cpu')] for g in ('llr', 'vn', 'cn')}
for g in ('llr', 'vn', 'cn'):
    dd = torch.cat([(new[g][i] - init[g][i])[init[g][i] != 0] for i in range(iters)]); off = max(float((new[g][i][init[g][i] == 0]).abs().max()) if (init[g][i] == 0).any() else 0.0 for i in range(iters))
    last = float((new[g][-1] - init[g][-1]).abs().max()) if len(new[g]) > iters else float('nan')
    print(f'{g}: shifted entries {len(dd)}, displacement min {float(dd.min()):+.5f} max {float(dd.max()):+.5f}, off-edge max {off:.3g}, last tensor change {last:.3g}')
