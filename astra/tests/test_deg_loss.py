"""CPU checks of deg_loss.py on the [[72,12,6]] code:  python tests/test_deg_loss.py"""
import os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bb_panq_functions import GNNDecoder, bb_code, ler_loss
from deg_loss import DegLoss, build_deg_matrices, gf2_rank, indicator_llrs
torch.manual_seed(0); np.random.seed(0)
code = bb_code(6); N = code.N; size = 2 * N
Mx, Mz, info = build_deg_matrices(code, "sparse"); print("sparse info:", {k: v for k, v in info.items() if k != "generic_Lz_weights"})
hx, hz = np.asarray(code.hx), np.asarray(code.hz)
assert not np.any((hx @ Mx.T) % 2) and not np.any((hz @ Mz.T) % 2), "sparse rows must lie in the kernels"
assert gf2_rank(Mx) == gf2_rank(np.asarray(code.hx_perp)); print("rank check ok")

def logits_from_estimate(ex, ez, conf=12.):
    """logits [bs*size, 4] whose error-node softmax puts confidence `conf` on the estimate (ex, ez)."""
    bs = ex.shape[0]; cls = (ex + 2 * ez).astype(int)
    lg = np.full((bs, size, 4), 0., np.float32); lg[:, N:, :] = -conf / 2
    for b in range(bs):
        lg[b, N + np.arange(N), cls[b]] = conf / 2
    return torch.tensor(lg.reshape(-1, 4), requires_grad=True)

bs = 4; rng = np.random.default_rng(0)
ex = (rng.random((bs, N)) < 0.05).astype(np.uint8); ez = (rng.random((bs, N)) < 0.05).astype(np.uint8)
targets = torch.tensor((ex + 2 * ez).astype(np.int64)); targets = torch.cat([torch.zeros(bs, N, dtype=torch.long), targets], 1).reshape(-1)
Lx = Mz[hx.shape[0]:]; stab = hx[0]; logical = Lx[0]   # X-type stabilizer / X-type logical added to the X error
cases = {"exact": (ex, ez), "plus stabilizer": ((ex + stab) % 2, ez), "plus logical": ((ex + logical) % 2, ez), "one qubit wrong": (ex ^ np.eye(N, dtype=np.uint8)[0][None, :], ez)}
for basis in ("sparse", "dense"):
    for loss, form in (("boxplus", "astra"), ("sine", "astra"), ("sine", "lp")):
        dl = DegLoss(code, loss=loss, basis=basis, sine_form=form, verbose=False)
        vals = {}
        for name, (a, b) in cases.items():
            out = logits_from_estimate(a, b); v = dl(out, targets); v.backward(); vals[name] = (float(v), float(out.grad.abs().max()))
        print(f"{basis:6s} {loss}{'/'+form if loss=='sine' else ''}: " + " | ".join(f"{k}: loss {v[0]:.3f} |grad|max {v[1]:.1e}" for k, v in vals.items()))
        assert vals["exact"][0] < 1e-3 and vals["plus stabilizer"][0] < 1e-3 and vals["plus logical"][0] > 0.02, (basis, loss, vals)
# Astra's ler_loss equals the sine loss on the dense rows (Astra form)
GNNDecoder.hxperp = torch.FloatTensor(code.hx_perp); GNNDecoder.hzperp = torch.FloatTensor(code.hz_perp)
out = torch.randn(bs * size, 4) * 3
ref = ler_loss(out, targets, code); ours = DegLoss(code, "sine", "dense", "astra", verbose=False)(out, targets)
print("Astra ler_loss vs sine/dense/astra:", float(ref), float(ours)); assert abs(float(ref) - float(ours)) < 1e-5
# indicator LLR sanity vs direct probabilities
lam_x, lam_z = indicator_llrs(out, code); p = torch.softmax(out.view(bs, size, 4)[:, N:, :], -1)
assert torch.allclose(lam_x, torch.log((p[..., 0] + p[..., 2]) / (p[..., 1] + p[..., 3])), atol=1e-5); print("indicator LLR ok")
# random logits: boxplus loss finite, gradient nonzero, works in float16 autocast (CPU bfloat16)
out = (torch.randn(bs * size, 4) * 30).requires_grad_(True); dl = DegLoss(code, "boxplus", "sparse", verbose=False)
with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
    v = dl(out, targets)
v.backward(); print("boxplus sparse random logits (|lam| up to ~60): loss", float(v), "grad finite", bool(torch.isfinite(out.grad).all()), "grad max", float(out.grad.abs().max()))
assert torch.isfinite(v) and torch.isfinite(out.grad).all()
print("ALL OK")
