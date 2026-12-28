"""CPU checks of rowgrad_core (per-row input-level gradients of the boxplus and sine row losses):  python tests/test_rowgrad_core.py"""
import os, sys, math, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bb_panq_functions import bb_code
from deg_loss import DegLoss, RowSet, boxplus_rows, phi_exact, indicator_llrs, split_error_targets
from rowgrad_core import edge_grads, row_stats, pool_parts
torch.manual_seed(0); np.random.seed(0)
code = bb_code(6); N = code.N; size = 2 * N

def rsum(t, rs): return torch.zeros(t.shape[0], rs.num_rows, dtype=t.dtype).index_add_(1, rs.row, t)

# 1. the core reproduces the host losses and their gradients (double precision, random logits, both row sets)
bs = 6
out = (torch.randn(bs * size, 4, dtype=torch.float64) * 3.)
tg = torch.cat([torch.zeros(bs, N, dtype=torch.long), torch.randint(0, 4, (bs, N))], 1).reshape(-1)
lam_x, lam_z = (t.double() for t in indicator_llrs(out, code)); e_x, e_z = split_error_targets(tg, code)      # indicator_llrs returns float32
for basis in ("dense", "sparse"):
    dbox = DegLoss(code, "boxplus", basis, verbose=False); dsin = DegLoss(code, "sine", basis, sine_form="astra", verbose=False)
    tot_box = tot_sin = 0.
    for lam, e, rs, M in ((lam_x, e_x, dbox.rs_x, dsin.Mx_t), (lam_z, e_z, dbox.rs_z, dsin.Mz_t)):
        e = e.double(); M = M.double()
        c = edge_grads(lam, e, rs.row, rs.vn, rs.num_rows, phi_exact, sine_form="astra")
        lam_res = (1. - 2. * e) * lam
        assert torch.allclose(c["h"], boxplus_rows(lam_res, rs), rtol=1e-9, atol=1e-9)                      # row LLR
        q = torch.abs(torch.sin(math.pi / 2 * (e + torch.sigmoid(-lam))))
        assert torch.allclose(c["x"], q @ M.T, rtol=1e-9, atol=1e-9)                                         # sine row argument
        # per-qubit gradients: scatter of the edge gradients == autograd of the summed row losses with respect to lambda
        l = lam.clone().requires_grad_(True)
        gb = torch.autograd.grad(F.softplus(-boxplus_rows((1. - 2. * e) * l, rs)).sum(), l)[0]
        gsn = torch.autograd.grad(torch.abs(torch.sin(math.pi / 2 * (torch.abs(torch.sin(math.pi / 2 * (e + torch.sigmoid(-l)))) @ M.T))).sum(), l)[0]
        sc = lambda t: torch.zeros(bs, N, dtype=torch.float64).index_add_(1, rs.vn, t)
        assert torch.allclose(sc(c["g_box"]), gb, rtol=1e-7, atol=1e-10) and torch.allclose(sc(c["g_sin"]), gsn, rtol=1e-7, atol=1e-10)
        # G_r = f_r J_r for both losses
        Gb, Jb, Gs, Js = rsum(c["g_box"].abs(), rs), rsum(c["j_box"].abs(), rs), rsum(c["g_sin"].abs(), rs), rsum(c["j_sin"].abs(), rs)
        fb = torch.sigmoid(-c["h"]); fs = (math.pi / 2) * torch.abs(torch.cos(math.pi / 2 * c["x"]))
        assert torch.allclose(Gb, fb * Jb, rtol=1e-7, atol=1e-12) and torch.allclose(Gs, fs * Js, rtol=1e-7, atol=1e-12)
        assert float(Jb.max()) <= 1. + 1e-9                                                                  # boxplus is 1-Lipschitz in the sup norm
        assert float(c["g_sin"].abs().max()) <= (math.pi / 2) ** 2 / 4 + 1e-9                                # per-edge bound of the sine surrogate
        tot_box = tot_box + c["l_box"].mean(); tot_sin = tot_sin + c["l_sin"].mean()
        st = row_stats(c, lam, rs.row, rs.vn, rs.num_rows, rs.weights)
        assert st["all"]["n"] == bs * rs.num_rows == st["violated"]["n"] + st["satisfied"]["n"] == sum(d["n"] for d in st["by_weight"])
        assert st["violated"]["n"] == st["conf_violated"]["n"] + st["unconf_violated"]["n"] == sum(d["n"] for d in st["viol_by_conf"]) == sum(d["n_viol"] for d in st["by_weight"])
        assert abs(st["all"]["G_box"] - float(Gb.mean())) < 1e-4 * float(Gb.mean()) + 1e-12 and abs(st["all"]["G_sin"] - float(Gs.mean())) < 1e-4 * float(Gs.mean())
        pp = pool_parts([st, st])
        assert abs(pp["frac_violated"] - st["violated"]["n"] / st["n_rows"]) < 1e-12 and abs(pp["violated_G_box"] - st["violated"]["G_box"]) < 1e-9 * max(1., st["violated"]["G_box"])
        assert [d["w"] for d in pp["by_weight"]] == [d["w"] for d in st["by_weight"]] and pp["by_weight"][0]["n"] == 2 * st["by_weight"][0]["n"]
    hb, hs = float(dbox(out.float(), tg)), float(dsin(out.float(), tg))
    assert abs(float(tot_box) - hb) < 2e-4 * max(1., hb) and abs(float(tot_sin) - hs) < 2e-4 * max(1., hs), (basis, float(tot_box), hb, float(tot_sin), hs)
    print(f"{basis:6s} rows {dbox.info['rows']}: core loss = host loss (boxplus {hb:.5f}, sine {hs:.5f}); edge gradients = autograd; G = f J")
print("HOST CONSISTENCY OK")

# 2. the two regimes of the boxplus Jacobian on single rows of weight w (one violated row: one residual flip)
print("\n w | confident (|l| = 10): J_box  G_box  largest share | uncertain (|l| = 0.5): J_box   closed form | sine G confident / uncertain")
for w in (4, 6, 12, 19, 32):
    rs = RowSet(np.ones((1, w), np.uint8)); e = torch.zeros(1, w, dtype=torch.float64); e[0, 0] = 1.          # true flip on qubit 0, decoder says 'no flip' everywhere
    res = {}
    for name, a in (("conf", 10.), ("unc", 0.5)):
        lam = torch.full((1, w), a, dtype=torch.float64)
        c = edge_grads(lam, e, rs.row, rs.vn, rs.num_rows, phi_exact, sine_form="astra")
        res[name] = (float(c["j_box"].abs().sum()), float(c["g_box"].abs().sum()), float(c["g_box"].abs().max() / c["g_box"].abs().sum()), float(c["g_sin"].abs().sum()), float(c["h"]))
    t = math.tanh(0.25); closed = w * t ** (w - 1) * (1 - t * t) / (1 - t ** (2 * w))
    print(f"{w:2d} | {res['conf'][0]:27.4f} {res['conf'][1]:6.4f} {res['conf'][2]:14.4f} | {res['unc'][0]:28.3e} {closed:13.3e} | {res['conf'][3]:.2e} / {res['unc'][3]:.3f}")
    assert res["conf"][4] < 0 and abs(res["conf"][0] - 1.) < 1e-3 and res["conf"][1] > 0.99 and abs(res["conf"][2] - 1. / w) < 1e-3      # norm preserved, shared equally: 1/w each
    assert abs(res["unc"][0] - closed) < 1e-6 * closed + 1e-15                                                                          # exponential attenuation in w
    assert res["conf"][3] < 1e-3                                                                                                        # sine: no input gradient on a confidently violated row
# unequal reliabilities, confident: the Jacobian weights are softmin weights exp(-|l_i|) / sum_j exp(-|l_j|) (not 1/w)
w = 8; rs = RowSet(np.ones((1, w), np.uint8)); a = torch.tensor([[6., 7., 8., 9., 10., 11., 12., 13.]], dtype=torch.float64); e = torch.zeros(1, w, dtype=torch.float64); e[0, 3] = 1.
c = edge_grads(a, e, rs.row, rs.vn, rs.num_rows, phi_exact, sine_form="astra"); sm = torch.softmax(-a, 1)
print("unequal reliabilities 6..13: |d Lambda / d lambda_i| =", [round(float(x), 4) for x in c["j_box"].abs()[0]], "\n                         softmin weights =", [round(float(x), 4) for x in sm[0]])
assert torch.allclose(c["j_box"].abs(), sm, atol=2e-3) and abs(float(c["j_box"].abs().sum()) - 1.) < 2e-3
# float32, as in training: same statistics, and saturation of the implemented phi
lam32 = torch.full((2, 12), 45., dtype=torch.float32); e32 = torch.zeros(2, 12); e32[:, 0] = 1.; rs = RowSet(np.ones((1, 12), np.uint8))
c = edge_grads(lam32, e32, rs.row, rs.vn, rs.num_rows, phi_exact, sine_form="astra"); st = row_stats(c, lam32, rs.row, rs.vn, rs.num_rows, rs.weights)
print("float32, |l| = 45 on a violated row of weight 12: row LLR", float(c["h"][0, 0]), "| G_box", st["violated"]["G_box"], "| frac |l| > 40:", st["lam"]["frac_gt40"])
for form in ("lp", "nbp4"):
    c = edge_grads(lam_x, e_x.double(), dbox.rs_x.row, dbox.rs_x.vn, dbox.rs_x.num_rows, phi_exact, sine_form=form); assert torch.isfinite(c["g_sin"]).all()
print("ROWGRAD CORE OK")
