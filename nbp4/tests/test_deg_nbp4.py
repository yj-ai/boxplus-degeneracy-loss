"""CPU checks of the boxplus loss in NBP4.  Run: CUDA_VISIBLE_DEVICES="" python tests/test_deg_nbp4.py"""
import os, sys, torch, numpy as np, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nbp_orig import NBP_oc, addDeploarizationErrorGiveEp
from nbp_deg import NBP_deg
from deg_loss_nbp4 import boxplus_loss, sine_loss_ref, residual_llrs, boxplus_rows, hard_decision
torch.manual_seed(0); np.random.seed(0); random.seed(0); torch.set_num_threads(4)
SP = os.environ.get("NBP_TEST_DIR", "/tmp/nbp_deg_test"); os.makedirs(SP, exist_ok=True)

def make(m, iters, bs, loss_kind, w_r=None):
    return NBP_deg(32, 2, m, m // 2, m // 2, "toric", iters, batch_size=bs, loss_kind=loss_kind, save_dir=SP, w_r=w_r)

# 1. the vectorized sine loss equals the original loss (conventions of Gamma_all / flips / rows)
bs = 16; dec = make(30, 5, bs, "sine")
ex, ez = addDeploarizationErrorGiveEp(32, 0.1, bs)
loss, loss_min = dec(ex, ez, 0.1, batch_size=bs)   # sets qx, qz, qy, qi
# Tau_all from one decoding pass
_, _, Tau = dec.decode_eval(ex, ez, 0.1)
Gy, Gx_, Gz_ = Tau[:, 0, :], Tau[:, 1, :], Tau[:, 2, :]
lamX = dec.log1pexp(-Gx_) - dec.fx(-Gz_, -Gy); lamZ = dec.log1pexp(-Gz_) - dec.fx(-Gx_, -Gy)
Gamma_all = torch.stack([lamX, lamZ], 1)
l_orig = dec.loss(Gamma_all); l_ref = sine_loss_ref(Gamma_all, dec.qx, dec.qz, dec.qy, dec.Gx2, dec.Gz2)
print(f"[1] sine original vs vectorised: max|diff| = {(l_orig - l_ref).abs().max().item():.2e}")
assert torch.allclose(l_orig, l_ref, atol=1e-4)

# 2. boxplus special cases on synthetic LLRs
Gx = dec.Gx2; Gz = dec.Gz2; n = 32
def llrs_from_error(xh, zh, mag=20.0):
    # lambda_X = ln P(commute with X)/P(anticommute): anticommute iff e_hat in {Z,Y} i.e. zh=1 ; lambda_Z: anticommute iff xh=1
    lamX = mag * (1 - 2 * zh); lamZ = mag * (1 - 2 * xh); return torch.stack([lamX, lamZ], 1)
def masks(ex, ez):
    qx = ((ex == 1) & (ez == 0)).float(); qz = ((ez == 1) & (ex == 0)).float(); qy = ((ex == 1) & (ez == 1)).float(); return qx, qz, qy
ex = torch.zeros(1, n); ez = torch.zeros(1, n); ex[0, 3] = 1; ez[0, 7] = 1; ez[0, 3] = 1   # Y on 3, Z on 7
qx, qz, qy = masks(ex, ez)
L_exact = boxplus_loss(llrs_from_error(ex, ez), qx, qz, qy, Gx, Gz).item()
# stabilizer: a row of H (weight-4 X-check) added as X error -> still satisfies all of S_perp
from nbp_orig import readAlist
H = torch.from_numpy(readAlist("./PCMs/toric_32_2/toric_32_2_H_30.alist")).float()
stabX = H[0:1]; ex2 = torch.remainder(ex + stabX, 2)
L_stab = boxplus_loss(llrs_from_error(ex2, ez), qx, qz, qy, Gx, Gz).item()
# logical: row of Gx that is not in rowspace(H_X) -> pick the Gx row with the largest weight (logical operators have weight d=4 here too) -> test by rank
import numpy as np
def gf2_rank(A):
    A = A.copy() % 2; r = 0
    for c in range(A.shape[1]):
        piv = np.where(A[r:, c] == 1)[0]
        if len(piv) == 0: continue
        p = piv[0] + r; A[[r, p]] = A[[p, r]]; A[[i for i in range(A.shape[0]) if i != r and A[i, c] == 1]] ^= A[r]; r += 1
        if r == A.shape[0]: break
    return r
HX = H[0:15].numpy().astype(int); rHX = gf2_rank(HX)
logical_row = None
for i in range(Gx.shape[0]):
    if gf2_rank(np.vstack([HX, Gx[i].numpy().astype(int)])) > rHX: logical_row = Gx[i:i+1]; break
ex3 = torch.remainder(ex + logical_row, 2)
L_log = boxplus_loss(llrs_from_error(ex3, ez), qx, qz, qy, Gx, Gz).item()
ex4 = ex.clone(); ex4[0, 20] = 1   # single wrong bit -> violates some rows
L_bit = boxplus_loss(llrs_from_error(ex4, ez), qx, qz, qy, Gx, Gz).item()
print(f"[2] boxplus: exact {L_exact:.2e} | +stabilizer {L_stab:.2e} | +logical {L_log:.2f} | +1 wrong bit {L_bit:.2f}")
assert L_exact < 1e-4 and L_stab < 1e-4 and L_log > 5 and L_bit > 5   # float32 phi: ~62 rows x e^{-17.6}
# same cases with sine
S = [sine_loss_ref(llrs_from_error(e, ez), qx, qz, qy, Gx, Gz).item() for e in (ex, ex2, ex3, ex4)]
print(f"    sine   : exact {S[0]:.2e} | +stabilizer {S[1]:.2e} | +logical {S[2]:.2f} | +1 wrong bit {S[3]:.2f}")

# 3. hard_decision equals the original check_syndrome
xh, zh = hard_decision(Tau); sm, sc = dec.check_syndrome(Tau)
assert torch.equal(xh, dec.xhat) and torch.equal(zh, dec.zhat); print("[3] hard decision identical to check_syndrome")

# 4. one optimization step: NBP_deg(loss='sine') equals the original NBP_oc on the same batch, bitwise
def step(dec, ex, ez, ep0, lr=1.0):
    opt = torch.optim.SGD([{'params': dec.weights_llr, 'lr': lr}, {'params': dec.weights_vn, 'lr': lr}, {'params': dec.weights_cn, 'lr': lr}])
    loss, loss_min = dec(ex, ez, ep0, batch_size=ex.shape[0]); opt.zero_grad(); loss_min.backward()
    for p in range(dec.n_iterations):
        dec.weights_vn[p].grad.data.clamp_(-1e-3, 1e-3); dec.weights_cn[p].grad.data.clamp_(-1e-3, 1e-3); dec.weights_llr[p].grad.data.clamp_(-1e-3, 1e-3)
    opt.step(); return loss_min.item()
bs = 12; ex, ez = addDeploarizationErrorGiveEp(32, 0.08, bs)
d_o = NBP_oc(32, 2, 96, 48, 48, "toric", 4, batch_size=bs); d_n = make(96, 4, bs, "sine")
l1 = step(d_o, ex, ez, 0.45); l2 = step(d_n, ex, ez, 0.45)
md = max((a - b).abs().max().item() for a, b in zip(d_o.weights_cn + d_o.weights_vn + d_o.weights_llr, d_n.weights_cn + d_n.weights_vn + d_n.weights_llr))
print(f"[4] one SGD step: original loss_min {l1:.6f} vs NBP_deg(sine) {l2:.6f}; max param diff {md:.1e}"); assert md == 0.0
# w_r override
d_w = make(96, 4, bs, "boxplus", w_r=0.15); u = torch.unique(d_w.weights_cn[0]).tolist(); print(f"    w_r=0.15 override -> weights_cn[0] unique {u}"); assert 0.15 in [round(v, 6) for v in u] and 0.1 not in [round(v, 6) for v in u]
# boxplus step runs and changes weights
d_b = make(96, 4, bs, "boxplus"); lb = step(d_b, ex, ez, 0.45)
print(f"    boxplus step loss_min {lb:.4f}; weights saved under {d_b.weights_path()}: {sorted(os.listdir(d_b.weights_path()))}")
import shutil; shutil.rmtree("./training_results/toric_32_2_30", ignore_errors=True); shutil.rmtree("./training_results/toric_32_2_96", ignore_errors=True)
print("NBP4 PORT OK")

# 5. row subsets: selection of the logical rows and the loss on the logical rows only
from deg_loss_nbp4 import select_rows, logical_row_mask, gf2_rank
for (nn_, mm, mfull) in [(32, 30, 96), (200, 198, 600)]:
    d5 = NBP_deg(nn_, 2, mm, mm // 2, mm // 2, "toric", 2, batch_size=2, loss_kind="boxplus", save_dir=SP)
    mx = logical_row_mask(d5.Gx[0].numpy(), d5.Hx[0].numpy()); mz = logical_row_mask(d5.Gz[0].numpy(), d5.Hz[0].numpy())
    print(f"[5] toric n={nn_} m={mm}: Gx rows {d5.Gx.shape[1]}, logical rows X {int(mx.sum())} Z {int(mz.sum())}, rank(Hx) {gf2_rank(d5.Hx[0].numpy())}, rank(Gx) {gf2_rank(d5.Gx[0].numpy())}")
    assert mx.sum() == 2 and mz.sum() == 2
    d6 = NBP_deg(nn_, 2, mfull, mfull // 2, mfull // 2, "toric", 2, batch_size=2, loss_kind="boxplus", save_dir=SP, rows="L")
    assert d6.n_rows == (2, 2), d6.n_rows
GxL, GzL = select_rows(dec.Gx[0], dec.Gz[0], dec.Hx[0], dec.Hz[0], "L"); GxH, GzH = select_rows(dec.Gx[0], dec.Gz[0], dec.Hx[0], dec.Hz[0], "H")
# residual = a single X error on one qubit: violates stabilizer rows (syndrome changes) but no logical flip -> L-only loss ~0, all/H large
ex5 = ex[:1].clone(); ez5 = ez[:1].clone(); e_hat = ex5.clone(); e_hat[0, 9] = 1 - e_hat[0, 9]
q5 = masks(ex5, ez5)
L_L = boxplus_loss(llrs_from_error(e_hat, ez5), *q5, GxL, GzL).item(); L_H = boxplus_loss(llrs_from_error(e_hat, ez5), *q5, GxH, GzH).item(); L_all = boxplus_loss(llrs_from_error(e_hat, ez5), *q5, Gx, Gz).item()
# residual = logical operator: L-only large, H-only ~0
e_log = torch.remainder(ex5 + logical_row, 2)
L_L2 = boxplus_loss(llrs_from_error(e_log, ez5), *q5, GxL, GzL).item(); L_H2 = boxplus_loss(llrs_from_error(e_log, ez5), *q5, GxH, GzH).item()
print(f"    single-bit residual: L-only {L_L:.2e} | H-only {L_H:.1f} | all {L_all:.1f};  logical residual: L-only {L_L2:.1f} | H-only {L_H2:.2e}")
assert L_L < 1e-3 and L_H > 5 and L_L2 > 5 and L_H2 < 1e-3
print("ROWS OPTION OK")
