"""Boxplus degeneracy loss for the NBP4 decoder (same rows S_perp = [Gx; Gz] as the original sine loss).

Conventions of the original code (train_toric_L8.py):
  Gamma_all = (lambda_X, lambda_Z), shape (B, 2, n), lambda_X = ln P(<e_hat,X>=0)/P(<e_hat,X>=1) (commute/anticommute with X),
  original loss: prob = sigmoid(-Gamma_all) = P(anticommute); rows of Gx (X-type operators) use lambda_X flipped where the
  true error anticommutes with X (e in {Z,Y}); rows of Gz use lambda_Z flipped where e in {X,Y};
  loss_sine = sum_rows |sin(pi/2 * sum_{i in row} P(<e_i+e_hat_i, row_i> = 1))|  (per sample), min over iterations, mean over batch.
Boxplus version: residual LLR lam_res = (1 - 2<e_i,row-type>) * lambda; row LLR = boxplus over the support (tanh rule, exact phi);
  loss = sum_rows BCE(sigmoid(row LLR), 1) = sum_rows softplus(-row LLR)  (label 'row satisfied').
For a row of weight w and Bernoulli-independent residual bits this is -log P(row parity even), the exact quantity whose smooth
surrogate the sine loss approximates.
"""
import numpy as np
import torch
import torch.nn.functional as F


def phi_exact(x, xmax=80.0):
    # phi(x) = -log tanh(x/2) = log1p(2 / expm1(x)), self-inverse; exact in float32 down to phi ~ 1e-15
    x = torch.clamp(x, min=1e-15, max=xmax)
    return torch.log1p(2.0 / torch.expm1(x))


def boxplus_rows(lam, M):
    """lam: (B, n) LLRs; M: (R, n) 0/1 float row matrix. Returns (B, R) row LLRs = boxplus over each row's support."""
    Mt = M.t()
    phis = phi_exact(lam.abs()) @ Mt                           # (B, R) sum of phi over support
    neg = ((lam < 0).float() @ Mt)                             # number of negative LLRs in support
    sign = 1.0 - 2.0 * torch.remainder(neg, 2.0)
    return sign * phi_exact(phis)


def residual_llrs(Gamma_all, qx, qz, qy):
    """Residual-error LLRs for X-type rows (Gx) and Z-type rows (Gz).
    Gamma_all[:,0,:] = lambda_X (commute vs anticommute with X); true error anticommutes with X iff e in {Z, Y}.
    Gamma_all[:,1,:] = lambda_Z; true error anticommutes with Z iff e in {X, Y}."""
    lamX = Gamma_all[:, 0, :].float()
    lamZ = Gamma_all[:, 1, :].float()
    flipX = ((qz + qy) > 0).float()          # <e_i, X> = 1
    flipZ = ((qx + qy) > 0).float()          # <e_i, Z> = 1
    return (1.0 - 2.0 * flipX) * lamX, (1.0 - 2.0 * flipZ) * lamZ


def boxplus_loss(Gamma_all, qx, qz, qy, Gx, Gz, reduction="sum"):
    """Returns per-sample loss, shape (1, B) like the original NBP_oc.loss."""
    lamX_res, lamZ_res = residual_llrs(Gamma_all, qx, qz, qy)
    hX = boxplus_rows(lamX_res, Gx)          # rows of Gx paired with lambda_X (as in the original: synz = Gx @ correctionz)
    hZ = boxplus_rows(lamZ_res, Gz)
    h = torch.cat([hX, hZ], dim=1)           # (B, R_total) row LLRs of the residual error
    per_row = F.softplus(-h)                 # BCE(sigmoid(h), 1)
    loss = per_row.sum(1) if reduction == "sum" else per_row.mean(1)
    return loss.unsqueeze(0)


def sine_loss_ref(Gamma_all, qx, qz, qy, Gx, Gz):
    """Vectorized form of the original NBP_oc.loss (used by the tests and by train_toric_deg_vecsine.py)."""
    pX = torch.sigmoid(-Gamma_all[:, 0, :].float()); pZ = torch.sigmoid(-Gamma_all[:, 1, :].float())
    flipX = ((qz + qy) > 0).float(); flipZ = ((qx + qy) > 0).float()
    rX = flipX * (1 - pX) + (1 - flipX) * pX   # P(<e_i + e_hat_i, X> = 1)
    rZ = flipZ * (1 - pZ) + (1 - flipZ) * pZ
    sX = rX @ Gx.t(); sZ = rZ @ Gz.t()
    s = torch.cat([sX, sZ], dim=1)
    return torch.abs(torch.sin(torch.pi / 2 * s)).sum(1).unsqueeze(0)


def hard_decision(Tau):
    """Original check_syndrome rule: Tau = (Gamma_Y, Gamma_X, Gamma_Z) (B,3,n); prepend 0 for I; argmin -> {I,Y,X,Z}."""
    z0 = torch.zeros(Tau.shape[0], 1, Tau.shape[2], device=Tau.device, dtype=Tau.dtype)
    idx = torch.cat([z0, Tau], dim=1).argmin(1)
    xhat = ((idx == 1) | (idx == 2)).float(); zhat = ((idx == 1) | (idx == 3)).float()
    return xhat, zhat


# row-subset selection ('all' = [H; L], 'L' = logical rows only, 'H' = stabilizer rows only)
def gf2_rank(A):
    A = (np.asarray(A) % 2).astype(np.uint8).copy(); r = 0; rows, cols = A.shape
    for c in range(cols):
        piv = np.nonzero(A[r:, c])[0]
        if len(piv) == 0: continue
        pr = piv[0] + r; A[[r, pr]] = A[[pr, r]]
        others = np.nonzero(A[:, c])[0]; others = others[others != r]; A[others] ^= A[r]; r += 1
        if r == rows: break
    return r


def logical_row_mask(G, Hsub):
    """Boolean mask over the rows of G (normalizer rows of one Pauli type) selecting a minimal set of logical
    representatives: rows are scanned in order of increasing weight and kept only if they raise the GF(2) rank of
    [Hsub; kept rows]; the scan stops when the rank of G is reached. For a basis G this returns exactly k rows
    (toric d=10: 2 per type); for an overcomplete G (toric d=4 alist, 152 rows) it returns the k lightest independent
    logical rows instead of every row that carries a logical component. Hsub = check rows of the same type."""
    G = (np.asarray(G) % 2).astype(np.uint8); Hsub = (np.asarray(Hsub) % 2).astype(np.uint8)
    rH = gf2_rank(Hsub); rG = gf2_rank(np.vstack([Hsub, G])); mask = np.zeros(G.shape[0], bool)
    cur = Hsub; r = rH
    for i in np.argsort(G.sum(1), kind="stable"):
        if r == rG: break
        cand = np.vstack([cur, G[i][None, :]]); rc = gf2_rank(cand)
        if rc > r: mask[i] = True; cur = cand; r = rc
    return mask


def stabilizer_row_mask(G, Hsub):
    """True where the row of G lies in rowspace(Hsub), i.e. is a (product of) stabilizer(s) of that type."""
    G = (np.asarray(G) % 2).astype(np.uint8); Hsub = (np.asarray(Hsub) % 2).astype(np.uint8); rH = gf2_rank(Hsub)
    return np.array([gf2_rank(np.vstack([Hsub, g[None, :]])) == rH for g in G])


def select_rows(Gx, Gz, Hx, Hz, rows="all"):
    """Return (Gx_sub, Gz_sub) torch matrices for the requested row set. Rows are taken from the normalizer matrices of
    the original code, so 'all' is the row set of the original sine loss; 'L' keeps a minimal set of lightest logical rows
    (k per type); 'H' keeps the rows inside rowspace(H) (pure stabilizers). For an overcomplete G, 'L' + 'H' is smaller
    than 'all'."""
    if rows == "all": return Gx, Gz
    if rows == "L":
        mx = logical_row_mask(Gx.cpu().numpy(), Hx.cpu().numpy()); mz = logical_row_mask(Gz.cpu().numpy(), Hz.cpu().numpy())
    else:
        mx = stabilizer_row_mask(Gx.cpu().numpy(), Hx.cpu().numpy()); mz = stabilizer_row_mask(Gz.cpu().numpy(), Hz.cpu().numpy())
    return Gx[torch.from_numpy(mx)], Gz[torch.from_numpy(mz)]
