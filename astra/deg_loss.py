"""Degeneracy-aware loss terms for the Astra GNN decoder (PyTorch).

loss  = 'boxplus' : residual-error indicator LLRs, boxplus (exact phi) over the rows of M, BCE toward "satisfied"
        'sine'    : Astra's ler_loss (double |sin|, sine_form='astra') or Liu-Poulin's |sin(pi/2 * M(e+p))| (sine_form='lp')
        'none'    : no degeneracy term
basis = 'dense'   : Gaussian-elimination kernel bases code.hx_perp / code.hz_perp (the rows used by Astra)
        'sparse'  : [H_Z; L_Z] and [H_X; L_X] with low-weight logical representatives (same row space, sparse rows)

Conventions (Astra): per-sample node vector = [N syndrome nodes | N error nodes]; error-node classes 0=I, 1=X, 2=Z, 3=Y
(targets = e_x + 2 e_z).  Rows of M_x detect X errors (M_x spans ker H_X); rows of M_z detect Z errors (M_z spans ker H_Z).
Every loss returns the mean over rows and batch (Astra's ler_loss: mean over rows, then sum over batch / batch_size).
"""
import os, hashlib
import numpy as np
import torch
import torch.nn.functional as F


# GF(2) helpers and low-weight logical representatives
def _rref(M):
    A = (np.asarray(M) % 2).astype(np.uint8).copy(); m, n = A.shape; piv, r = [], 0
    for c in range(n):
        if r >= m: break
        rows = np.nonzero(A[r:, c])[0]
        if rows.size == 0: continue
        p = r + rows[0]
        if p != r: A[[r, p]] = A[[p, r]]
        mask = A[:, c].astype(bool); mask[r] = False
        A[mask] ^= A[r]; piv.append(c); r += 1
    return A, piv, r


def gf2_rank(M):
    return _rref(M)[2]


class _IncrementalSpan:
    def __init__(self, n): self.rows = {}
    def reduce(self, v):
        v = (np.asarray(v) % 2).astype(np.uint8).copy()
        while True:
            nz = np.nonzero(v)[0]
            if nz.size == 0: return v
            c = nz[0]
            if c in self.rows: v ^= self.rows[c]
            else: return v
    def add(self, v):
        v = self.reduce(v); nz = np.nonzero(v)[0]
        if nz.size == 0: return False
        self.rows[nz[0]] = v; return True


def greedy_weight_reduce(v, S, max_rounds=400):
    """Reduce wt(v) by XOR-ing stabilizer generators (single and pair moves). Heuristic; any representative is valid."""
    S = np.asarray(S).astype(np.int32); SS, ws = S @ S.T, S.sum(1)
    v = np.asarray(v).astype(np.int32).copy()
    for _ in range(max_rounds):
        ov = S @ v; g1 = 2 * ov - ws; r = int(np.argmax(g1))
        if g1[r] > 0: v ^= S[r]; continue
        Sv = S * v[None, :]; triple = Sv @ Sv.T
        gain = (g1[:, None] + g1[None, :]) + 2 * SS - 4 * triple; np.fill_diagonal(gain, -10 ** 9)
        i, j = np.unravel_index(int(np.argmax(gain)), gain.shape)
        if gain[i, j] > 0: v ^= S[i]; v ^= S[j]; continue
        break
    return v.astype(np.uint8)


def low_weight_logical_basis(H_check, S_stab, L_generic):
    """K low-weight logical representatives, independent modulo S_stab (rows of the same-type stabilizers)."""
    H_check = np.asarray(H_check) % 2; S_stab = np.asarray(S_stab) % 2; L_generic = np.asarray(L_generic) % 2
    K = L_generic.shape[0]
    cands = [greedy_weight_reduce(v, S_stab) for v in L_generic]
    cands.sort(key=lambda v: int(v.sum()))
    span = _IncrementalSpan(H_check.shape[1])
    for s in S_stab: span.add(s)
    chosen = []
    for v in cands:
        if len(chosen) == K: break
        assert not np.any((H_check @ v) % 2)
        if span.add(v): chosen.append(v)
    assert len(chosen) == K, f"found {len(chosen)} of {K} logicals"
    return np.stack(chosen).astype(np.uint8)


def _code_hash(code):
    h = hashlib.md5(); h.update(np.ascontiguousarray(code.hx).astype(np.uint8).tobytes()); h.update(np.ascontiguousarray(code.hz).astype(np.uint8).tobytes())
    return h.hexdigest()[:10]


def build_deg_matrices(code, basis="sparse", cache_dir=None, verbose=True):
    """(Mx, Mz, info): Mx rows detect X errors (span ker H_X), Mz rows detect Z errors (span ker H_Z)."""
    hx = np.asarray(code.hx) % 2; hz = np.asarray(code.hz) % 2
    if basis == "dense":
        Mx, Mz = (np.asarray(code.hx_perp) % 2).astype(np.uint8), (np.asarray(code.hz_perp) % 2).astype(np.uint8)
        info = {"basis": "dense", "rows": [int(Mx.shape[0]), int(Mz.shape[0])], "row_weight_median": [float(np.median(Mx.sum(1))), float(np.median(Mz.sum(1)))]}
    elif basis == "sparse":
        cache_dir = cache_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
        os.makedirs(cache_dir, exist_ok=True)
        f = os.path.join(cache_dir, f"logicals_{code.name}_{_code_hash(code)}.npz")
        if os.path.exists(f):
            d = np.load(f); Lz, Lx = d["Lz"], d["Lx"]
        else:
            Lz = low_weight_logical_basis(hx, hz, np.asarray(code.lz))   # Z-type logicals: in ker H_X, detect X errors
            Lx = low_weight_logical_basis(hz, hx, np.asarray(code.lx))   # X-type logicals: in ker H_Z, detect Z errors
            np.savez(f, Lz=Lz, Lx=Lx)
        assert gf2_rank((Lx @ Lz.T) % 2) == Lz.shape[0]
        Mx = np.vstack([hz, Lz]).astype(np.uint8); Mz = np.vstack([hx, Lx]).astype(np.uint8)
        assert gf2_rank(Mx) == gf2_rank(np.asarray(code.hx_perp)) and gf2_rank(Mz) == gf2_rank(np.asarray(code.hz_perp))
        info = {"basis": "sparse", "rows": [int(Mx.shape[0]), int(Mz.shape[0])], "Lz_weights": Lz.sum(1).tolist(), "Lx_weights": Lx.sum(1).tolist(),
                "generic_Lz_weights": np.asarray(code.lz).sum(1).tolist()}
    else:
        raise ValueError(basis)
    if verbose:
        print(f"[deg_loss] {code.name} basis={basis}: Mx {Mx.shape} (row wt {Mx.sum(1).min()}..{Mx.sum(1).max()}), Mz {Mz.shape} (row wt {Mz.sum(1).min()}..{Mz.sum(1).max()})")
    return Mx, Mz, info


# panqec surface code adapter
class SurfaceCodeAdapter:
    """Wraps a panqec CSS code (e.g. surface_2d.RotatedPlanar2DCode) into the css_code-like interface used here.

    hx, hz          : dense parity-check matrices (rows of hz detect X errors)
    hx_perp, hz_perp: Gaussian-elimination kernel bases (ldpc.mod2.nullspace, as in Astra's gnn_train.py)
    lx, lz          : X-/Z-type logical operators (x part of logicals_x, z part of logicals_z); weight d for the rotated planar code
    n_checks        : number of syndrome nodes in Astra's node vector (d^2-1 for the rotated planar code)
    """
    def __init__(self, pq_code, name=None):
        self.pq = pq_code
        self.hx = np.asarray(pq_code.Hx.toarray() if hasattr(pq_code.Hx, "toarray") else pq_code.Hx).astype(np.uint8) % 2
        self.hz = np.asarray(pq_code.Hz.toarray() if hasattr(pq_code.Hz, "toarray") else pq_code.Hz).astype(np.uint8) % 2
        self.N, self.K = int(pq_code.n), int(pq_code.k)
        n = self.N
        try:
            from ldpc.mod2 import nullspace
            self.hx_perp = (np.asarray(nullspace(self.hx)) % 2).astype(np.uint8); self.hz_perp = (np.asarray(nullspace(self.hz)) % 2).astype(np.uint8)
        except Exception:
            self.hx_perp, self.hz_perp = _gf2_kernel(self.hx), _gf2_kernel(self.hz)
        lx = np.asarray(pq_code.logicals_x).reshape(self.K, 2 * n); lz = np.asarray(pq_code.logicals_z).reshape(self.K, 2 * n)
        self.lx = (lx[:, :n] % 2).astype(np.uint8); self.lz = (lz[:, n:] % 2).astype(np.uint8)
        assert not np.any(lx[:, n:]) and not np.any(lz[:, :n]), "expected pure X-type / Z-type logicals"
        assert not np.any((self.hx @ self.lz.T) % 2) and not np.any((self.hz @ self.lx.T) % 2)
        self.n_checks = int(self.hx.shape[0] + self.hz.shape[0])
        self.name = name or f"RP_d{getattr(pq_code, 'd', '?')}_n{n}_k{self.K}"


def _gf2_kernel(M):
    M = (np.asarray(M) % 2).astype(np.uint8); m, n = M.shape; R, piv, r = _rref(M)
    free = [c for c in range(n) if c not in set(piv)]; K = np.zeros((len(free), n), dtype=np.uint8)
    for i, f in enumerate(free):
        K[i, f] = 1
        for j, p in enumerate(piv):
            if R[j, f]: K[i, p] = 1
    return K


# boxplus
class RowSet:
    """Edge list of a binary matrix for segment-wise boxplus.  Rows detect one error type."""
    def __init__(self, M, device=None):
        M = (np.asarray(M) % 2).astype(np.uint8); r, c = np.nonzero(M)
        self.num_rows, self.n = M.shape; self.num_edges = int(len(r)); self.weights = M.sum(1)
        self.row = torch.as_tensor(r.astype(np.int64)); self.vn = torch.as_tensor(c.astype(np.int64))
        if device is not None: self.to(device)
    def to(self, device):
        self.row = self.row.to(device); self.vn = self.vn.to(device); return self


def phi_exact(x):
    """phi(x) = log((e^x+1)/(e^x-1)) = log1p(2/expm1(x)); capped at x=80 (float32 range), +1e-15 keeps the gradient finite."""
    x = torch.clamp(x, max=80.) + 1e-15
    return torch.log1p(2. / torch.expm1(x))


def boxplus_rows(lam, rs):
    """lam [bs, n] -> row logits [bs, R]:  h_r = boxplus_{i in row r} lam_i  (sign product x phi(sum phi(|lam|)))."""
    bs = lam.shape[0]; vals = lam[:, rs.vn]                                     # [bs, E]
    neg = (vals < 0).to(lam.dtype)
    parity = torch.zeros(bs, rs.num_rows, dtype=lam.dtype, device=lam.device).index_add_(1, rs.row, neg) % 2
    sign = 1. - 2. * parity
    s = torch.zeros(bs, rs.num_rows, dtype=lam.dtype, device=lam.device).index_add_(1, rs.row, phi_exact(vals.abs()))
    return sign * phi_exact(s)


def node_layout(code):
    """(size, error_index) of one sample's node vector: [error_index syndrome nodes | N error nodes].
    BB codes (Astra bb_panq): size = 2N, error_index = N.  Codes carrying `n_checks` (e.g. SurfaceCodeAdapter) use it."""
    n_checks = getattr(code, "n_checks", code.N)
    return n_checks + code.N, n_checks


def split_error_targets(targets, code):
    """targets [bs*size] (long) -> (e_x, e_z) float [bs, N] from the error nodes (1=X, 2=Z, 3=Y)."""
    size, error_index = node_layout(code); t = targets.view(-1, size)[:, error_index:]
    e_x = ((t == 1) | (t == 3)).float(); e_z = ((t == 2) | (t == 3)).float()
    return e_x, e_z


def indicator_llrs(out, code):
    """out [bs*size, 4] logits (one GNN iteration) -> (lam_x, lam_z) [bs, N] in float32.
    lam_x = log((pI+pZ)/(pX+pY)) = LLR that the X component is absent; lam_z = log((pI+pX)/(pZ+pY))."""
    size, error_index = node_layout(code); logits = out.view(-1, size, out.shape[-1])[:, error_index:, :].float()
    logp = F.log_softmax(logits, dim=-1)
    lam_x = torch.logsumexp(logp[..., [0, 2]], dim=-1) - torch.logsumexp(logp[..., [1, 3]], dim=-1)
    lam_z = torch.logsumexp(logp[..., [0, 1]], dim=-1) - torch.logsumexp(logp[..., [2, 3]], dim=-1)
    return lam_x, lam_z


def boxplus_deg_loss(out, targets, code, rs_x, rs_z):
    """Boxplus degeneracy loss: BCE(sigma(h_r^delta), 1) with h_r^delta = boxplus_{i in r} (1-2e_i) lam_i over the rows of M_x (X part) + M_z (Z part)."""
    lam_x, lam_z = indicator_llrs(out, code); e_x, e_z = split_error_targets(targets, code)
    h_x = boxplus_rows((1. - 2. * e_x) * lam_x, rs_x); h_z = boxplus_rows((1. - 2. * e_z) * lam_z, rs_z)
    return F.binary_cross_entropy_with_logits(h_x, torch.ones_like(h_x)) + F.binary_cross_entropy_with_logits(h_z, torch.ones_like(h_z))


def sine_deg_loss(out, targets, code, Mx_t, Mz_t, form="astra"):
    """Sine surrogate on the rows of M (float matrices [R, N]).
    form='astra': Astra's ler_loss  mean_r |sin(pi/2 * sum_i M_ri |sin(pi/2 (e_i + p_i))|)|   (double sine)
    form='lp'   : Liu-Poulin        mean_r |sin(pi/2 * sum_i M_ri (e_i + p_i))|"""
    size, error_index = node_layout(code); logits = out.view(-1, size, out.shape[-1])[:, error_index:, :].float()
    p = F.softmax(logits, dim=-1); e_x, e_z = split_error_targets(targets, code)
    rx = e_x + p[..., 1] + p[..., 3]; rz = e_z + p[..., 2] + p[..., 3]
    if form == "astra":
        rx = torch.abs(torch.sin(torch.pi * rx / 2)); rz = torch.abs(torch.sin(torch.pi * rz / 2))
    elif form != "lp":
        raise ValueError(form)
    lx = torch.abs(torch.sin(torch.pi * (rx @ Mx_t.T) / 2)).mean(dim=1); lz = torch.abs(torch.sin(torch.pi * (rz @ Mz_t.T) / 2)).mean(dim=1)
    return lx.mean() + lz.mean()


class DegLoss:
    """Callable f(out, targets) -> scalar (float32), configured once per run."""
    def __init__(self, code, loss="boxplus", basis="sparse", sine_form="astra", lam=1.0, device="cpu", cache_dir=None, verbose=True):
        assert loss in ("boxplus", "sine", "none"); self.loss, self.basis, self.sine_form, self.lam, self.code = loss, basis, sine_form, float(lam), code
        self.info = {"loss": loss, "basis": basis, "sine_form": sine_form, "lam": float(lam)}
        if loss == "none": return
        Mx, Mz, info = build_deg_matrices(code, basis, cache_dir, verbose); self.info.update(info)
        self.Mx, self.Mz = Mx, Mz
        self.rs_x, self.rs_z = RowSet(Mx, device), RowSet(Mz, device)
        self.Mx_t = torch.as_tensor(Mx, dtype=torch.float32, device=device); self.Mz_t = torch.as_tensor(Mz, dtype=torch.float32, device=device)
    def to(self, device):
        if self.loss != "none": self.rs_x.to(device); self.rs_z.to(device); self.Mx_t = self.Mx_t.to(device); self.Mz_t = self.Mz_t.to(device)
        return self
    def __call__(self, out, targets):
        if self.loss == "none" or self.lam == 0.: return out.new_zeros((), dtype=torch.float32)
        if self.loss == "boxplus": return self.lam * boxplus_deg_loss(out, targets, self.code, self.rs_x, self.rs_z)
        return self.lam * sine_deg_loss(out, targets, self.code, self.Mx_t, self.Mz_t, self.sine_form)
    def tag(self):
        if self.loss == "none": return "noDeg"
        t = f"{self.loss}_{self.basis}" + (f"_{self.sine_form}" if self.loss == "sine" else "")
        return t + (f"_lam{self.lam:g}" if self.lam != 1.0 else "")
