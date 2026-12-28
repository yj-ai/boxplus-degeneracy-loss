"""Second generating set of the normalizer for NBP4 (toric [[200,2,10]]), built like the Astra 'sparse' row set:
all weight-4 checks of each type (the 99 of the original parity-check matrix plus the one dependent check) and two weight-10
logical representatives per type, found by a straight walk on the lattice. Checks the result against the original Gx/Gz
(same row space, commutation, ranks) and writes basis_HL/toric_200_2_{Gx,Gz}_HL.npy plus a text summary.
Runs on the CPU in a few seconds.   usage (from the nbp4 folder): python basis_HL/make_basis_HL.py"""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, ROOT); os.chdir(ROOT)
from nbp_orig import readAlist
from deg_loss_nbp4 import gf2_rank, stabilizer_row_mask
out = []
def say(s): print(s); out.append(s)
P = os.path.join("PCMs", "toric_200_2", "toric_200_2_")
Gx = (readAlist(P + "Gx.alist") % 2).astype(np.uint8); Gz = (readAlist(P + "Gz.alist") % 2).astype(np.uint8)
H = (readAlist(P + "H_198.alist") % 2).astype(np.uint8); n = Gx.shape[1]; Hx, Hz = H[:99], H[99:]
assert Gx.shape == (101, n) and Gz.shape == (101, n) and H.shape == (198, n) and n == 200, (Gx.shape, Gz.shape, H.shape)
mm = lambda A, B: (A.astype(int) @ B.astype(int).T) % 2
# conventions of the released files: Gx rows commute with the Z checks (Hz) and contain the X checks (Hx); Gz the other way round
say(f"released: Gx.Hz^T nonzero {mm(Gx, Hz).sum()}, Gx.Hx^T nonzero {mm(Gx, Hx).sum()}, Gz.Hx^T nonzero {mm(Gz, Hx).sum()}, Gz.Hz^T nonzero {mm(Gz, Hz).sum()}")
assert mm(Gx, Hz).sum() == 0 and mm(Gz, Hx).sum() == 0
say(f"ranks: Hx {gf2_rank(Hx)}, Hz {gf2_rank(Hz)}, Gx {gf2_rank(Gx)}, [Hx;Gx] {gf2_rank(np.vstack([Hx, Gx]))}, Gz {gf2_rank(Gz)}, [Hz;Gz] {gf2_rank(np.vstack([Hz, Gz]))}")
assert gf2_rank(np.vstack([Hx, Gx])) == gf2_rank(Gx) == 101 and gf2_rank(np.vstack([Hz, Gz])) == gf2_rank(Gz) == 101
# the dependent check of each type = sum of the 99 released ones (every edge lies in exactly two checks of each type)
Hx_full = np.vstack([Hx, Hx.sum(0) % 2]).astype(np.uint8); Hz_full = np.vstack([Hz, Hz.sum(0) % 2]).astype(np.uint8)
for name, Hf in (("Hx_full", Hx_full), ("Hz_full", Hz_full)):
    assert Hf.shape == (100, n) and set(Hf.sum(1)) == {4} and set(Hf.sum(0)) == {2} and gf2_rank(Hf) == 99, name
    say(f"{name}: 100 rows of weight 4, every edge in exactly 2 checks, rank 99")

def walk(C, D, c0, e0):
    """straight walk along the checks C: from edge e inside check c go to the edge of c that shares no check of the other type D
    with e (the opposite edge), then to the other C-check containing it; returns the closed loop as a 0/1 vector or None"""
    S, c, e = [], c0, e0
    while True:
        S.append(e); edges = np.nonzero(C[c])[0]
        nxt = [f for f in edges if f != e and not np.any(D[:, e] & D[:, f])]
        if len(nxt) != 1: return None
        cs = [d for d in np.nonzero(C[:, nxt[0]])[0] if d != c]
        if len(cs) != 1: return None
        c, e = cs[0], nxt[0]
        if e == e0: v = np.zeros(n, np.uint8); v[S] = 1; return v
        if len(S) > n: return None

def logical_reps(C, D, label):
    """two weight-d logical representatives of the type whose rows must commute with the checks C (and are not products of the checks D)"""
    reps = []; cur = D.copy(); r = gf2_rank(D)
    for c0 in range(C.shape[0]):
        for e0 in np.nonzero(C[c0])[0]:
            v = walk(C, D, c0, e0)
            if v is None or mm(v[None], C).sum() != 0: continue
            cand = np.vstack([cur, v[None]]); rc = gf2_rank(cand)
            if rc > r: reps.append(v); cur = cand; r = rc; say(f"{label}: representative {len(reps)} from check {c0} edge {e0}, weight {int(v.sum())}")
            if len(reps) == 2: return np.array(reps, np.uint8)
    raise RuntimeError(label + ": two independent logical representatives not found")
Lx = logical_reps(Hz_full, Hx_full, "X-type (for Gx)"); Lz = logical_reps(Hx_full, Hz_full, "Z-type (for Gz)")
assert set(Lx.sum(1)) == {10} and set(Lz.sum(1)) == {10}
say(f"logical pairing Lx.Lz^T mod 2 =\n{mm(Lx, Lz)}  (rank {gf2_rank(mm(Lx, Lz).astype(np.uint8))}: the two classes of each type are paired)")
Gx_HL = np.vstack([Hx_full, Lx]).astype(np.uint8); Gz_HL = np.vstack([Hz_full, Lz]).astype(np.uint8)
for name, Gn, Go, Hother, Hsame in (("Gx_HL", Gx_HL, Gx, Hz, Hx), ("Gz_HL", Gz_HL, Gz, Hx, Hz)):
    assert mm(Gn, Hother).sum() == 0
    rn, ro, rb = gf2_rank(Gn), gf2_rank(Go), gf2_rank(np.vstack([Gn, Go]))
    assert rn == ro == rb == 101, (rn, ro, rb)
    common = sum(any((g == o).all() for o in Go) for g in Gn)
    wo = np.sort(Go.sum(1)); stab_o = int(stabilizer_row_mask(Go, Hsame).sum())
    say(f"{name}: {Gn.shape[0]} rows, rank {rn}; same row space as the released {Go.shape[0]} rows (rank of the union {rb}); commutes with the other-type checks; "
        f"weights {{4: {int((Gn.sum(1) == 4).sum())}, 10: {int((Gn.sum(1) == 10).sum())}}}, ones {int(Gn.sum())}; rows shared with the released set {common}")
    say(f"  released {name[:2]}: weights min {wo.min()} median {np.median(wo):.0f} max {wo.max()}, ones {int(Go.sum())}, pure stabilizer rows {stab_o} (rank {gf2_rank(Go[stabilizer_row_mask(Go, Hsame)])}), rows with a logical component {Go.shape[0] - stab_o}")
np.save(os.path.join(HERE, "toric_200_2_Gx_HL.npy"), Gx_HL); np.save(os.path.join(HERE, "toric_200_2_Gz_HL.npy"), Gz_HL)
with open(os.path.join(HERE, "toric_200_2_HL_check.txt"), "w") as f: f.write("\n".join(out) + "\n")
say("written: basis_HL/toric_200_2_Gx_HL.npy, toric_200_2_Gz_HL.npy, toric_200_2_HL_check.txt")
