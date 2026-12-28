"""CPU checks of deg_loss.py on the rotated planar surface code:  python tests/test_deg_loss_surface.py"""
import os, sys, numpy as np, torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from panqec.codes import surface_2d
from panqec.error_models import PauliErrorModel
from panq_functions import GNNDecoder, collate, surface_code_edges, generate_syndrome_error_volume, adapt_trainset, ler_loss
from deg_loss import DegLoss, SurfaceCodeAdapter, build_deg_matrices, gf2_rank, indicator_llrs, node_layout
torch.manual_seed(0); np.random.seed(0)
d = 5; pq = surface_2d.RotatedPlanar2DCode(d); code = SurfaceCodeAdapter(pq)
size, error_index = node_layout(code); assert (size, error_index) == (2 * d * d - 1, d * d - 1)
print(code.name, "N", code.N, "K", code.K, "checks", code.n_checks, "hx_perp", code.hx_perp.shape, "lz wt", code.lz.sum(1), "lx wt", code.lx.sum(1))
Mx, Mz, info = build_deg_matrices(code, "sparse"); print("sparse rows", Mx.shape, Mz.shape, "Lz/Lx weights", info["Lz_weights"], info["Lx_weights"])
assert gf2_rank(Mx) == gf2_rank(code.hx_perp) and gf2_rank(Mz) == gf2_rank(code.hz_perp)
Mxd, Mzd, _ = build_deg_matrices(code, "dense"); print("dense rows", Mxd.shape, "row wt", Mxd.sum(1).min(), Mxd.sum(1).max())
N = code.N
def logits_from_estimate(ex, ez, conf=12.):
    bs = ex.shape[0]; cls = (ex + 2 * ez).astype(int); lg = np.full((bs, size, 4), 0., np.float32); lg[:, error_index:, :] = -conf / 2
    for b in range(bs): lg[b, error_index + np.arange(N), cls[b]] = conf / 2
    return torch.tensor(lg.reshape(-1, 4), requires_grad=True)
bs = 4; rng = np.random.default_rng(0)
ex = (rng.random((bs, N)) < 0.05).astype(np.uint8); ez = (rng.random((bs, N)) < 0.05).astype(np.uint8)
targets = torch.cat([torch.zeros(bs, error_index, dtype=torch.long), torch.tensor((ex + 2 * ez).astype(np.int64))], 1).reshape(-1)
hx = code.hx; Lx = code.lx
cases = {"exact": (ex, ez), "plus X-stabilizer": ((ex + hx[0]) % 2, ez), "plus X-logical": ((ex + Lx[0]) % 2, ez), "one qubit wrong": (ex ^ np.eye(N, dtype=np.uint8)[0][None, :], ez)}
for basis in ("sparse", "dense"):
    for loss, form in (("boxplus", "astra"), ("sine", "astra"), ("sine", "lp")):
        dl = DegLoss(code, loss=loss, basis=basis, sine_form=form, verbose=False); vals = {}
        for name, (a, b) in cases.items():
            out = logits_from_estimate(a, b); v = dl(out, targets); v.backward(); vals[name] = (float(v), float(out.grad.abs().max()))
        print(f"{basis:6s} {loss}{'/'+form if loss=='sine' else ''}: " + " | ".join(f"{k}: {v[0]:.3f}" for k, v in vals.items()))
        assert vals["exact"][0] < 1e-3 and vals["plus X-stabilizer"][0] < 1e-3 and vals["plus X-logical"][0] > 0.02, (basis, loss, vals)
# Astra's surface ler_loss equals the sine loss on the dense rows (same nullspace basis)
GNNDecoder.hxperp = torch.FloatTensor(code.hx_perp); GNNDecoder.hzperp = torch.FloatTensor(code.hz_perp)
out = torch.randn(bs * size, 4) * 3
ref = ler_loss(out, targets, pq); ours = DegLoss(code, "sine", "dense", "astra", verbose=False)(out, targets)
print("Astra surface ler_loss vs ours:", float(ref), float(ours)); assert abs(float(ref) - float(ours)) < 1e-5
# one training step equivalence with gnn_train.py's loop (d=3 for speed, small net)
d3 = 3; pq3 = surface_2d.RotatedPlanar2DCode(d3); c3 = SurfaceCodeAdapter(pq3); size3, ei3 = node_layout(c3)
def make_gnn():
    torch.manual_seed(1); return GNNDecoder(dist=d3, n_node_inputs=4, n_node_outputs=4, n_iters=4, n_node_features=32, n_edge_features=32, msg_net_size=64, msg_net_dropout_p=0.0, gru_dropout_p=0.0)
GNNDecoder.dist = d3; src, tgt = surface_code_edges(pq3); GNNDecoder.surface_code_edges = (torch.LongTensor(src), torch.LongTensor(tgt))
GNNDecoder.hxperp = torch.FloatTensor(c3.hx_perp); GNNDecoder.hzperp = torch.FloatTensor(c3.hz_perp); GNNDecoder.device = torch.device("cpu")
em = PauliErrorModel(0.34, 0.32, 0.34)
batch = next(iter(DataLoader(adapt_trainset(generate_syndrome_error_volume(pq3, em, p=0.15, batch_size=16), pq3, num_classes=4), batch_size=16, collate_fn=collate, shuffle=False)))
inputs, targets3, src_ids, dst_ids = batch; criterion = nn.CrossEntropyLoss()
def step(gnn, degfn):
    opt = optim.AdamW(gnn.parameters(), lr=1e-4, weight_decay=1e-4); gnn.train(); outputs = gnn(inputs, src_ids, dst_ids); loss = 0.
    for out in outputs:
        eloss = criterion(out.view(-1, size3, 4)[:, ei3:].reshape(-1, 4), targets3.view(-1, size3)[:, ei3:].flatten())
        sloss = criterion(out.view(-1, size3, 4)[:, :ei3].reshape(-1, 4), targets3.view(-1, size3)[:, :ei3].flatten())
        loss = loss + degfn(out, targets3) + sloss + eloss
    loss = loss / outputs.shape[0]; loss.backward(); opt.step(); opt.zero_grad(); return float(loss)
g1, g2 = make_gnn(), make_gnn()
l1 = step(g1, lambda o, t: ler_loss(o, t, pq3)); l2 = step(g2, DegLoss(c3, "sine", "dense", "astra", verbose=False))
dp = max(float((a - b).abs().max()) for a, b in zip(g1.state_dict().values(), g2.state_dict().values()))
print(f"one-step: original {l1:.6f} vs deg-script sine/dense {l2:.6f}, max param diff {dp:.1e}"); assert abs(l1 - l2) < 1e-5 and dp < 1e-6
print("SURFACE ALL OK")
