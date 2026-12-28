"""One training step of the loop of Astra's bb_panq.py (with Astra's ler_loss) against the loop of bb_panq_deg.py with --loss sine
--basis dense --sine_form astra, on the same weights and batch: losses and updated parameters must coincide.  CPU:  python tests/test_step_equivalence.py"""
import os, sys, copy, numpy as np, torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bb_panq_functions import GNNDecoder, collate, surface_code_edges, generate_syndrome_error_volume, adapt_trainset, ler_loss, bb_code
from deg_loss import DegLoss
torch.manual_seed(0); np.random.seed(0); device = torch.device("cpu")
code = bb_code(6); n_node_inputs = 4; size = 2 * code.N; error_index = code.N
def make_gnn():
    torch.manual_seed(1)
    g = GNNDecoder(dist=6, n_node_inputs=4, n_node_outputs=4, n_iters=5, n_node_features=50, n_edge_features=50, msg_net_size=128, msg_net_dropout_p=0.0, gru_dropout_p=0.0)
    return g.to(device)
GNNDecoder.dist = 6; src, tgt = surface_code_edges(code); GNNDecoder.surface_code_edges = (torch.LongTensor(src), torch.LongTensor(tgt))
GNNDecoder.hxperp = torch.FloatTensor(code.hx_perp); GNNDecoder.hzperp = torch.FloatTensor(code.hz_perp); GNNDecoder.device = device
trainset = adapt_trainset(generate_syndrome_error_volume(code, [0.34, 0.32, 0.34], p=0.15, batch_size=32), code, num_classes=4)
batch = next(iter(DataLoader(trainset, batch_size=32, collate_fn=collate, shuffle=False)))
inputs, targets, src_ids, dst_ids = batch
criterion = nn.CrossEntropyLoss()

def step_original(gnn):   # bb_panq.py loop body (no AMP on CPU)
    optimizer = optim.AdamW(gnn.parameters(), lr=1e-4, weight_decay=1e-4); gnn.train()
    outputs = gnn(inputs, src_ids, dst_ids); loss = 0
    for j, out in enumerate(outputs):
        eloss = criterion(out.view(-1, size, n_node_inputs)[:, error_index:].reshape(-1, n_node_inputs), targets.view(-1, size)[:, error_index:].flatten())
        sloss = criterion(out.view(-1, size, n_node_inputs)[:, :error_index].reshape(-1, n_node_inputs), targets.view(-1, size)[:, :error_index].flatten())
        loss += ler_loss(out, targets, code) + sloss + eloss
    loss /= outputs.shape[0]; loss.backward(); optimizer.step(); optimizer.zero_grad(); return float(loss)

def step_deg(gnn, deg):    # bb_panq_deg.py loop body
    optimizer = optim.AdamW(gnn.parameters(), lr=1e-4, weight_decay=1e-4); gnn.train()
    outputs = gnn(inputs, src_ids, dst_ids); loss = 0.
    for out in outputs:
        eloss = criterion(out.view(-1, size, n_node_inputs)[:, error_index:].reshape(-1, n_node_inputs), targets.view(-1, size)[:, error_index:].flatten())
        sloss = criterion(out.view(-1, size, n_node_inputs)[:, :error_index].reshape(-1, n_node_inputs), targets.view(-1, size)[:, :error_index].flatten())
        loss = loss + deg(out, targets) + sloss + eloss
    loss = loss / outputs.shape[0]; loss.backward(); optimizer.step(); optimizer.zero_grad(); return float(loss)

g1, g2 = make_gnn(), make_gnn()
assert all(torch.equal(a, b) for a, b in zip(g1.state_dict().values(), g2.state_dict().values()))
l1 = step_original(g1); l2 = step_deg(g2, DegLoss(code, "sine", "dense", "astra", verbose=False))
dp = max(float((a - b).abs().max()) for a, b in zip(g1.state_dict().values(), g2.state_dict().values()))
print(f"loss original {l1:.6f} | deg-script (sine/dense/astra) {l2:.6f} | max |param diff| after one step {dp:.2e}")
assert abs(l1 - l2) < 1e-5 and dp < 1e-6
g3 = make_gnn(); l3 = step_deg(g3, DegLoss(code, "boxplus", "sparse", verbose=False)); print(f"boxplus/sparse step loss {l3:.6f} (differs by construction)")
print("STEP EQUIVALENCE OK")
