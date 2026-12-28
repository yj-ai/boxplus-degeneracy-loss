"""Astra training on the rotated planar surface code with a selectable degeneracy term (boxplus / sine / none).
The model, the two cross-entropy terms, AMP, AdamW, the step schedule (x 0.1 every 1e7 patterns) and the rate distribution
p ~ U(0, p_max) are those of Astra's gnn_train.py. Differences:
 1. --max_samples: training budget in patterns. Astra's loop runs up to 1e8 patterns; its step schedule has reduced the learning
    rate to 1e-6 after 2e7 patterns (default here). Both losses always use the same budget.
 2. Seeded data: the training set of epoch e is drawn from default_rng([seed, e]) and the validation set from a fixed seed, so the
    two losses of a seed share the initialization, the training samples and the validation set.
 3. Seconds per epoch (training, evaluation) and peak GPU memory are logged.
 4. --resume continues from <tag>_state.pt (written after every epoch).

  CUDA_VISIBLE_DEVICES=0 python gnn_train_surf.py --d 7 --n_iters 45 --len_train_set 400000 --batch_size 64 --loss boxplus --basis dense --seed 0
run_surface.sh runs both losses with the settings of the paper.
"""
import argparse, os, json, time
import numpy as np
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader

ap = argparse.ArgumentParser()
ap.add_argument("--d", type=int, default=7)
ap.add_argument("--error_model", default="DP", choices=["DP", "X", "Z", "XZ"])
ap.add_argument("--loss", default="boxplus", choices=["boxplus", "sine", "none"]); ap.add_argument("--basis", default="sparse", choices=["sparse", "dense"])
ap.add_argument("--sine_form", default="astra", choices=["astra", "lp"]); ap.add_argument("--lam_deg", type=float, default=1.0)
ap.add_argument("--no_ce_error", action="store_true", help="drop the exact-error CE (CE(syndrome) + degeneracy term only)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--n_iters", type=int, default=100); ap.add_argument("--n_node_features", type=int, default=500); ap.add_argument("--n_edge_features", type=int, default=500)
ap.add_argument("--msg_net_size", type=int, default=512); ap.add_argument("--dropout", type=float, default=0.05)
ap.add_argument("--len_train_set", type=int, default=500000); ap.add_argument("--len_test_set", type=int, default=10000)
ap.add_argument("--max_train_err_rate", type=float, default=0.15); ap.add_argument("--test_err_rate", type=float, default=0.05)
ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--weight_decay", type=float, default=1e-4); ap.add_argument("--batch_size", type=int, default=256)
ap.add_argument("--max_samples", type=int, default=2 * 10**7, help="training budget in patterns (released loop: 1e8)")
ap.add_argument("--resume", action="store_true", help="continue from <tag>_state.pt if it exists"); ap.add_argument("--test_seed", type=int, default=20261217)
ap.add_argument("--time_budget_h", type=float, default=0.); ap.add_argument("--lr_step_samples", type=int, default=10**7)
ap.add_argument("--out_dir", default="trained_models_surface"); ap.add_argument("--tag", default=""); ap.add_argument("--cpu", action="store_true")
args = ap.parse_args()


from panqec.codes import surface_2d
from panqec.error_models import PauliErrorModel
from panq_functions import GNNDecoder, collate, fraction_of_solved_puzzles, compute_accuracy, logical_error_rate, \
    surface_code_edges, adapt_trainset, save_model
from deg_loss import DegLoss, SurfaceCodeAdapter

torch.manual_seed(args.seed); np.random.seed(args.seed)
if torch.cuda.is_available() and not args.cpu:
    device = torch.device("cuda:0"); use_amp = True; amp_dtype = torch.float16
else:
    device = torch.device("cpu"); use_amp = False; amp_dtype = torch.bfloat16
error_model = {"X": PauliErrorModel(1, 0.0, 0), "Z": PauliErrorModel(0, 0.0, 1), "XZ": PauliErrorModel(0.5, 0.0, 0.5), "DP": PauliErrorModel(0.34, 0.32, 0.34)}[args.error_model]
n_node_inputs = n_node_outputs = 4

code = surface_2d.RotatedPlanar2DCode(args.d)
gnn = GNNDecoder(dist=args.d, n_node_inputs=n_node_inputs, n_node_outputs=n_node_outputs, n_iters=args.n_iters,
                 n_node_features=args.n_node_features, n_edge_features=args.n_edge_features,
                 msg_net_size=args.msg_net_size, msg_net_dropout_p=args.dropout, gru_dropout_p=args.dropout).to(device)
src, tgt = surface_code_edges(code)
GNNDecoder.surface_code_edges = (torch.LongTensor(src), torch.LongTensor(tgt))
adapter = SurfaceCodeAdapter(code)
GNNDecoder.hxperp = torch.FloatTensor(adapter.hx_perp).to(device)   # same kernel basis as gnn_train.py (used by compute_accuracy's test loss)
GNNDecoder.hzperp = torch.FloatTensor(adapter.hz_perp).to(device)
GNNDecoder.device = device
deg = DegLoss(adapter, loss=args.loss, basis=args.basis, sine_form=args.sine_form, lam=args.lam_deg, device=device)

tag = args.tag or f"{adapter.name}_{args.error_model}_{deg.tag()}{'_noCEerr' if args.no_ce_error else ''}_seed{args.seed}_it{args.n_iters}_p{args.max_train_err_rate}_n{args.len_train_set}"
os.makedirs(args.out_dir, exist_ok=True)
print("tag:", tag); print("device:", device, "amp:", use_amp); print("deg loss:", json.dumps(deg.info)[:400]); print("params:", sum(p.numel() for p in gnn.parameters()))

def gen_volume(p, batch_size, for_training, rng):
    """generate_syndrome_error_volume of panq_functions.py with a seeded generator for the errors (the released function draws them from
    a fresh unseeded generator). As released, the per-sample rates of a training set are p * U(0, 1) from default_rng(1)."""
    d = code.d; error = np.zeros((batch_size, 2 * d ** 2), dtype='uint8'); rate_rng = np.random.default_rng(1)
    for i in range(batch_size):
        error[i] = error_model.generate(code, p * rate_rng.random() if for_training else p, rng=rng)
    syndrome = code.measure_syndrome(error).T
    errorxz = (error[:, :d ** 2] + 2 * error[:, d ** 2:])
    syndromexz = np.append(syndrome[:, :(d ** 2 - 1) // 2], 2 * syndrome[:, (d ** 2 - 1) // 2:], axis=1)
    return np.append(syndromexz, errorxz, axis=1)

testset = adapt_trainset(gen_volume(args.test_err_rate, args.len_test_set, False, np.random.default_rng(args.test_seed)),
                         code, num_classes=n_node_inputs, for_training=False)
testloader = DataLoader(testset, batch_size=512, collate_fn=collate, shuffle=False)

epochs = max(1, args.max_samples // args.len_train_set)
optimizer = optim.AdamW(gnn.parameters(), lr=args.lr, weight_decay=args.weight_decay)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=max(1, args.lr_step_samples // args.len_train_set), gamma=0.1)
scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
criterion = nn.CrossEntropyLoss()
size, error_index = 2 * args.d ** 2 - 1, args.d ** 2 - 1
assert (size, error_index) == (adapter.n_checks + adapter.N, adapter.n_checks)
log = {"args": vars(args), "deg": deg.info, "epochs": []}
best_tot = float("inf"); start = 0; t_prev = 0.
state_path = os.path.join(args.out_dir, tag + "_state.pt")
if args.resume and os.path.isfile(state_path):
    st = torch.load(state_path, map_location=device, weights_only=False)
    gnn.load_state_dict(st["model"]); optimizer.load_state_dict(st["opt"]); scheduler.load_state_dict(st["sched"]); scaler.load_state_dict(st["scaler"])
    log = st["log"]; best_tot = st["best_tot"]; start = st["epoch"] + 1; t_prev = log["epochs"][-1]["time_s"] if log["epochs"] else 0.
    torch.set_rng_state(st["rng_cpu"])
    if st.get("rng_cuda") is not None and device.type == "cuda": torch.cuda.set_rng_state_all(st["rng_cuda"])
    print(f"resumed after epoch {st['epoch']} from {state_path}")
print(f"budget: {epochs} epochs of {args.len_train_set} patterns; lr x 0.1 every {max(1, args.lr_step_samples // args.len_train_set)} epochs")
t0 = time.time()
print("epoch, lr, frac_solved, LER_logical, flagged, LER_total, unflagged, test_loss, train_loss, deg_loss, time[s], train[s], eval[s], mem[GB]")
for epoch in range(start, epochs):
    gnn.train(); te = time.time()
    if device.type == "cuda": torch.cuda.reset_peak_memory_stats()
    trainset = adapt_trainset(gen_volume(args.max_train_err_rate, args.len_train_set, True, np.random.default_rng([args.seed, epoch])), code, num_classes=n_node_inputs)
    trainloader = DataLoader(trainset, batch_size=args.batch_size, collate_fn=collate, shuffle=False)
    ep_loss, ep_deg = [], []
    for inputs, targets, src_ids, dst_ids in trainloader:
        inputs, targets, src_ids, dst_ids = inputs.to(device), targets.to(device), src_ids.to(device), dst_ids.to(device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            outputs = gnn(inputs, src_ids, dst_ids)
            loss = 0.; dsum = 0.
            for out in outputs:
                eloss = criterion(out.view(-1, size, n_node_inputs)[:, error_index:].reshape(-1, n_node_inputs), targets.view(-1, size)[:, error_index:].flatten())
                sloss = criterion(out.view(-1, size, n_node_inputs)[:, :error_index].reshape(-1, n_node_inputs), targets.view(-1, size)[:, :error_index].flatten())
                dl = deg(out, targets)
                loss = loss + dl + sloss + (0. if args.no_ce_error else eloss); dsum = dsum + dl.detach()
            loss = loss / outputs.shape[0]
        if use_amp:
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update(); optimizer.zero_grad()
        else:
            loss.backward(); optimizer.step(); optimizer.zero_grad()
        ep_loss.append(loss.detach()); ep_deg.append(dsum / outputs.shape[0])
    train_s = time.time() - te; te = time.time()
    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        frac = fraction_of_solved_puzzles(gnn, testloader, code)
        test_loss = compute_accuracy(gnn, testloader, code)
        lerx, lerz, ler_tot = logical_error_rate(gnn, testloader, code)
    scheduler.step()
    rec = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"], "frac_solved": float(frac), "ler_logical": float(lerx), "flagged": float(lerz),
           "ler_total": float(ler_tot), "unflagged": float(ler_tot - lerz), "test_loss": float(test_loss),
           "train_loss": float(torch.stack(ep_loss).mean()), "deg_loss": float(torch.stack([torch.as_tensor(x, dtype=torch.float32) for x in ep_deg]).mean()), "time_s": t_prev + time.time() - t0,
           "train_s": train_s, "eval_s": time.time() - te, "gpu_mem_gb": torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.}
    log["epochs"].append(rec)
    print(f"{epoch}, {rec['lr']:.1e}, {frac:.4f}, {lerx:.4f}, {lerz:.4f}, {ler_tot:.4f}, {rec['unflagged']:.4f}, {test_loss:.4f}, {rec['train_loss']:.4f}, {rec['deg_loss']:.4f}, {rec['time_s']:.0f}, {rec['train_s']:.0f}, {rec['eval_s']:.0f}, {rec['gpu_mem_gb']:.1f}", flush=True)
    if ler_tot < best_tot:
        best_tot = ler_tot; save_model(gnn, os.path.join(args.out_dir, tag + "_best.pth"), confirm=False); log["best"] = rec
    with open(os.path.join(args.out_dir, tag + "_log.json"), "w") as f: json.dump(log, f, indent=1)
    np.save(os.path.join(args.out_dir, tag + "_lers.npy"), np.array([[r["epoch"], r["ler_logical"], r["flagged"], r["ler_total"], r["unflagged"], r["test_loss"], r["train_loss"]] for r in log["epochs"]]))
    torch.save({"model": gnn.state_dict(), "opt": optimizer.state_dict(), "sched": scheduler.state_dict(), "scaler": scaler.state_dict(), "log": log, "best_tot": best_tot, "epoch": epoch,
                "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None}, state_path + ".tmp"); os.replace(state_path + ".tmp", state_path)
    if args.time_budget_h and (time.time() - t0) > 3600 * args.time_budget_h:
        print("time budget reached"); break
save_model(gnn, os.path.join(args.out_dir, tag + "_last.pth"), confirm=False)
if len(log["epochs"]) >= epochs:
    log["done"] = True
    with open(os.path.join(args.out_dir, tag + "_log.json"), "w") as f: json.dump(log, f, indent=1)
print("done; best total LER on test set:", best_tot)
