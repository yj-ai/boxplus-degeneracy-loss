"""Astra training on bivariate bicycle codes with a selectable degeneracy term (boxplus / sine / none) and row set (dense / sparse).
The model, the data generation, the CE(syndrome) + CE(error) terms, AMP, the optimiser and the schedule are those of Astra's bb_panq.py.

  CUDA_VISIBLE_DEVICES=0 python bb_panq_deg.py --d 12 --loss boxplus --basis dense --seed 0
  CUDA_VISIBLE_DEVICES=0 python bb_panq_deg.py --d 12 --loss sine --basis dense --seed 0      # Astra's objective
Outputs in --out_dir: <tag>_best.pth (lowest total LER on the validation set), <tag>_last.pth, <tag>_log.json (per-epoch metrics), <tag>_lers.npy.
Optional: --grad_log_every N -> <tag>_grad.jsonl (one record of gradient statistics per line), --save_epochs -> <tag>_ep<N>.pth snapshots,
--resume -> <tag>_state.pt after every epoch and continuation from it.
"""
import argparse, os, json, time
import numpy as np
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader

ap = argparse.ArgumentParser()
ap.add_argument("--d", type=int, default=12, help="BB code: 6=[[72,12,6]], 12=[[144,12,12]], 18=[[288,12,18]]")
ap.add_argument("--loss", default="boxplus", choices=["boxplus", "sine", "none"], help="degeneracy term")
ap.add_argument("--basis", default="sparse", choices=["sparse", "dense"], help="rows of the degeneracy term: dense = Gaussian-elimination kernel basis (Astra), sparse = stabilizer generators and low-weight logical representatives")
ap.add_argument("--sine_form", default="astra", choices=["astra", "lp"], help="sine variant: Astra's double sine or Liu-Poulin")
ap.add_argument("--lam_deg", type=float, default=1.0, help="weight of the degeneracy term (Astra: 1)")
ap.add_argument("--no_ce_error", action="store_true", help="drop the cross-entropy on the error (keeps CE(syndrome) + degeneracy term)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--n_iters", type=int, default=30); ap.add_argument("--n_node_features", type=int, default=50); ap.add_argument("--n_edge_features", type=int, default=50)
ap.add_argument("--msg_net_size", type=int, default=128); ap.add_argument("--dropout", type=float, default=0.05)
ap.add_argument("--len_train_set", type=int, default=20000); ap.add_argument("--len_test_set", type=int, default=1000)
ap.add_argument("--max_train_err_rate", type=float, default=0.18); ap.add_argument("--test_err_rate", type=float, default=0.08)
ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--weight_decay", type=float, default=1e-4); ap.add_argument("--batch_size", type=int, default=64)
ap.add_argument("--epochs", type=int, default=1000, help="max epochs (each epoch = len_train_set fresh samples)")
ap.add_argument("--time_budget_h", type=float, default=0., help="stop after this many hours (0 = no limit)")
ap.add_argument("--lr_step_samples", type=int, default=10**7, help="StepLR every this many samples (Astra: 1e7)")
ap.add_argument("--out_dir", default="trained_models_deg_shuff"); ap.add_argument("--tag", default="")
ap.add_argument("--cpu", action="store_true")
ap.add_argument("--grad_log_every", type=int, default=0, help="every N optimizer steps also record gradient statistics of both degeneracy losses (sine and boxplus, same rows) at the current weights (grad_stats_deg.py; eval-mode fp32 pass on the same batch, no RNG use, weights untouched); 0 = off")
ap.add_argument("--grad_log_tau", type=float, default=4.0, help="|LLR| threshold defining a confident qubit for the gradient statistics")
ap.add_argument("--grad_log_blocks", type=int, default=32, help="blocks of the batch used for the gradient statistics (bounds the float32 graph memory)")
ap.add_argument("--grad_log_basis", default="", choices=["", "sparse", "dense"], help="rows on which the gradient statistics are measured (default: --basis; set it for --loss none)")
ap.add_argument("--save_epochs", default="", help="comma list N1,N2,...: also save <tag>_ep<N>.pth after N completed epochs (0 = initial weights), for statistics along training")
ap.add_argument("--resume", action="store_true", help="write <tag>_state.pt after every epoch and continue from it when it exists (same settings; --epochs may be raised to extend a finished run)")
args = ap.parse_args()


from bb_panq_functions import GNNDecoder, collate, fraction_of_solved_puzzles, compute_accuracy, logical_error_rate, \
    surface_code_edges, generate_syndrome_error_volume, adapt_trainset, bb_code, save_model
from deg_loss import DegLoss

torch.manual_seed(args.seed); np.random.seed(args.seed)
if torch.cuda.is_available() and not args.cpu:
    device = torch.device("cuda:0"); use_amp = True
else:
    device = torch.device("cpu"); use_amp = False
error_model = [0.34, 0.32, 0.34]   # depolarizing (Astra "DP")
n_node_inputs = n_node_outputs = 4

code = bb_code(args.d)
gnn = GNNDecoder(dist=args.d, n_node_inputs=n_node_inputs, n_node_outputs=n_node_outputs, n_iters=args.n_iters,
                 n_node_features=args.n_node_features, n_edge_features=args.n_edge_features,
                 msg_net_size=args.msg_net_size, msg_net_dropout_p=args.dropout, gru_dropout_p=args.dropout).to(device)
src, tgt = surface_code_edges(code)
GNNDecoder.surface_code_edges = (torch.LongTensor(src), torch.LongTensor(tgt))
GNNDecoder.hxperp = torch.FloatTensor(code.hx_perp).to(device)   # used by collate()/compute_accuracy() (shapes, Astra's test loss)
GNNDecoder.hzperp = torch.FloatTensor(code.hz_perp).to(device)
GNNDecoder.device = device
deg = DegLoss(code, loss=args.loss, basis=args.basis, sine_form=args.sine_form, lam=args.lam_deg, device=device)
gs = None
if args.grad_log_every > 0:
    from grad_stats_deg import GradStats
    gs = GradStats(code, basis=args.grad_log_basis or args.basis, device=device, tau=args.grad_log_tau)

tag = args.tag or f"{code.name}_d{args.d}_{deg.tag()}{'_noCEerr' if args.no_ce_error else ''}_seed{args.seed}_it{args.n_iters}_p{args.max_train_err_rate}_n{args.len_train_set}"
os.makedirs(args.out_dir, exist_ok=True)
print("tag:", tag); print("device:", device, "amp:", use_amp); print("deg loss:", json.dumps(deg.info)[:400])
print("params:", sum(p.numel() for p in gnn.parameters()))

testset = adapt_trainset(generate_syndrome_error_volume(code, error_model=error_model, p=args.test_err_rate, batch_size=args.len_test_set, for_training=False),
                         code, num_classes=n_node_inputs, for_training=False)
testloader = DataLoader(testset, batch_size=512, collate_fn=collate, shuffle=False)

epochs = 10**8 // args.len_train_set
optimizer = optim.AdamW(gnn.parameters(), lr=args.lr, weight_decay=args.weight_decay)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=max(1, args.lr_step_samples // args.len_train_set), gamma=0.1)
scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
criterion = nn.CrossEntropyLoss()
size, error_index = 2 * code.N, code.N
log = {"args": vars(args), "deg": deg.info, "epochs": []}
grad_path = os.path.join(args.out_dir, tag + "_grad.jsonl"); state_path = os.path.join(args.out_dir, tag + "_state.pt")
save_epochs = {int(x) for x in args.save_epochs.split(",") if x.strip() != ""}
step = 0; start_epoch = 0; best_state = None; grad_s = 0.; test_sum = None
best_tot = float("inf"); t0 = time.time(); t_run = t0
if args.resume:
    import hashlib
    test_sum = hashlib.sha1(torch.stack([t for _, t in testset]).numpy().tobytes()).hexdigest()      # the validation set is regenerated from the seed; must match on resume
if args.resume and os.path.exists(state_path):
    st = torch.load(state_path, map_location="cpu", weights_only=False)
    free = {"epochs", "time_budget_h", "resume", "save_epochs", "grad_log_every", "grad_log_blocks", "grad_log_basis", "grad_log_tau", "out_dir", "tag", "cpu"}
    diff = {k: (st["log"]["args"].get(k), v) for k, v in vars(args).items() if k not in free and st["log"]["args"].get(k) != v}
    assert not diff, f"--resume: settings differ from the stored run (stored, now): {diff}"
    assert st["test_sum"] == test_sum, "--resume: the regenerated validation set differs from the one of the stored run"
    gnn.load_state_dict(st["model"]); optimizer.load_state_dict(st["optimizer"]); scheduler.load_state_dict(st["scheduler"]); scaler.load_state_dict(st["scaler"])
    log, best_tot, best_state, step, start_epoch, grad_s = st["log"], st["best_tot"], st["best_state"], st["step"], st["epoch"] + 1, st["grad_s"]
    if best_state is not None: torch.save(best_state, os.path.join(args.out_dir, tag + "_best.pth"))
    if gs is not None:                                                # drop the records of an interrupted epoch
        keep = []
        if os.path.exists(grad_path):
            for line in open(grad_path):
                try:
                    if json.loads(line)["epoch"] < start_epoch: keep.append(line if line.endswith("\n") else line + "\n")
                except (json.JSONDecodeError, KeyError): pass
        with open(grad_path + ".tmp", "w") as f: f.writelines(keep)
        os.replace(grad_path + ".tmp", grad_path)
    t_run = time.time(); t0 = t_run - (log["epochs"][-1]["time_s"] if log["epochs"] else 0.)
    log.setdefault("resumed", []).append({"from_epoch": start_epoch, "epochs": args.epochs})
    np.random.set_state(st["np_rng"]); torch.set_rng_state(st["torch_rng"])       # last: continue the random streams exactly where the stored epoch ended
    if device.type == "cuda" and st["cuda_rng"] is not None: torch.cuda.set_rng_state(st["cuda_rng"], device)
    print(f"[resume] {state_path}: continuing at epoch {start_epoch} (step {step}, best total LER so far {best_tot})"); del st
else:
    if gs is not None: open(grad_path, "w").close()
    if 0 in save_epochs: save_model(gnn, os.path.join(args.out_dir, tag + "_ep0.pth"), confirm=False)
if gs is not None: log["grad_file"] = os.path.basename(grad_path); log["grad_info"] = gs.info
print("epoch, lr, frac_solved, LER_logical, flagged, LER_total, unflagged, test_loss, train_loss, deg_loss, time[s]")
for epoch in range(start_epoch, args.epochs):
    gnn.train()
    trainset = adapt_trainset(generate_syndrome_error_volume(code, error_model, p=args.max_train_err_rate, batch_size=args.len_train_set), code, num_classes=n_node_inputs)
    trainloader = DataLoader(trainset, batch_size=args.batch_size, collate_fn=collate, shuffle=False)
    ep_loss, ep_deg = [], []
    for inputs, targets, src_ids, dst_ids in trainloader:
        inputs, targets, src_ids, dst_ids = inputs.to(device), targets.to(device), src_ids.to(device), dst_ids.to(device)
        if gs is not None and step % args.grad_log_every == 0:
            tg = time.time()
            rec_g = gs.measure(gnn, inputs, targets, src_ids, dst_ids, max_blocks=args.grad_log_blocks); rec_g.update(epoch=epoch, step=step)
            with open(grad_path, "a") as f: f.write(json.dumps(rec_g) + "\n")
            grad_s += time.time() - tg
        step += 1
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            outputs = gnn(inputs, src_ids, dst_ids)                        # [n_iters, bs*size, 4]
            loss = 0.; dsum = 0.
            for out in outputs:
                eloss = criterion(out.view(-1, size, n_node_inputs)[:, error_index:].reshape(-1, n_node_inputs), targets.view(-1, size)[:, error_index:].flatten())
                sloss = criterion(out.view(-1, size, n_node_inputs)[:, :error_index].reshape(-1, n_node_inputs), targets.view(-1, size)[:, :error_index].flatten())
                dl = deg(out, targets)                                         # float32 inside autocast
                loss = loss + dl + sloss + (0. if args.no_ce_error else eloss); dsum = dsum + dl.detach()
            loss = loss / outputs.shape[0]
        if use_amp:
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update(); optimizer.zero_grad()
        else:
            loss.backward(); optimizer.step(); optimizer.zero_grad()
        ep_loss.append(loss.detach()); ep_deg.append(dsum / outputs.shape[0])            # no per-step GPU sync (as in bb_panq.py)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        frac = fraction_of_solved_puzzles(gnn, testloader, code)
        test_loss = compute_accuracy(gnn, testloader, code)
        lerx, lerz, ler_tot = logical_error_rate(gnn, testloader, code)   # lerx: logical-operator error, lerz: syndrome mismatch (flagged), ler_tot: union
    scheduler.step()
    rec = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"], "frac_solved": float(frac), "ler_logical": float(lerx), "flagged": float(lerz),
           "ler_total": float(ler_tot), "unflagged": float(ler_tot - lerz), "test_loss": float(test_loss), "train_loss": float(torch.stack(ep_loss).mean()),
           "deg_loss": float(torch.stack([torch.as_tensor(x, dtype=torch.float32) for x in ep_deg]).mean()), "time_s": time.time() - t0}
    if gs is not None: rec["grad_s"] = grad_s                             # cumulative seconds spent in the gradient statistics (included in time_s)
    log["epochs"].append(rec)
    print(f"{epoch}, {rec['lr']:.1e}, {frac:.4f}, {lerx:.4f}, {lerz:.4f}, {ler_tot:.4f}, {rec['unflagged']:.4f}, {test_loss:.4f}, {rec['train_loss']:.4f}, {rec['deg_loss']:.4f}, {rec['time_s']:.0f}", flush=True)
    if ler_tot < best_tot:
        best_tot = ler_tot; save_model(gnn, os.path.join(args.out_dir, tag + "_best.pth"), confirm=False); log["best"] = rec
        if args.resume: best_state = {k: v.detach().cpu().clone() for k, v in gnn.state_dict().items()}
    with open(os.path.join(args.out_dir, tag + "_log.json"), "w") as f: json.dump(log, f, indent=1)
    np.save(os.path.join(args.out_dir, tag + "_lers.npy"), np.array([[r["epoch"], r["ler_logical"], r["flagged"], r["ler_total"], r["unflagged"], r["test_loss"], r["train_loss"]] for r in log["epochs"]]))
    if (epoch + 1) in save_epochs: save_model(gnn, os.path.join(args.out_dir, tag + f"_ep{epoch + 1}.pth"), confirm=False)
    if epoch == start_epoch and device.type == "cuda":
        print(f"[mem] peak GPU memory in the first epoch: allocated {torch.cuda.max_memory_allocated(device) / 2**20:.0f} MiB, reserved {torch.cuda.max_memory_reserved(device) / 2**20:.0f} MiB", flush=True)
    if args.resume:
        st = {"model": gnn.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "log": log, "best_tot": best_tot,
              "best_state": best_state, "step": step, "epoch": epoch, "grad_s": grad_s, "test_sum": test_sum, "np_rng": np.random.get_state(), "torch_rng": torch.get_rng_state(),
              "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}
        torch.save(st, state_path + ".tmp"); os.replace(state_path + ".tmp", state_path); del st
    if args.time_budget_h and (time.time() - t_run) > 3600 * args.time_budget_h:
        print("time budget reached"); break
save_model(gnn, os.path.join(args.out_dir, tag + "_last.pth"), confirm=False)
print("done; best total LER on test set:", best_tot)
