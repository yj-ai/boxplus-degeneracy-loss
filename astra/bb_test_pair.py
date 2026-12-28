"""Per-block version of bb_test_deg.py: the same test protocol for a BB decoder, with the outcome of every test block stored,
so that decoders evaluated with the same --seed can be compared block by block (paired evaluation).

block_outcomes() follows the non-OSD branch of bb_panq_functions.logical_error_rate and keeps the per-block values.
--check also runs logical_error_rate on the same decoder outputs and compares the three counts, and recomputes every stored
per-block value in numpy integer arithmetic from the hard decisions of all iterations and the sampled errors.

Outcome of a block, as counted by logical_error_rate: for every batch the GNN iteration with the fewest blocks whose output does not
reproduce the syndrome is selected (the first such iteration on ties) and all blocks of the batch are read at that iteration.
  flag = the output does not reproduce the syndrome (flagged failure)
  logi = a logical parity of the residual is odd (evaluated for flagged blocks as well)
  unflagged failure = logi & ~flag          failure = logi | flag
Also stored: the outcome at the last iteration, and at the first iteration at which the block itself reproduces the syndrome
(first_ok = -1 if it never does). Iteration indices (minitr per batch, first_ok per block) count from 0.

  CUDA_VISIBLE_DEVICES=0 python bb_test_pair.py --model trained_models_deg_shuff/<name>.pth --p 0.08 --n_test 100000 --seed 800001 --out_dir results_pair/p0.08/c001
Writes <out_dir>/<model basename>_<n_iters>itr_blocks.npz and .json (runner: run_pair_eval.sh, summary: ../analysis/pair_eval_an.py).
Without --cpu the script stops (exit code 4) if no GPU is available. Exit code 3: a --check comparison failed (the files are then
written with the suffix _checkfailed and are not used by the runner or the summary).
"""
import argparse, hashlib, json, os, sys, time
import numpy as np, torch
from torch.utils.data import DataLoader

ap = argparse.ArgumentParser()
ap.add_argument("--d", type=int, default=12); ap.add_argument("--model", required=True)
ap.add_argument("--p", type=float, required=True); ap.add_argument("--n_test", type=int, default=100000)
ap.add_argument("--n_iters", type=int, default=200, help="GNN iterations at test (Astra: 200 for BB)")
ap.add_argument("--n_node_features", type=int, default=50); ap.add_argument("--n_edge_features", type=int, default=50); ap.add_argument("--msg_net_size", type=int, default=128)
ap.add_argument("--batch_size", type=int, default=128); ap.add_argument("--out_dir", default="results_pair"); ap.add_argument("--cpu", action="store_true")
ap.add_argument("--seed", type=int, required=True, help="seed of the test error samples; the same seed, p and n_test give the same blocks for every model")
ap.add_argument("--check", action="store_true", help="also run bb_panq_functions.logical_error_rate on the same decoder outputs and compare the counts, and recompute every stored per-block value independently (keeps the outputs in memory: at most 4096 blocks)")
ap.add_argument("--save_hard", action="store_true", help="also store the errors and the hard decisions at the selected iteration (for small checks)")
ap.add_argument("--save_hard_all", action="store_true", help="also store the errors and the hard decisions at every iteration (for small checks: at most 4096 blocks)")
ap.add_argument("--threads", type=int, default=0, help="CPU threads (0 = torch default); for CPU checks")
args = ap.parse_args()
if args.threads > 0: torch.set_num_threads(args.threads)

from bb_panq_functions import GNNDecoder, collate, logical_error_rate, surface_code_edges, generate_syndrome_error_volume, adapt_trainset, bb_code, load_model
if args.cpu:
    device = torch.device("cpu"); use_amp = False; amp_dtype = torch.bfloat16
elif torch.cuda.is_available():
    device = torch.device("cuda:0"); use_amp = True; amp_dtype = torch.float16
else:
    print("[error] no GPU is available to this process (CUDA_VISIBLE_DEVICES=" + repr(os.environ.get("CUDA_VISIBLE_DEVICES"))
          + "); the test setting of the paper runs on a GPU. --cpu is for small CPU checks only.", flush=True)
    sys.exit(4)
dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
print(f"[device] {dev_name}, autocast {'float16' if use_amp else 'off'}, torch {torch.__version__}, {args.n_iters} iterations, batch {args.batch_size}", flush=True)
error_model = [0.34, 0.32, 0.34]
np.random.seed(args.seed); torch.manual_seed(args.seed)
code = bb_code(args.d)
gnn = GNNDecoder(dist=args.d, n_node_inputs=4, n_node_outputs=4, n_iters=args.n_iters, n_node_features=args.n_node_features,
                 n_edge_features=args.n_edge_features, msg_net_size=args.msg_net_size, msg_net_dropout_p=0.05, gru_dropout_p=0.05).to(device)
src, tgt = surface_code_edges(code); GNNDecoder.surface_code_edges = (torch.LongTensor(src), torch.LongTensor(tgt))
GNNDecoder.hxperp = torch.FloatTensor(code.hx_perp).to(device); GNNDecoder.hzperp = torch.FloatTensor(code.hz_perp).to(device); GNNDecoder.device = device
load_model(gnn, args.model, device); gnn.eval()


class Replay:
    """Decoder wrapper for --check. The first pass over the test loader stores the decoder outputs of every batch and the second pass
    returns the stored outputs, so that block_outcomes and logical_error_rate count identical outputs (on a GPU two forward passes
    over the same blocks need not agree in the last bits, because the messages are accumulated with index_add_)."""
    def __init__(self, gnn): self.gnn, self.n_iters, self.device, self.store, self.k = gnn, gnn.n_iters, gnn.device, [], None
    def eval(self): self.gnn.eval(); return self
    def __call__(self, inputs, src_ids, dst_ids):
        if self.k is None:
            out = self.gnn(inputs, src_ids, dst_ids); self.store.append(out.detach().cpu()); return out
        out = self.store[self.k].to(self.device); self.k += 1; return out


def block_outcomes(gnn, testloader, code, save_hard=False, save_all=False):
    """Non-OSD branch of logical_error_rate with the per-block values kept. The lines up to `l = torch.any(l, axis=1)` follow
    bb_panq_functions.py; the per-block values computed after them do not change flag, logi or the selected iteration."""
    size = 2 * code.N
    error_index = code.N
    gnn.eval()
    device = gnn.device
    res = {k: [] for k in ("flag", "logi", "minitr", "flag_last", "logi_last", "first_ok", "logi_first", "hard_sel", "hard_all")}
    with torch.no_grad():
        hx = torch.tensor(code.hx, dtype=torch.float16, device=device)
        hz = torch.tensor(code.hz, dtype=torch.float16, device=device)
        lx = torch.tensor(code.lx, dtype=torch.float16, device=device)
        lz = torch.tensor(code.lz, dtype=torch.float16, device=device)

        for i, (inputs, targets, src_ids, dst_ids) in enumerate(testloader):
            inputs, targets = inputs.to(device), targets.to(device)
            src_ids, dst_ids = src_ids.to(device), dst_ids.to(device)
            outputs = gnn(inputs, src_ids, dst_ids)  # [n_iters, batch*n_nodes, 4]
            encoding = outputs.shape[-1]
            solution = outputs.view(gnn.n_iters, -1, size, encoding)
            final_solution = solution[:, :, error_index:].argmax(dim=-1)
            batch_size = final_solution.shape[1]

            final_targets = targets.view(batch_size, size)[:, error_index:]
            final_targetsx = torch.where(final_targets == 1, final_targets, 0) + torch.where(final_targets == 3,
                                                                                             final_targets, 0) // 3
            final_targetsz = torch.where(final_targets == 2, final_targets, 0) // 2 + torch.where(final_targets == 3,
                                                                                                  final_targets, 0) // 3

            final_solutionx = torch.where(final_solution == 1, final_solution, 0) + torch.where(final_solution == 3,
                                                                                                final_solution, 0) // 3
            final_solutionz = torch.where(final_solution == 2, final_solution, 0) // 2 + torch.where(
                final_solution == 3, final_solution, 0) // 3

            n_iters = final_solution.shape[0]
            final_targetsx = final_targetsx.unsqueeze(0).repeat(n_iters, 1, 1)
            final_targetsz = final_targetsz.unsqueeze(0).repeat(n_iters, 1, 1)

            rfx = ((final_targetsx + final_solutionx) % 2).type(torch.float16)
            rfz = ((final_targetsz + final_solutionz) % 2).type(torch.float16)

            ms = torch.cat(((rfx @ hz.T) % 2,(rfz @ hx.T) % 2),dim=-1).type(torch.int)
            mseitr = torch.any(ms, axis=2)
            minitr = torch.argmin(mseitr.sum(axis=-1))
            mse = mseitr[minitr]

            l = torch.cat(((rfx[minitr] @ lz.T) % 2, (rfz[minitr] @ lx.T) % 2), dim=-1).type(torch.int)
            l = torch.any(l, axis=1)

            # per-block values (mseitr is [n_iters, batch]: True where the syndrome is not reproduced)
            lall = torch.any(torch.cat(((rfx @ lz.T) % 2, (rfz @ lx.T) % 2), dim=-1).type(torch.int), axis=2)  # [n_iters, batch]
            itr = torch.arange(n_iters, device=device).unsqueeze(1).expand(n_iters, batch_size)
            first = torch.where(mseitr, torch.full_like(itr, n_iters), itr).min(dim=0).values  # n_iters if never reproduced
            ever = first < n_iters
            lfirst = lall.gather(0, first.clamp(max=n_iters - 1).unsqueeze(0)).squeeze(0) & ever
            res["flag"].append(mse.cpu().numpy().astype(bool)); res["logi"].append(l.cpu().numpy().astype(bool))
            res["minitr"].append(int(minitr.item()))
            res["flag_last"].append(mseitr[-1].cpu().numpy().astype(bool)); res["logi_last"].append(lall[-1].cpu().numpy().astype(bool))
            res["first_ok"].append(torch.where(ever, first, torch.full_like(first, -1)).cpu().numpy().astype(np.int16))
            res["logi_first"].append(lfirst.cpu().numpy().astype(bool))
            if save_hard: res["hard_sel"].append(final_solution[minitr].cpu().numpy().astype(np.int8))
            if save_all: res["hard_all"].append(final_solution.cpu().numpy().astype(np.int8))   # [n_iters, batch, N]
    out = {k: np.concatenate(v) for k, v in res.items() if k not in ("minitr", "hard_sel", "hard_all")}
    out["minitr"] = np.array(res["minitr"], dtype=np.int16)
    if save_hard: out["hard_sel"] = np.concatenate(res["hard_sel"])
    if save_all: out["hard_all"] = np.concatenate(res["hard_all"], axis=1)
    return out

def recompute(hard_all, err, code, bs, sel):
    """Independent recomputation for --check: every stored per-block value from the hard decisions of all iterations and the sampled
    errors, in numpy integer arithmetic (no torch, no float16). The iteration of a batch is taken from sel (the stored selection)
    after testing that it has the fewest flagged blocks of the batch; first_min counts the batches in which it is also the first
    such iteration."""
    hx, hz, lx, lz = (np.asarray(m).astype(np.int64) for m in (code.hx, code.hz, code.lx, code.lz))
    T, n, _ = hard_all.shape
    out = {k: [] for k in ("flag", "logi", "flag_last", "logi_last", "first_ok", "logi_first")}; minimal = first_min = nb = 0
    for k, b in enumerate(range(0, n, bs)):
        H = hard_all[:, b:b + bs].astype(np.int64); e = err[b:b + bs].astype(np.int64)
        rx = (((H == 1) | (H == 3)).astype(np.int64) + ((e == 1) | (e == 3)).astype(np.int64)[None]) % 2   # X part of the residual
        rz = (((H == 2) | (H == 3)).astype(np.int64) + ((e == 2) | (e == 3)).astype(np.int64)[None]) % 2   # Z part
        bad = ((rx @ hz.T) % 2).any(-1) | ((rz @ hx.T) % 2).any(-1)      # [T, batch]: the syndrome is not reproduced
        lg = ((rx @ lz.T) % 2).any(-1) | ((rz @ lx.T) % 2).any(-1)       # [T, batch]: a logical parity is odd
        cnt = bad.sum(1); m = int(sel[k]); nb += 1
        minimal += int(cnt[m] == cnt.min()); first_min += int(m == int(np.flatnonzero(cnt == cnt.min())[0]))
        good = ~bad; ever = good.any(0); first = np.where(ever, good.argmax(0), -1)
        out["flag"].append(bad[m]); out["logi"].append(lg[m]); out["flag_last"].append(bad[T - 1]); out["logi_last"].append(lg[T - 1])
        out["first_ok"].append(first); out["logi_first"].append(lg[np.maximum(first, 0), np.arange(len(first))] & ever)
    return {k: np.concatenate(v) for k, v in out.items()}, minimal, first_min, nb


p = args.p
vol = generate_syndrome_error_volume(code, error_model, p=p, batch_size=args.n_test, for_training=False)
sha = hashlib.sha1(np.ascontiguousarray(vol).tobytes()).hexdigest()   # identifies the test blocks (equal for all models of a chunk)
err = np.asarray(vol)[:, code.N:].astype(np.int8)                   # the sampled errors (0 none, 1 X, 2 Z, 3 Y), copied before the loader is built
testset = adapt_trainset(vol, code, num_classes=4, for_training=False)
testloader = DataLoader(testset, batch_size=args.batch_size, collate_fn=collate, shuffle=False)
if (args.check or args.save_hard_all) and args.n_test > 4096: sys.exit("--check and --save_hard_all keep data of all iterations in memory; use them with --n_test <= 4096")
dec = Replay(gnn) if args.check else gnn
t1 = time.time()
with torch.no_grad():
    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        R = block_outcomes(dec, testloader, code, save_hard=args.save_hard, save_all=args.save_hard_all or args.check)
dt = time.time() - t1
n = len(R["flag"]); assert n == args.n_test, (n, args.n_test)
n_l, n_c, n_t = int(R["logi"].sum()), int(R["flag"].sum()), int((R["logi"] | R["flag"]).sum())
print("p, LER_logical, flagged, LER_total, unflagged, seconds")
print(f"{p}, {n_l / n:.5f}, {n_c / n:.5f}, {n_t / n:.5f}, {(n_t - n_c) / n:.5f}, {dt:.1f}", flush=True)

check = None
if args.check:
    dec.k = 0                                                             # second pass: the stored outputs of the first pass
    with torch.no_grad():
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            lerx, lerz, ler_tot = logical_error_rate(dec, testloader, code)
    assert dec.k == len(dec.store), (dec.k, len(dec.store))
    ref = [int(round(lerx * n)), int(round(lerz * n)), int(round(ler_tot * n))]
    check = {"original_counts": ref, "per_block_counts": [n_l, n_c, n_t], "match": ref == [n_l, n_c, n_t]}
    print(f"[check] logical_error_rate counts (logical, flagged, total) = {ref}   per-block counts = {[n_l, n_c, n_t]}   "
          + ("MATCH" if check["match"] else "DIFFERENT"), flush=True)
    Q, n_min, n_first, n_b = recompute(R["hard_all"], err, code, args.batch_size, R["minitr"])
    assert n_b == len(R["minitr"]), (n_b, len(R["minitr"]))
    diff = {k: int((np.asarray(Q[k]) != np.asarray(R[k])).sum()) for k in Q}
    check.update({"fields_differing_blocks": diff, "batches": n_b, "selected_has_fewest_flagged": n_min, "selected_is_first_such": n_first,
                  "fields_match": n_min == n_b and not any(diff.values())})
    print(f"[check] independent recomputation of the stored per-block values: differing blocks {diff}; the selected iteration has the fewest "
          f"flagged blocks in {n_min} of {n_b} batches (it is the first such iteration in {n_first})   "
          + ("MATCH" if check["fields_match"] else "DIFFERENT"), flush=True)
check_ok = check is None or (check["match"] and check["fields_match"])

os.makedirs(args.out_dir, exist_ok=True)
base = os.path.join(args.out_dir, os.path.splitext(os.path.basename(args.model))[0] + f"_{args.n_iters}itr_blocks" + ("" if check_ok else "_checkfailed"))
arrays = {k: v for k, v in R.items() if (k != "hard_all" or args.save_hard_all) and (k != "hard_sel" or args.save_hard)}
arrays["wt"] = (err != 0).sum(1).astype(np.int16)
if args.save_hard or args.save_hard_all: arrays["err"] = err.astype(np.int8)
tmp = f"{base}.tmp{os.getpid()}"                                         # temporary names of this process; os.replace is atomic
np.savez_compressed(tmp + ".npz", **arrays); os.replace(tmp + ".npz", base + ".npz")
meta = {"args": vars(args), "p": p, "n_test": n, "seed": args.seed, "sample_sha1": sha, "device": device.type, "device_name": dev_name, "amp": use_amp,
        "torch": torch.__version__, "counts": {"logical": n_l, "flagged": n_c, "total": n_t, "unflagged": n_t - n_c},
        "columns": ["p", "ler_logical", "flagged", "ler_total", "unflagged", "seconds"],
        "rows": [[p, n_l / n, n_c / n, n_t / n, (n_t - n_c) / n, dt]],
        "minitr": {"min": int(R["minitr"].min()), "median": float(np.median(R["minitr"])), "max": int(R["minitr"].max())},
        "check": check}
with open(tmp + ".json", "w") as f: json.dump(meta, f, indent=1)
os.replace(tmp + ".json", base + ".json")
print("[saved]", base + ".npz", flush=True)
if not check_ok: sys.exit(3)
