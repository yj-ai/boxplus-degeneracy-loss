"""Evaluation of Astra surface-code decoders on common samples; protocol of Astra's gnn_test.py (100 GNN iterations).
All models decode the same seeded samples: chunk c of rate p is drawn from default_rng(round(p * 1e4) * 1000 + c), the convention of
run_eval_lowp.sh, in chunks of --chunk blocks. A rate is finished when every model has at least --min_fail failures (total LER)
or after --max_chunks chunks, so all models always have the same blocks at a rate. logical_error_rate of panq_functions.py is used
unchanged (last iteration, argmax; total = logical or flagged; unflagged = total - flagged).
One JSON file per (rate, chunk) in --out_dir holds the counts of every model. Existing files are reused; a model that is missing in a
file is decoded on the same samples, so models (seeds) can be added later.

  CUDA_VISIBLE_DEVICES=0 python gnn_test_surf.py --d 7 --models trained_models_surface/RP_d7_*_best.pth --out_dir results_surface/d7_best
"""
import argparse, os, json, time
import numpy as np, torch
from torch.utils.data import DataLoader
ap = argparse.ArgumentParser()
ap.add_argument("--d", type=int, required=True); ap.add_argument("--models", nargs="+", required=True); ap.add_argument("--out_dir", required=True)
ap.add_argument("--p", default="0.16,0.14,0.12,0.10,0.08,0.06,0.05,0.04,0.03,0.02"); ap.add_argument("--chunk", type=int, default=100000)
ap.add_argument("--min_fail", type=int, default=100); ap.add_argument("--max_chunks", type=int, default=20)
ap.add_argument("--n_iters", type=int, default=100, help="GNN iterations at test (Astra: 100 for surface codes)")
ap.add_argument("--n_node_features", type=int, default=500); ap.add_argument("--n_edge_features", type=int, default=500); ap.add_argument("--msg_net_size", type=int, default=512)
ap.add_argument("--batch_size", type=int, default=256); ap.add_argument("--cpu", action="store_true")
args = ap.parse_args()
from panqec.codes import surface_2d
from panqec.error_models import PauliErrorModel
from panq_functions import GNNDecoder, collate, logical_error_rate, surface_code_edges, adapt_trainset, load_model
if torch.cuda.is_available() and not args.cpu:
    device = torch.device("cuda:0"); use_amp = True; amp_dtype = torch.float16
else:
    device = torch.device("cpu"); use_amp = False; amp_dtype = torch.bfloat16
error_model = PauliErrorModel(0.34, 0.32, 0.34)
code = surface_2d.RotatedPlanar2DCode(args.d)
src, tgt = surface_code_edges(code); GNNDecoder.surface_code_edges = (torch.LongTensor(src), torch.LongTensor(tgt)); GNNDecoder.device = device
names = [os.path.splitext(os.path.basename(m))[0] for m in args.models]; assert len(set(names)) == len(names), "duplicate model names"
gnns = {}
for name, path in zip(names, args.models):
    g = GNNDecoder(dist=args.d, n_node_inputs=4, n_node_outputs=4, n_iters=args.n_iters, n_node_features=args.n_node_features,
                   n_edge_features=args.n_edge_features, msg_net_size=args.msg_net_size, msg_net_dropout_p=0.05, gru_dropout_p=0.05).to(device)
    load_model(g, path, device); g.eval(); gnns[name] = g

def gen_volume(p, n, rng):
    """generate_syndrome_error_volume(..., for_training=False) of panq_functions.py with a seeded generator for the errors."""
    d = code.d; error = np.zeros((n, 2 * d ** 2), dtype='uint8')
    for i in range(n):
        error[i] = error_model.generate(code, p, rng=rng)
    syndrome = code.measure_syndrome(error).T
    errorxz = (error[:, :d ** 2] + 2 * error[:, d ** 2:])
    syndromexz = np.append(syndrome[:, :(d ** 2 - 1) // 2], 2 * syndrome[:, (d ** 2 - 1) // 2:], axis=1)
    return np.append(syndromexz, errorxz, axis=1)

def chunk_path(p, c): return os.path.join(args.out_dir, f"p{p:.4f}", f"c{c:03d}.json")
def load_chunk(p, c):
    fn = chunk_path(p, c)
    if not os.path.isfile(fn): return None
    J = json.load(open(fn)); assert J["n"] == args.chunk and J["n_iters"] == args.n_iters and J["d"] == args.d, f"{fn}: chunk size, iterations or distance differ from this call"
    return J
def save_chunk(p, c, J):
    fn = chunk_path(p, c); os.makedirs(os.path.dirname(fn), exist_ok=True)
    with open(fn + ".tmp", "w") as f: json.dump(J, f, indent=1)
    os.replace(fn + ".tmp", fn)

ps = [float(x) for x in args.p.split(",")]
print(f"d {args.d}, {len(names)} models, {args.n_iters} iterations, chunk {args.chunk}, at least {args.min_fail} failures per model, at most {args.max_chunks} chunks", flush=True)
for p in ps:
    c = 0; tot = {m: 0 for m in names}
    while c < args.max_chunks and not (c > 0 and min(tot.values()) >= args.min_fail):
        J = load_chunk(p, c)
        seed = int(round(p * 1e4)) * 1000 + c
        if J is None: J = {"d": args.d, "p": p, "chunk": c, "seed": seed, "n": args.chunk, "n_iters": args.n_iters, "models": {}}
        missing = [m for m in names if m not in J["models"]]
        if missing:
            testset = adapt_trainset(gen_volume(p, args.chunk, np.random.default_rng(seed)), code, num_classes=4, for_training=False)
            testloader = DataLoader(testset, batch_size=args.batch_size, collate_fn=collate, shuffle=False)
            for m in missing:
                t1 = time.time()
                with torch.no_grad(), torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    lerx, lerz, ler_tot = logical_error_rate(gnns[m], testloader, code)
                J["models"][m] = {"total": int(round(float(ler_tot) * args.chunk)), "flagged": int(round(float(lerz) * args.chunk)),
                                  "logical": int(round(float(lerx) * args.chunk)), "seconds": time.time() - t1}
                save_chunk(p, c, J)
                print(f"  p {p:g} chunk {c} {m}: total {J['models'][m]['total']} flagged {J['models'][m]['flagged']} ({J['models'][m]['seconds']:.0f} s)", flush=True)
        for m in names: tot[m] += J["models"][m]["total"]
        c += 1
    state = "done" if min(tot.values()) >= args.min_fail else "cap"
    print(f"[{state}] p {p:g}: {c} chunks, {c * args.chunk} blocks; failures " + ", ".join(f"{tot[m]}" for m in names), flush=True)
print("EVAL_DONE")
