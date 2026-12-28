"""Evaluate a model trained by bb_panq_deg.py over a list of physical error rates (protocol of Astra's bb_test.py, 200 GNN iterations at test).

  CUDA_VISIBLE_DEVICES=0 python bb_test_deg.py --d 12 --model trained_models_deg_shuff/<tag>_best.pth
Writes <out_dir>/<model basename>_<n_iters>itr.npy (columns: p, LER_logical, flagged, LER_total, unflagged, seconds) and a .json.
"""
import argparse, os, json, time
import numpy as np, torch
from torch.utils.data import DataLoader

ap = argparse.ArgumentParser()
ap.add_argument("--d", type=int, default=12); ap.add_argument("--model", required=True)
ap.add_argument("--p", default="0.2,0.18,0.16,0.14,0.12,0.1,0.08,0.06,0.05,0.04"); ap.add_argument("--n_test", type=int, default=100000)
ap.add_argument("--n_iters", type=int, default=200, help="GNN iterations at test (Astra: 200 for BB)")
ap.add_argument("--n_node_features", type=int, default=50); ap.add_argument("--n_edge_features", type=int, default=50); ap.add_argument("--msg_net_size", type=int, default=128)
ap.add_argument("--batch_size", type=int, default=128); ap.add_argument("--out_dir", default="results_deg"); ap.add_argument("--cpu", action="store_true")
ap.add_argument("--seed", type=int, default=None, help="seed for the test error samples (None = unseeded, as in bb_test.py); same seed -> same samples for every model (paired comparison)")
args = ap.parse_args()

from bb_panq_functions import GNNDecoder, collate, logical_error_rate, surface_code_edges, generate_syndrome_error_volume, adapt_trainset, bb_code, load_model
if torch.cuda.is_available() and not args.cpu:
    device = torch.device("cuda:0"); use_amp = True; amp_dtype = torch.float16
else:
    device = torch.device("cpu"); use_amp = False; amp_dtype = torch.bfloat16
error_model = [0.34, 0.32, 0.34]
if args.seed is not None:
    np.random.seed(args.seed); torch.manual_seed(args.seed)
code = bb_code(args.d)
gnn = GNNDecoder(dist=args.d, n_node_inputs=4, n_node_outputs=4, n_iters=args.n_iters, n_node_features=args.n_node_features,
                 n_edge_features=args.n_edge_features, msg_net_size=args.msg_net_size, msg_net_dropout_p=0.05, gru_dropout_p=0.05).to(device)
src, tgt = surface_code_edges(code); GNNDecoder.surface_code_edges = (torch.LongTensor(src), torch.LongTensor(tgt))
GNNDecoder.hxperp = torch.FloatTensor(code.hx_perp).to(device); GNNDecoder.hzperp = torch.FloatTensor(code.hz_perp).to(device); GNNDecoder.device = device
load_model(gnn, args.model, device); gnn.eval()
ps = [float(x) for x in args.p.split(",")]; rows = []
print("p, LER_logical, flagged, LER_total, unflagged, seconds")
with torch.no_grad():
    for p in ps:
        testset = adapt_trainset(generate_syndrome_error_volume(code, error_model, p=p, batch_size=args.n_test, for_training=False), code, num_classes=4, for_training=False)
        testloader = DataLoader(testset, batch_size=args.batch_size, collate_fn=collate, shuffle=False)
        t1 = time.time()
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            lerx, lerz, ler_tot = logical_error_rate(gnn, testloader, code)
        dt = time.time() - t1; rows.append([p, lerx, lerz, ler_tot, ler_tot - lerz, dt])
        print(f"{p}, {lerx:.5f}, {lerz:.5f}, {ler_tot:.5f}, {ler_tot - lerz:.5f}, {dt:.1f}", flush=True)
os.makedirs(args.out_dir, exist_ok=True)
base = os.path.splitext(os.path.basename(args.model))[0] + f"_{args.n_iters}itr"
np.save(os.path.join(args.out_dir, base + ".npy"), np.array(rows))
with open(os.path.join(args.out_dir, base + ".json"), "w") as f: json.dump({"args": vars(args), "columns": ["p", "ler_logical", "flagged", "ler_total", "unflagged", "seconds"], "rows": rows}, f, indent=1)
print("[saved]", os.path.join(args.out_dir, base + ".npy"))
