"""Block-by-block comparison of two arms of the paired evaluation (run_pair_eval.sh, bb_test_pair.py). Run from astra/.

  python ../analysis/pair_eval_an.py                      # A = sine_dense_astra, B = boxplus_dense, seeds 0 1 2, same-seed pairs
  python ../analysis/pair_eval_an.py --pairs all          # all seed combinations
  python ../analysis/pair_eval_an.py --detail             # full 3 x 3 table of every pair
  python ../analysis/pair_eval_an.py --proto first        # outcome at the block's own first syndrome-reproducing iteration
  python ../analysis/pair_eval_an.py --a boxplus_dense --b boxplus_dense --pairs all     # two seeds of one arm against each other
  python ../analysis/pair_eval_an.py --out ../analysis/out/pair_eval.txt
  python ../analysis/pair_eval_an.py --selftest           # checks of the tabulation on constructed data (no evaluation data needed)

Outcome of a block for one decoder:  decoded,  flagged (the output does not reproduce the syndrome),  unflagged (syndrome reproduced,
wrong logical coset).
  --proto paper  the counting of bb_test_deg.py / logical_error_rate: every batch is read at the iteration with the fewest flagged blocks
  --proto last   every block is read at the last iteration
  --proto first  every block is read at the first iteration at which it reproduces the syndrome (flagged = it never does)
Only chunks in which every requested decoder is present are used, and the decoders of a chunk must have seen the same blocks.
All decoders of a rate see the same blocks, so the pairs of a rate are not independent samples: intervals are given per pair, and the
pooled numbers are sums of the pair tables (a test block enters once per pair) and come with the range over the pairs.
Shares below 1 % are printed with two significant digits. Iteration indices count from 0.
"""
import argparse, glob, json, math, os, re, sys
import numpy as np

NAME = ["decoded", "flagged", "unflagged"]
LINES = []; QUIET = False

def say(s=""):
    LINES.append(s)
    if not QUIET: print(s, flush=True)

def outcome(z, proto):
    """0 decoded, 1 flagged, 2 unflagged. The logical bit of a flagged block is ignored."""
    if proto == "paper": f = np.asarray(z["flag"], bool); l = np.asarray(z["logi"], bool)
    elif proto == "last": f = np.asarray(z["flag_last"], bool); l = np.asarray(z["logi_last"], bool)
    elif proto == "first": f = np.asarray(z["first_ok"]) < 0; l = np.asarray(z["logi_first"], bool)
    else: raise ValueError(proto)
    return f.astype(np.int64) + 2 * (l & ~f).astype(np.int64)

def joint(oa, ob):
    """M[i, j] = number of blocks with outcome i under A and outcome j under B."""
    assert oa.shape == ob.shape
    return np.bincount(3 * oa + ob, minlength=9).reshape(3, 3)

def wilson(k, n, z=1.959964):
    if n == 0: return float("nan"), float("nan")
    ph = k / n; d = 1 + z * z / n; c = ph + z * z / (2 * n); h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n))
    return max(0.0, (c - h) / d), min(1.0, (c + h) / d)

def mcnemar(b, c):
    """Exact two-sided McNemar p value from the two discordant counts."""
    n = b + c
    if n == 0: return 1.0
    t = s = 1                                   # t = C(n, i), s = C(n, 0) + ... + C(n, i), in integer arithmetic
    for i in range(min(b, c)): t = t * (n - i) // (i + 1); s += t
    return min(1.0, 2 * s / 2 ** n)

def fmt(v, nd=1):
    """A percentage as text: nd decimals from 1 % up, two significant digits below 1 %."""
    v = v + 0.0
    return f"{v:.{nd}f}" if v == 0 or v >= 1 else f"{v:.2g}"

def pc(k, n, nd=1): return fmt(100.0 * k / n, nd) if n else "-"
def kp(k, n, w=7, nd=1): return f"{k:>{w}d} ({pc(k, n, nd):>7s}%)"

def rg(kn, nd=1):
    """Range over the pairs of the percentage k / n. Pairs with n = 0 have no percentage; their number is then shown."""
    v = [100.0 * k / n for k, n in kn if n]
    if not v: return "[-]"
    return f"[{fmt(min(v), nd)}, {fmt(max(v), nd)}]" + ("" if len(v) == len(kn) else f" ({len(v)} of {len(kn)})")

def derive(M):
    """Quantities of one pair from its 3 x 3 table (rows A, columns B; order decoded, flagged, unflagged)."""
    S, F, U = 0, 1, 2
    d = {"n": int(M.sum()), "A_F": int(M[F].sum()), "F_S": int(M[F, S]), "F_F": int(M[F, F]), "F_U": int(M[F, U]),
         "B_F": int(M[:, F].sum()), "A_U": int(M[U].sum()), "B_U": int(M[:, U].sum()),
         "common": int(M[S, S] + M[S, U] + M[U, S] + M[U, U]), "cA": int(M[U, S] + M[U, U]), "cB": int(M[S, U] + M[U, U]),
         "both": int(M[U, U]), "onlyA": int(M[U, S]), "onlyB": int(M[S, U]),
         "new": int(M[F, S] + M[F, U]), "lost": int(M[S, F] + M[U, F]), "U_F": int(M[U, F]), "S_F": int(M[S, F])}
    assert d["B_U"] - d["A_U"] == d["F_U"] + d["onlyB"] - d["onlyA"] - d["U_F"]
    return d

def base(arm, seed, which): return f"BB_n144_k12_d12_{arm}_seed{seed}_it30_p0.18_n20000_{which}"

def table(M, a, b, tag):
    say(f" table {tag}: rows A = {a}, columns B = {b}")
    say(f"   {'':12s}" + "".join(f"{'B ' + x:>13s}" for x in NAME) + f"{'total':>10s}")
    for i in range(3): say(f"   {'A ' + NAME[i]:12s}" + "".join(f"{int(M[i, j]):13d}" for j in range(3)) + f"{int(M[i].sum()):10d}")
    say(f"   {'total':12s}" + "".join(f"{int(M[:, j].sum()):13d}" for j in range(3)) + f"{int(M.sum()):10d}")

RATE = r"\d*\.?\d+"

def rate_dirs(root):
    """{rate: (directory, its own rate string)} for the directories p<rate> under root."""
    out = {}
    for dname in sorted(glob.glob(os.path.join(root, "p*"))):
        name = os.path.basename(dname)
        if not (os.path.isdir(dname) and re.fullmatch("p" + RATE, name)): continue        # pre_gpu* and other entries
        pv = float(name[1:])
        if pv in out: sys.exit(f"two directories for the same rate: {out[pv][0]} and {dname}")
        out[pv] = (dname, name[1:])
    return out

def chunk_dirs(pdir):
    """[(chunk number, directory)] for the directories c<number> of a rate directory, and the names of its other entries."""
    good, other = [], []
    for d in glob.glob(os.path.join(pdir, "*")):
        name = os.path.basename(d)
        if os.path.isdir(d) and re.fullmatch(r"c\d+", name): good.append((int(name[1:]), d))
        else: other.append(name)
    if len({c for c, _ in good}) != len(good): sys.exit(f"{pdir}: two directories for the same chunk number")
    return sorted(good), sorted(other)

def get(m, fj, *path):
    """m[path[0]][path[1]]..., with a readable stop for a file of another version of the evaluator."""
    try:
        for k in path: m = m[k]
        return m
    except (KeyError, TypeError):
        sys.exit(f"{fj}: the entry {'.'.join(path)} is missing; the file was not written by the current bb_test_pair.py")


def report(o):
    """Prints the comparison and returns {rate: {"n", "chunks", "skipped", "pooled", "pairs"}} and the cross-check counters."""
    seeds = list(o.seeds)
    if len(set(seeds)) != len(seeds): sys.exit(f"a seed is listed twice in --seeds ({' '.join(seeds)}); every decoder may enter once")
    within = o.a == o.b
    if within:
        if o.pairs != "all": sys.exit("--a and --b name the same arm. Add --pairs all: the report then compares the different seeds of this arm with each other")
        pairs = [(s, t) for i, s in enumerate(seeds) for t in seeds[i + 1:]]
        if not pairs: sys.exit("at least two seeds are needed to compare an arm with itself")
    else: pairs = [(s, s) for s in seeds] if o.pairs == "same" else [(s, t) for s in seeds for t in seeds]
    need = list(dict.fromkeys([(o.a, s) for s in seeds] + [(o.b, s) for s in seeds])); arms = [o.a] if within else [o.a, o.b]
    npair = len(pairs); pw = "pair" if npair == 1 else "pairs"
    PD = rate_dirs(o.root)
    if not PD: sys.exit(f"no rate directories under {o.root}")
    if o.p is None: sel = sorted(PD)
    else:
        sel = []
        for q in o.p:
            hit = [pv for pv in PD if abs(pv - q) < 1e-9]
            if not hit: sys.exit(f"--p {q:g}: no directory for this rate under {o.root} (found: {' '.join(PD[pv][1] for pv in sorted(PD))})")
            if hit[0] not in sel: sel.append(hit[0])
        sel.sort()
    xc_on = bool(o.lowp) and o.proto == "paper"; LOW = {}      # round(p * 1e4) -> rate directories of the low-rate evaluation
    if xc_on and os.path.isdir(o.lowp):
        for d2 in sorted(glob.glob(os.path.join(o.lowp, "p*"))):
            nm = os.path.basename(d2)
            if os.path.isdir(d2) and re.fullmatch("p" + RATE, nm): LOW.setdefault(int(round(float(nm[1:]) * 1e4)), []).append(d2)

    say(f"paired evaluation under {o.root}")
    other = "" if o.proto == "paper" else "   (not the counting of the paper's test)"
    if within: say(f"A and B = two different seeds of {o.a} (A = the first seed of a pair), seeds {' '.join(seeds)}, {npair} {pw}, outcome: {o.proto}" + other)
    else: say(f"A = {o.a}, B = {o.b}, seeds {' '.join(seeds)}, pairs: {o.pairs} ({npair}), outcome: {o.proto}" + other)
    if npair > 1 and (o.pairs == "all") and (not within or len(seeds) > 2): say("every decoder enters several pairs; all pairs of a rate use the same test blocks")
    RES = {}; SUMMARY = []; EMPTY = []; NOTES = []; ODD = []; SEEN = {}; SETT = {}; TV = set(); DN = set()
    XC = {"items": 0, "found": 0, "n": 0, "same": 0, "maxdiff": 0, "bad": [], "skipped": []}

    for pv in sel:
        pdir, ps = PD[pv]; key = int(round(pv * 1e4))
        O = {k: [] for k in need}; EX = {k: {"last": 0, "never": 0, "minitr": []} for k in need}; used = []; skipped = []; nblk = 0
        cds, rest = chunk_dirs(pdir)
        if rest: NOTES.append(f"p = {ps}: entries not used: {', '.join(rest[:6])}" + (" ..." if len(rest) > 6 else ""))
        for cnum, cd in cds:
            cname = os.path.basename(cd)
            fj = {k: os.path.join(cd, base(k[0], k[1], o.which) + f"_{o.iters}itr_blocks.json") for k in need}
            miss = [k for k in need if not os.path.exists(fj[k])]
            if miss: skipped.append(f"{cname} ({len(need) - len(miss)} of {len(need)})"); continue
            metas = {}
            for k in need:
                try:
                    with open(fj[k]) as f: metas[k] = json.load(f)
                except (OSError, ValueError) as e: sys.exit(f"{fj[k]} cannot be read as a result file ({type(e).__name__})")
            shas = {str(get(metas[k], fj[k], "sample_sha1")) for k in need}; ns = {int(get(metas[k], fj[k], "n_test")) for k in need}
            if len(shas) != 1 or len(ns) != 1:
                sys.exit(f"{cd}: the decoders did not see the same blocks (different sample hash or size); the chunk cannot be paired")
            sha = shas.pop(); n = ns.pop()
            if sha in SEEN: sys.exit(f"{cd} holds the same blocks as {SEEN[sha]} (same sample hash): a block would be counted twice")
            SEEN[sha] = cd
            for k in need:
                m = metas[k]; f1 = fj[k]; lab = f"p{ps}/{cname} {k[0]} seed {k[1]}"
                if abs(float(get(m, f1, "p")) - pv) > 1e-12: sys.exit(f"{f1}: the file holds p = {m['p']} and lies in the directory of p = {ps}")
                if int(get(m, f1, "args", "n_iters")) != o.iters: sys.exit(f"{f1}: the file holds {m['args']['n_iters']} iterations and --iters is {o.iters}")
                ck = m.get("check")
                if isinstance(ck, dict) and not (ck.get("match", True) and ck.get("fields_match", True)):
                    sys.exit(f"{f1}: the check stored in this file failed; the file must not be used")
                st = (str(get(m, f1, "device")), bool(get(m, f1, "amp")), int(get(m, f1, "args", "batch_size")))
                if SETT and st not in SETT:
                    st0, f0 = next(iter(SETT.items()))
                    sys.exit(f"the result files were not made with one setting (device, autocast, batch size): {st0} in {f0} and {st} in {f1}. Use separate roots.")
                SETT.setdefault(st, f1); TV.add(str(m.get("torch", "?"))); DN.add(str(m.get("device_name", "?")))
                if int(get(m, f1, "seed")) != key * 1000 + cnum: ODD.append(lab)
                fz = f1[:-5] + ".npz"
                if not os.path.exists(fz): sys.exit(f"{fz} is missing although its .json file exists; evaluate this item again")
                z = np.load(fz); oc = outcome(z, o.proto); cnt = get(m, f1, "counts")
                if len(oc) != n: sys.exit(f"{fz}: {len(oc)} blocks in the arrays and {n} in the .json file")
                if o.proto == "paper" and (int((oc == 1).sum()), int((oc == 2).sum())) != (cnt["flagged"], cnt["unflagged"]):
                    sys.exit(f"{f1}: the stored counts do not fit the per-block arrays")
                O[k].append(oc)
                EX[k]["last"] += int(np.asarray(z["flag_last"], bool).sum()); EX[k]["never"] += int((np.asarray(z["first_ok"]) < 0).sum())
                EX[k]["minitr"].append(np.asarray(z["minitr"]))
                if not xc_on: continue
                XC["items"] += 1                 # rate files of the same chunk from the low-rate evaluation, if there are any
                for d2 in LOW.get(key, []):
                    for cd2 in sorted(glob.glob(os.path.join(d2, "c*"))):
                        nm2 = os.path.basename(cd2)
                        if not (re.fullmatch(r"c\d+", nm2) and int(nm2[1:]) == cnum): continue
                        fl = os.path.join(cd2, base(k[0], k[1], o.which) + f"_{o.iters}itr.json")
                        if not os.path.exists(fl): continue
                        XC["found"] += 1
                        try:
                            with open(fl) as f: L = json.load(f)
                            la = L["args"]; r = [float(x) for x in L["rows"][0][1:4]]          # logical, flagged, total
                        except Exception: XC["skipped"].append((lab, "the rate file cannot be read")); continue
                        if la.get("seed") != m["seed"]: XC["skipped"].append((lab, "another sample seed")); continue
                        if la.get("n_test") != n: XC["skipped"].append((lab, "another number of blocks")); continue
                        if la.get("batch_size") != m["args"]["batch_size"]: XC["skipped"].append((lab, "another batch size")); continue
                        dd = max(abs(round(r[0] * n) - cnt["logical"]), abs(round(r[1] * n) - cnt["flagged"]), abs(round(r[2] * n) - cnt["total"]))
                        XC["n"] += 1; XC["same"] += int(dd == 0); XC["maxdiff"] = max(XC["maxdiff"], dd)
                        if dd: XC["bad"].append(f"{lab}: {dd}")
            used.append(cname); nblk += n
        if not used:
            why = f"incomplete: {', '.join(skipped)}" if skipped else "no chunk directory"
            EMPTY.append(f"{ps} ({why})"); say(); say(f"==== p = {ps}: no chunk holds all {len(need)} decoders ({why})"); continue
        O = {k: np.concatenate(v) for k, v in O.items()}
        say(); say(f"==== p = {ps}   blocks per decoder {nblk} (chunks {' '.join(used)})" + (f"   incomplete chunks left out: {', '.join(skipped)}" if skipped else ""))
        say(f" {'decoder':30s} {'flagged':>19s} {'unflagged':>19s} {'failures':>19s} | {'selected iteration (0-based)':>28s} {'flagged at the':>15s} {'never reproduces':>17s}")
        say(f" {'':30s} {'':>19s} {'':>19s} {'':>19s} | {'median [min, max]':>28s} {'last iteration':>15s} {'the syndrome':>17s}")
        tot = {}; nn = nblk * len(seeds)
        for arm in arms:
            F = U = 0
            for s in seeds:
                oc = O[(arm, s)]; f = int((oc == 1).sum()); u = int((oc == 2).sum()); F += f; U += u
                mi = np.concatenate(EX[(arm, s)]["minitr"]); ex = EX[(arm, s)]; ms = f"{float(np.median(mi)):g} [{int(mi.min())}, {int(mi.max())}]"
                say(f" {arm + ' seed ' + s:30s} {f / nblk:10.3e} [{f:6d}] {u / nblk:10.3e} [{u:6d}] {(f + u) / nblk:10.3e} [{f + u:6d}] |"
                    f" {ms:>28s} {ex['last'] / nblk:15.3e} {ex['never'] / nblk:17.3e}")
            tot[arm] = (F, U)
            say(f" {arm + ' mean':30s} {F / nn:10.3e} {'':8s} {U / nn:10.3e} {'':8s} {(F + U) / nn:10.3e}")
        if not within:
            (Fa, Ua), (Fb, Ub) = tot[o.a], tot[o.b]
            r1 = f"{Fa / Fb:.3g}" if Fb else "-"; r2 = f"{Ub / Ua:.3g}" if Ua else "-"; r3 = f"{(Ub - Ua) / (Fa - Fb) + 0.0:.3g}" if Fa != Fb else "-"
            say(f" ratios of the arithmetic means over the seeds: flagged A/B = {r1}, unflagged B/A = {r2}, (unflagged B - A) / (flagged A - B) = {r3}")

        D = []; Mp = np.zeros((3, 3), dtype=np.int64)
        for s, t in pairs:
            M = joint(O[(o.a, s)], O[(o.b, t)]); Mp += M; D.append((f"s{s}-s{t}", M, derive(M)))
        dp = derive(Mp); rows = D + [("sum", Mp, dp)]
        say(f" sum = sum of the tables of the {npair} {pw}: {npair} x {nblk} = {npair * nblk} pair-blocks (a test block enters once per pair)")
        if o.detail:
            for tag, M, d in rows: table(M, o.a, o.b, tag)
        else: table(Mp, o.a, o.b, "sum")

        say(" (1) blocks flagged under A: their outcome under B")
        say(f"   {'pair':8s} {'A flagged':>9s}  {'B decoded':>19s}  {'B flagged':>19s}  {'B unflagged':>19s}   95% interval of the unflagged share")
        for tag, M, d in rows:
            lo, hi = wilson(d["F_U"], d["A_F"])
            say(f"   {tag:8s} {d['A_F']:9d}  {kp(d['F_S'], d['A_F'], 8)}  {kp(d['F_F'], d['A_F'], 8)}  {kp(d['F_U'], d['A_F'], 8)}"
                + (f"   [{fmt(100 * lo)}%, {fmt(100 * hi)}%]" if tag != "sum" and d["A_F"] else ""))
        say(" (2) wrong logical coset among outputs that reproduce the syndrome")
        say(f"   {'pair':8s} {'both reproduce':>14s} {'A wrong':>18s} {'B wrong':>18s} {'both':>6s} {'A only':>7s} {'B only':>7s} {'McNemar p':>10s}"
            f" | {'new under B':>11s} {'of these wrong':>18s} | {'lost under B':>12s}")
        for tag, M, d in rows:
            say(f"   {tag:8s} {d['common']:14d} {kp(d['cA'], d['common'], 7, 2)} {kp(d['cB'], d['common'], 7, 2)} {d['both']:6d} {d['onlyA']:7d} {d['onlyB']:7d} "
                + (f"{mcnemar(d['onlyA'], d['onlyB']):10.3g}" if tag != "sum" else f"{'':10s}")
                + f" | {d['new']:11d} {kp(d['F_U'], d['new'], 7, 2)} | {d['lost']:12d}")
        say("     both reproduce = neither decoder is flagged; new under B = flagged under A and not under B; lost under B = flagged under B and not under A")
        say(" (3) unflagged failures of B: outcome of the same blocks under A")
        say(f"   {'pair':8s} {'B unflagged':>11s}  {'A flagged':>19s}  {'A unflagged':>19s}  {'A decoded':>19s}")
        for tag, M, d in rows:
            say(f"   {tag:8s} {d['B_U']:11d}  {kp(d['F_U'], d['B_U'], 8)}  {kp(d['both'], d['B_U'], 8)}  {kp(d['onlyB'], d['B_U'], 8)}")
        say(" (4) counts: unflagged B - A = [A flagged, B unflagged] + [A decoded, B unflagged] - [A unflagged, B decoded] - [A unflagged, B flagged]")
        say(f"   {'pair':8s} {'flagged A':>9s} {'B':>7s} {'A - B':>7s}   {'unflagged A':>11s} {'B':>6s} {'B - A':>6s} = {'F>U':>5s} + {'S>U':>4s} - {'U>S':>4s} - {'U>F':>4s}   (B - A) / (A - B)")
        for tag, M, d in rows:
            red = d["A_F"] - d["B_F"]
            say(f"   {tag:8s} {d['A_F']:9d} {d['B_F']:7d} {red:7d}   {d['A_U']:11d} {d['B_U']:6d} {d['B_U'] - d['A_U']:6d} = {d['F_U']:5d} + {d['onlyB']:4d} - {d['onlyA']:4d} - {d['U_F']:4d}"
                + (f"   {(d['B_U'] - d['A_U']) / red + 0.0:.3g}" if red else ""))
        SUMMARY.append((ps, nblk, dp, [d for _, _, d in D]))
        RES[pv] = {"n": nblk, "chunks": used, "skipped": skipped, "pooled": Mp, "pairs": {tag: M for tag, M, _ in D}}

    if not RES: sys.exit(f"nothing to report: no chunk under {o.root} holds all {len(need)} requested decoders")
    say(); say(f"==== summary ({o.proto}): counts and shares from the sums over the {npair} {pw}; in brackets the range of the share over the pairs")
    if EMPTY: say(" rates without a complete chunk: " + "; ".join(EMPTY))
    say(" S1  blocks flagged under A: outcome under B (percent)")
    say(f"   {'p':>6s} {'blocks':>8s} {'A flagged':>10s}   {'decoded':>26s}   {'still flagged':>26s}   {'unflagged':>26s}")
    for ps, nblk, dp, per in SUMMARY:
        say(f"   {ps:>6s} {nblk:8d} {dp['A_F']:10d}   " + "   ".join(
            f"{pc(dp[k], dp['A_F']):>7s} {rg([(d[k], d['A_F']) for d in per]):>18s}" for k in ("F_S", "F_F", "F_U")))
    say("     blocks = test blocks per decoder; A flagged = sum over the pairs")
    say(" S2  wrong logical cosets among outputs that reproduce the syndrome (counts, percent)")
    say(f"   {'p':>6s} {'both reproduce':>14s}   {'A wrong':>8s} {'share':>7s} {'range':>18s}   {'B wrong':>8s} {'share':>7s} {'range':>18s}   {'A only':>7s} {'B only':>7s}"
        f"   {'new under B':>11s} {'wrong':>7s} {'share':>7s} {'range':>18s}   {'lost':>6s}")
    for ps, nblk, dp, per in SUMMARY:
        say(f"   {ps:>6s} {dp['common']:14d}   {dp['cA']:8d} {pc(dp['cA'], dp['common'], 2):>7s} {rg([(d['cA'], d['common']) for d in per], 2):>18s}"
            f"   {dp['cB']:8d} {pc(dp['cB'], dp['common'], 2):>7s} {rg([(d['cB'], d['common']) for d in per], 2):>18s}   {dp['onlyA']:7d} {dp['onlyB']:7d}"
            f"   {dp['new']:11d} {dp['F_U']:7d} {pc(dp['F_U'], dp['new'], 2):>7s} {rg([(d['F_U'], d['new']) for d in per], 2):>18s}   {dp['lost']:6d}")
    say("     both reproduce = neither decoder is flagged; A only, B only = wrong coset under one decoder only; new under B = flagged under A and not under B; lost = the reverse")
    say(" S3  unflagged failures of B: outcome of the same blocks under A (percent)")
    say(f"   {'p':>6s} {'B unflagged':>12s}   {'A flagged':>26s}   {'A unflagged':>26s}   {'A decoded':>26s}")
    for ps, nblk, dp, per in SUMMARY:
        say(f"   {ps:>6s} {dp['B_U']:12d}   " + "   ".join(
            f"{pc(dp[k], dp['B_U']):>7s} {rg([(d[k], d['B_U']) for d in per]):>18s}" for k in ("F_U", "both", "onlyB")))
    say(" S4  counts: unflagged B - A = F>U + S>U - U>S - U>F, and its ratio to the reduction of the flagged count")
    say(f"   {'p':>6s} {'flagged A':>10s} {'B':>8s} {'unflagged A':>12s} {'B':>7s} {'B - A':>7s} = {'F>U':>6s} + {'S>U':>5s} - {'U>S':>5s} - {'U>F':>5s}   {'ratio':>8s}  range")
    for ps, nblk, dp, per in SUMMARY:
        red = dp["A_F"] - dp["B_F"]; rr = [(d["B_U"] - d["A_U"]) / (d["A_F"] - d["B_F"]) + 0.0 for d in per if d["A_F"] != d["B_F"]]
        tail = ""
        if red and rr: tail = f"   {(dp['B_U'] - dp['A_U']) / red + 0.0:8.3g}  [{min(rr):.3g}, {max(rr):.3g}]" + ("" if len(rr) == len(per) else f" ({len(rr)} of {len(per)})")
        say(f"   {ps:>6s} {dp['A_F']:10d} {dp['B_F']:8d} {dp['A_U']:12d} {dp['B_U']:7d} {dp['B_U'] - dp['A_U']:7d} = {dp['F_U']:6d} + {dp['onlyB']:5d} - {dp['onlyA']:5d} - {dp['U_F']:5d}" + tail)

    dev, amp, bs = next(iter(SETT)); names = sorted(DN - {dev, "?"})
    say(); say(f"result files: device {dev}" + (f" ({', '.join(names)})" if names else "") + f", autocast {'float16' if amp else 'off'}, batch {bs}, torch {', '.join(sorted(TV))}"
               + ("   (CPU files: not the GPU float16 setting of the paper's test)" if dev == "cpu" else ""))
    if ODD: say(f"note: the sample seed of {len(ODD)} files is not round(p * 1e4) * 1000 + chunk number (first: {ODD[0]}); the pairing rests on the sample hash")
    for s in NOTES: say("note: " + s)
    if o.lowp and o.proto == "paper":
        if not os.path.isdir(o.lowp): say(f"cross-check: {o.lowp} not found, nothing was compared")
        else:
            say(f"cross-check with the rate files of the same chunks under {o.lowp} (bb_test_deg.py, separate runs on the same blocks):")
            say(f"  decoder-chunk items in this report {XC['items']}, rate files found {XC['found']}, compared {XC['n']}, with identical counts {XC['same']}")
            if XC["found"] == 0: say("  no rate file of the chunks used here was found: nothing was compared")
            if XC["skipped"]:
                say(f"  not compared ({len(XC['skipped'])}): " + "; ".join(f"{a} ({b})" for a, b in XC["skipped"][:6]) + (" ..." if len(XC["skipped"]) > 6 else ""))
            if XC["n"] != XC["same"]:
                say(f"  largest difference {XC['maxdiff']} blocks; files that differ (blocks): " + "; ".join(XC["bad"][:8]) + (" ..." if len(XC["bad"]) > 8 else ""))
                say("  Two GPU runs on the same blocks may differ in a few blocks: the message sums (index_add_ on CUDA) have no fixed order of")
                say("  accumulation and the forward pass runs in float16. The tables above use the per-block files only.")
    return RES, XC


def selftest():
    global QUIET
    import shutil, tempfile, types
    NS = types.SimpleNamespace; r = np.random.default_rng(0)
    # 1. the tabulation functions on a designed table
    M0 = np.array([[900, 3, 2], [50, 30, 5], [1, 4, 9]]); M1 = np.array([[800, 10, 6], [120, 40, 12], [3, 2, 11]])

    def spread(M):   # two outcome arrays with the joint table M, in random order
        oa = np.concatenate([np.full(M[i, j], i) for i in range(3) for j in range(3)])
        ob = np.concatenate([np.full(M[i, j], j) for i in range(3) for j in range(3)])
        perm = r.permutation(len(oa)); return oa[perm], ob[perm]

    def enc(oc):   # outcome -> stored arrays; the logical bit of a flagged block is random (it must be ignored)
        f = oc == 1; return {"flag": f, "logi": (oc == 2) | (f & (r.random(len(oc)) < 0.5))}
    oa, ob = spread(M0); za, zb = enc(oa), enc(ob)
    assert (outcome(za, "paper") == oa).all() and (outcome(zb, "paper") == ob).all()
    M = joint(outcome(za, "paper"), outcome(zb, "paper")); assert (M == M0).all(), M
    d = derive(M)
    assert (d["A_F"], d["F_S"], d["F_F"], d["F_U"]) == (85, 50, 30, 5) and d["B_F"] == 37 and (d["A_U"], d["B_U"]) == (14, 16)
    assert (d["common"], d["cA"], d["cB"], d["both"], d["onlyA"], d["onlyB"]) == (912, 10, 11, 9, 1, 2)
    assert (d["new"], d["lost"], d["U_F"], d["S_F"]) == (55, 7, 4, 3)
    lo, hi = wilson(5, 85); assert abs(lo - 0.02537) < 2e-4 and abs(hi - 0.13039) < 2e-4, (lo, hi)
    assert wilson(0, 7)[0] == 0.0 and wilson(7, 7)[1] == 1.0
    assert abs(mcnemar(1, 2) - 1.0) < 1e-12 and abs(mcnemar(0, 5) - 0.0625) < 1e-12 and abs(mcnemar(2, 9) - 0.06543) < 1e-5

    def mc_ref(b, c):   # the same p value written as the plain binomial sum
        n = b + c
        return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)
    for b in range(13):
        for c in range(13): assert mcnemar(b, c) == mc_ref(b, c), (b, c)
    for b, c in ((200, 260), (37, 1500), (1500, 1700), (0, 3000), (700, 700)): assert mcnemar(b, c) == mc_ref(b, c), (b, c)
    assert (fmt(0), fmt(-0.0), fmt(0.0123), fmt(0.5), fmt(12.345), fmt(1.096, 2), fmt(0.00034, 2)) == ("0.0", "0.0", "0.012", "0.5", "12.3", "1.10", "0.00034")
    assert (pc(1, 100000, 2), pc(5, 85), pc(3, 0)) == ("0.001", "5.9", "-")
    assert (rg([]), rg([(1, 0)]), rg([(1, 0), (1, 4)]), rg([(1, 4), (1, 2)])) == ("[-]", "[-]", "[25.0, 25.0] (1 of 2)", "[25.0, 50.0]")

    tmp = tempfile.mkdtemp(prefix="pair_selftest_")
    try:
        root, lowp = os.path.join(tmp, "pair"), os.path.join(tmp, "lowp"); arms, seeds = ("tA", "tB"), ("0", "1")
        T = {}     # (proto, rate, arm, seed) -> list of outcome arrays of the complete chunks

        def draw(n, pf, pu): x = r.random(n); return np.where(x < pf, 1, np.where(x < pf + pu, 2, 0))

        def write(rt, ps, c, arm, sd, n, sha, complete=False, oc=None, drop=None, **kw):
            pf, pu = (0.3, 0.05) if arm == "tA" else (0.1, 0.1)
            op, ol, of = (oc, oc, oc) if oc is not None else (draw(n, pf, pu), draw(n, pf, pu), draw(n, pf, pu))
            dd = os.path.join(rt, f"p{ps}", f"c{c:03d}"); os.makedirs(dd, exist_ok=True); b = os.path.join(dd, base(arm, sd, "best") + "_200itr_blocks")
            flag = op == 1; logi = (op == 2) | (flag & (r.random(n) < 0.5)); fl = ol == 1; ll = (ol == 2) | (fl & (r.random(n) < 0.5))
            np.savez_compressed(b + ".npz", flag=flag, logi=logi, flag_last=fl, logi_last=ll, logi_first=(of == 2),
                                first_ok=np.where(of == 1, -1, r.integers(0, 200, n)).astype(np.int16),
                                minitr=r.integers(0, 200, -(-n // 128)).astype(np.int16), wt=np.zeros(n, np.int16))
            cnt = {"logical": int(logi.sum()), "flagged": int(flag.sum()), "total": int((logi | flag).sum()), "unflagged": int((logi & ~flag).sum())}
            meta = {"args": {"n_iters": 200, "batch_size": 128}, "p": float(ps), "n_test": n, "seed": int(round(float(ps) * 1e4)) * 1000 + c, "sample_sha1": sha,
                    "device": "cuda", "device_name": "test device", "amp": True, "torch": "0", "counts": cnt}
            for k, v in kw.items():
                if k in ("n_iters", "batch_size"): meta["args"][k] = v
                else: meta[k] = v
            if drop: del meta[drop]
            with open(b + ".json", "w") as f: json.dump(meta, f)
            if complete:
                for proto, x in (("paper", op), ("last", ol), ("first", of)): T.setdefault((proto, float(ps), arm, sd), []).append(x)
            return cnt

        def loop(xa, xb):   # joint table counted by a plain loop
            one = np.zeros((3, 3), int)
            for x, y in zip(xa.tolist(), xb.tolist()): one[x][y] += 1
            return one

        def opt(rt, **kw):
            return NS(**{**dict(root=rt, a="tA", b="tB", seeds=list(seeds), pairs="same", proto="paper", p=None, which="best", iters=200, lowp="", detail=False), **kw})

        def run(o): LINES.clear(); res = report(o); return res[0], res[1], list(LINES)

        def stops(o, text):
            try: report(o)
            except SystemExit as e:
                assert text in str(e), str(e); return
            raise AssertionError(f"the report did not stop ({text})")
        QUIET = True

        # 2. the whole report on constructed files, against tables counted by a plain loop
        cnts = {}
        for ps, chunks in (("0.05", ((1, 300), (2, 200))), ("0.10", ((1, 257),))):
            for c, n in chunks:
                for arm in arms:
                    for sd in seeds: cnts[(ps, c, arm, sd)] = write(root, ps, c, arm, sd, n, f"sha-{ps}-{c}", complete=True)
        write(root, "0.10", 2, "tA", "0", 100, "sha-x")                            # incomplete chunk: one decoder only
        os.makedirs(os.path.join(root, "pre_gpu1")); os.makedirs(os.path.join(root, ".locks"))      # not rate directories
        shutil.copytree(os.path.join(root, "p0.05", "c001"), os.path.join(root, "p0.05", "c001_bak"))   # not a chunk directory
        dd = os.path.join(lowp, "p0.050", "c001"); os.makedirs(dd)                  # rate files for the cross-check, under another spelling of the rate
        for arm, sd, shift, sseed in (("tA", "0", 0, 500001), ("tA", "1", 1, 500001), ("tB", "0", 0, 7)):   # equal counts, one block off, another sample seed
            c = cnts[("0.05", 1, arm, sd)]
            with open(os.path.join(dd, base(arm, sd, "best") + "_200itr.json"), "w") as f:
                json.dump({"args": {"seed": sseed, "n_test": 300, "batch_size": 128},
                           "rows": [[0.05, c["logical"] / 300, (c["flagged"] + shift) / 300, c["total"] / 300, 0, 0]]}, f)
        for proto in ("paper", "last", "first"):
            for pm in ("same", "all"):
                RES, XC, L = run(opt(root, pairs=pm, proto=proto, lowp=lowp, detail=(pm == "all")))
                assert sorted(RES) == [0.05, 0.1] and RES[0.05]["n"] == 500 and RES[0.1]["n"] == 257 and RES[0.1]["chunks"] == ["c001"] and len(RES[0.1]["skipped"]) == 1
                for pv in RES:
                    want = np.zeros((3, 3), int)
                    for s in seeds:
                        for t in (seeds if pm == "all" else (s,)):
                            one = loop(np.concatenate(T[(proto, pv, "tA", s)]), np.concatenate(T[(proto, pv, "tB", t)]))
                            assert (RES[pv]["pairs"][f"s{s}-s{t}"] == one).all(); want += one
                    assert (RES[pv]["pooled"] == want).all() and want.sum() == RES[pv]["n"] * (4 if pm == "all" else 2)
                txt = "\n".join(L)
                assert "note: p = 0.05: entries not used: c001_bak" in txt and "==== p = 0.05   blocks per decoder 500 (chunks c001 c002)" in txt
                assert ("every decoder enters several pairs" in txt) == (pm == "all") and "result files: device cuda (test device), autocast float16, batch 128" in txt
                if proto == "paper":
                    assert (XC["items"], XC["found"], XC["n"], XC["same"], XC["maxdiff"]) == (12, 3, 2, 1, 1) and XC["skipped"] == [("p0.05/c001 tB seed 0", "another sample seed")], XC
                    assert "rate files found 3, compared 2, with identical counts 1" in txt and "p0.05/c001 tA seed 1: 1" in txt
                else: assert XC["items"] == 0 and "cross-check" not in txt
        RES, XC, L = run(opt(root, p=[0.1], lowp=lowp)); assert sorted(RES) == [0.1] and (XC["items"], XC["found"]) == (4, 0)
        assert any("no rate file of the chunks used here was found" in s for s in L)
        _, _, L = run(opt(root, lowp=os.path.join(tmp, "none"))); assert any("not found, nothing was compared" in s for s in L)

        # 3. a designed case: every number of the printed lines
        root3 = os.path.join(tmp, "designed"); (a0, b0), (a1, b1) = spread(M0), spread(M1)
        for arm, sd, oc in (("dA", "0", a0), ("dB", "0", b0), ("dA", "1", a1), ("dB", "1", b1)): write(root3, "0.07", 1, arm, sd, 1004, "sha-d", oc=oc)
        for proto in ("paper", "last", "first"):
            RES, _, L = run(opt(root3, a="dA", b="dB", proto=proto, detail=True))
            assert (RES[0.07]["pairs"]["s0-s0"] == M0).all() and (RES[0.07]["pairs"]["s1-s1"] == M1).all() and (RES[0.07]["pooled"] == M0 + M1).all()

            def nums(sec, tag):   # the numbers on the first line with this tag after the line that starts with sec
                i = next(i for i, s in enumerate(L) if s.startswith(sec))
                s = next(s for s in L[i + 1:] if s.split()[:1] == [tag])
                return [float(x) for x in re.findall(r"-?\d+\.?\d*(?:e-?\d+)?", s.split(None, 1)[1])]
            assert nums(" (1)", "s0-s0") == [85, 50, 58.8, 30, 35.3, 5, 5.9, 2.5, 13.0], nums(" (1)", "s0-s0")
            assert nums(" (1)", "s1-s1")[:7] == [172, 120, 69.8, 40, 23.3, 12, 7.0] and nums(" (1)", "sum") == [257, 170, 66.1, 70, 27.2, 17, 6.6]
            assert nums(" (2)", "s0-s0") == [912, 10, 1.10, 11, 1.21, 9, 1, 2, 1, 55, 5, 9.09, 7], nums(" (2)", "s0-s0")
            assert nums(" (2)", "s1-s1") == [820, 14, 1.71, 17, 2.07, 11, 3, 6, 0.508, 132, 12, 9.09, 12], nums(" (2)", "s1-s1")
            assert nums(" (2)", "sum") == [1732, 24, 1.39, 28, 1.62, 20, 4, 8, 187, 17, 9.09, 19], nums(" (2)", "sum")
            assert nums(" (3)", "s0-s0") == [16, 5, 31.2, 9, 56.2, 2, 12.5] and nums(" (3)", "s1-s1") == [29, 12, 41.4, 11, 37.9, 6, 20.7]
            assert nums(" (3)", "sum") == [45, 17, 37.8, 20, 44.4, 8, 17.8]
            assert nums(" (4)", "s0-s0") == [85, 37, 48, 14, 16, 2, 5, 2, 1, 4, 0.0417], nums(" (4)", "s0-s0")
            assert nums(" (4)", "s1-s1") == [172, 52, 120, 16, 29, 13, 12, 6, 3, 2, 0.108] and nums(" (4)", "sum") == [257, 89, 168, 30, 45, 15, 17, 8, 4, 6, 0.0893]
            s = next(s for s in L if s.startswith(" ratios of the arithmetic means"))
            assert s.endswith("flagged A/B = 2.89, unflagged B/A = 1.5, (unflagged B - A) / (flagged A - B) = 0.0893"), s
            assert nums(" S1", "0.07") == [1004, 257, 66.1, 58.8, 69.8, 27.2, 23.3, 35.3, 6.6, 5.9, 7.0], nums(" S1", "0.07")
            assert nums(" S2", "0.07") == [1732, 24, 1.39, 1.10, 1.71, 28, 1.62, 1.21, 2.07, 4, 8, 187, 17, 9.09, 9.09, 9.09, 19], nums(" S2", "0.07")
            assert nums(" S3", "0.07") == [45, 37.8, 31.2, 41.4, 44.4, 37.9, 56.2, 17.8, 12.5, 20.7], nums(" S3", "0.07")
            assert nums(" S4", "0.07") == [257, 89, 30, 45, 15, 17, 8, 4, 6, 0.0893, 0.0417, 0.108], nums(" S4", "0.07")
            assert any(s.startswith(" dA seed 1") and "1.713e-01 [   172]" in s and "1.594e-02 [    16]" in s for s in L)
            assert any("sum = sum of the tables of the 2 pairs: 2 x 1004 = 2008 pair-blocks" in s for s in L)

        # 4. one arm against itself, and the inputs that must stop the report
        stops(opt(root, b="tA"), "--pairs all"); stops(opt(root, seeds=["0", "0"]), "listed twice"); stops(opt(root, p=[0.2]), "no directory for this rate")
        stops(opt(root, b="tA", pairs="all", seeds=["0"]), "at least two seeds")
        RES, _, L = run(opt(root, b="tA", pairs="all"))
        for pv in RES:
            assert list(RES[pv]["pairs"]) == ["s0-s1"] and RES[pv]["pooled"].sum() == RES[pv]["n"]
            assert (RES[pv]["pooled"] == loop(np.concatenate(T[("paper", pv, "tA", "0")]), np.concatenate(T[("paper", pv, "tA", "1")]))).all()
        assert sum(s.startswith(" tA seed ") for s in L) == 4 and not any(s.startswith(" ratios of the arithmetic means") for s in L)
        assert any("sum of the tables of the 1 pair:" in s for s in L) and any(s.startswith("A and B = two different seeds of tA") for s in L)

        def fresh(name, ps="0.05", n=60, **kw):   # a root with one complete chunk of the four decoders
            rt = os.path.join(tmp, name)
            for arm in arms:
                for sd in seeds: write(rt, ps, 1, arm, sd, n, "sha-" + name, **kw)
            return rt
        redo = lambda rt, **kw: write(rt, "0.05", 1, "tB", "1", 60, "sha-" + os.path.basename(rt), **kw)     # rewrites one decoder of the chunk
        fjs = lambda rt: os.path.join(rt, "p0.05", "c001", base("tB", "1", "best") + "_200itr_blocks.json")
        rt = fresh("ok"); RES, _, L = run(opt(rt)); assert RES[0.05]["n"] == 60 and not any(s.startswith("note:") for s in L)
        rt = fresh("dup")
        for arm in arms:
            for sd in seeds: write(rt, "0.05", 2, arm, sd, 60, "sha-dup")
        stops(opt(rt), "holds the same blocks as")
        rt = fresh("hash"); write(rt, "0.05", 1, "tB", "1", 60, "sha-other"); stops(opt(rt), "did not see the same blocks")
        rt = fresh("dev"); redo(rt, device="cpu", amp=False); stops(opt(rt), "not made with one setting")
        rt = fresh("bs"); redo(rt, batch_size=64); stops(opt(rt), "not made with one setting")
        rt = fresh("rate"); redo(rt, p=0.06); stops(opt(rt), "lies in the directory of p = 0.05")
        rt = fresh("iters"); redo(rt, n_iters=30); stops(opt(rt), "iterations and --iters is 200")
        rt = fresh("chk"); redo(rt, check={"match": True, "fields_match": False}); stops(opt(rt), "the check stored in this file failed")
        rt = fresh("chk2"); redo(rt, check={"match": True, "fields_match": True}); RES, _, _ = run(opt(rt)); assert RES[0.05]["n"] == 60
        rt = fresh("old"); redo(rt, drop="device"); stops(opt(rt), "not written by the current bb_test_pair.py")
        rt = fresh("npz"); os.remove(fjs(rt)[:-5] + ".npz"); stops(opt(rt), "is missing although its .json file exists")
        rt = fresh("trunc"); open(fjs(rt), "w").close(); stops(opt(rt), "cannot be read as a result file")
        rt = fresh("cnt"); redo(rt, counts={"logical": 0, "flagged": 0, "total": 0, "unflagged": 0}); stops(opt(rt), "do not fit the per-block arrays")
        rt = fresh("part"); os.remove(fjs(rt)); stops(opt(rt), "nothing to report")
        rt = fresh("two"); os.makedirs(os.path.join(rt, "p0.050")); stops(opt(rt), "two directories for the same rate")
        rt = fresh("cc"); os.makedirs(os.path.join(rt, "p0.05", "c1")); stops(opt(rt), "two directories for the same chunk number")
        rt = fresh("seed", seed=77); RES, _, L = run(opt(rt))
        assert any(s.startswith("note: the sample seed of 4 files is not round(p * 1e4) * 1000 + chunk number") for s in L)
        rt = fresh("p3", ps="0.045"); RES, _, L = run(opt(rt)); assert sorted(RES) == [0.045]
        assert any(s.startswith("==== p = 0.045   blocks per decoder 60") for s in L) and sum(s.split()[:1] == ["0.045"] for s in L) == 4
        rt = fresh("cpu", device="cpu", device_name="cpu", amp=False); _, _, L = run(opt(rt))
        assert any(s.startswith("result files: device cpu, autocast off, batch 128") and "CPU files" in s for s in L)
        rt = fresh("e1"); write(rt, "0.06", 1, "tA", "0", 60, "sha-e1b"); RES, _, L = run(opt(rt)); assert sorted(RES) == [0.05]
        assert any(s.startswith(" rates without a complete chunk: 0.06 (incomplete: c001 (1 of 4))") for s in L)
    finally:
        QUIET = False; LINES.clear(); shutil.rmtree(tmp)
    print("selftest OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results_pair")
    ap.add_argument("--a", default="sine_dense_astra", help="arm A (rows)"); ap.add_argument("--b", default="boxplus_dense", help="arm B (columns)")
    ap.add_argument("--seeds", nargs="+", default=["0", "1", "2"]); ap.add_argument("--pairs", choices=["same", "all"], default="same")
    ap.add_argument("--proto", choices=["paper", "last", "first"], default="paper")
    ap.add_argument("--p", nargs="+", type=float, default=None, help="rates to report (default: all found)")
    ap.add_argument("--which", default="best"); ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--lowp", default="results_deg_lowp", help="rate files of the same chunks from run_eval_lowp.sh, for a cross-check ('' = skip)")
    ap.add_argument("--detail", action="store_true"); ap.add_argument("--out", default=""); ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest(); sys.exit(0)
    report(args)
    if args.out:
        with open(args.out, "w") as f: f.write("\n".join(LINES) + "\n")
        print("[saved]", args.out)
