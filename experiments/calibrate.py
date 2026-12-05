"""
Offline calibration of the query plan from one traced walk per practice
query.  A walk with width L takes exactly the first steps of the walk with
any larger width (with the same leaf-table setting), so one trace at the
largest width gives, for every L and every stopping rule, the vectors scored
and the bytes spent at the moment that search stops; gated refinement and
the boundary re-rank are then applied offline.

Stopping rules (the earliest one ends the walk):
  * width:    the candidate taken is no longer among the L best (always on);
  * patience: no newly scored vector has entered the 30 best navigation
              scores for max(P0, beta * L, rho * t_last) steps;
  * margin:   the candidate taken scores more than delta below the 10th best.

collect writes one file per query into the --cache directory and skips the
queries already there, so an interrupted run resumes.

    python experiments/calibrate.py collect --db ... --index ... --queries ... --truth ... \
        --max-width 8192 --deep 1 --cache data/traces_deep
    python experiments/calibrate.py simulate --index ... --off data/traces_flat \
        --on data/traces_deep --out data/calibration.json

knobs replays the plan set in vec_db.py at many widths on traced query sets
and writes evaluate.py's sweep format, for choose_knobs.py:

    python experiments/calibrate.py knobs --index ... --off data/traces_tune_flat \
        --on data/traces_tune_deep --out data/sweep_tune.json
"""
import argparse
import hashlib
import heapq
import itertools
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool

import importlib.util

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "v12_vec_db_for_calibration", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "vec_db.py"))
V = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(V)

TARGETS = (0.75, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99)
WIDTHS = (128, 160, 192, 224, 256, 320, 384, 448, 512, 640, 768, 896, 1024, 1280, 1536, 1792,
          2048, 2560, 3072, 4096, 5120, 6144, 8192, 10240, 12288, 16384)
PATIENCE = [None, (2.0, 400, 0.25), (1.5, 400, 0.25), (1.25, 400, 0.25), (1.0, 400, 0.25),
            (1.5, 200, 0.25), (1.25, 200, 0.25), (1.5, 400, 0.125), (1.25, 300, 0.125)]   # (rho, P0, beta)
MARGIN_STOPS = [None, 0.25, 0.2, 0.18, 0.16, 0.14]
REFINE_MARGINS = [None, 0.16, 0.14, 0.12, 0.1, 0.09, 0.08]
RERANK_MARGINS = [0.01, 0.015, 0.02, 0.025, 0.03]
DEEP_WIDTHS = [0, 1024, 2048, 4096, 8192, None]          # None: leaf table never used
UNIT = 1 + 100 / 256                                       # cost of one byte read and compared


def collect(args):
    V.PATIENCE_TOP = 0
    V.STOP_MODEL_WIDTH = None
    V.NARROW_STOP_MISS = None
    V.HALF_MARGIN = None
    V.STAGE_BYTES = None
    V.STOP_MARGIN = None
    V.DEEP_WIDTH = 0 if args.deep else 1 << 40
    X = np.memmap(args.db, dtype=np.float32, mode="r").reshape(-1, V.DIMENSION)
    n = X.shape[0]
    Q = np.fromfile(args.queries, dtype=np.float32).reshape(-1, V.DIMENSION)[:args.n]
    Q = Q / np.linalg.norm(Q, axis=1, keepdims=True)
    T = np.load(args.truth)[:args.n, :10]
    reader = V._DiskReader()
    hdr = V._read_header(reader, args.index)
    reader.close()
    ref_m, ref_bits = hdr["ref_m"], hdr["ref_bits"]
    ref_bytes = ref_m * ref_bits // 8
    with open(os.path.join(args.index, V.REF_CODEBOOK_FILE), "rb") as f:
        ref_cb = V._decode_codebook(f.read(), ref_m, ref_bits)
    ref_codes = np.memmap(os.path.join(args.index, V.REF_CODES_FILE), dtype=np.uint8, mode="r").reshape(n, ref_bytes)
    sq8_scale = np.fromfile(os.path.join(args.index, V.SQ8_SCALE_FILE), dtype=np.float32)
    sq8_fd = os.open(os.path.join(args.index, V.SQ8_FILE), os.O_RDONLY)
    id_map = np.memmap(os.path.join(args.index, V.ID_MAP_FILE), dtype="<u4", mode="r")
    os.makedirs(args.cache, exist_ok=True)
    shard, shards = (int(x) for x in getattr(args, "shard", "0/1").split("/"))
    _save_cache(os.path.join(args.cache, "meta.npz"), truth=T, query_count=len(Q), deep=int(args.deep),
                max_width=args.max_width, header_bytes=os.path.getsize(os.path.join(args.index, V.HEADER_FILE)),
                db=os.path.abspath(args.db), index=os.path.abspath(args.index))
    db_fd = os.open(args.db, os.O_RDONLY)
    pool = ThreadPoolExecutor(8)
    t0 = time.time()
    for i, q in enumerate(Q):
        if i % shards != shard or os.path.exists(os.path.join(args.cache, f"q{i}.npz")):
            continue
        reader = V._DiskReader()
        trace = []
        ids, nav, d = V._graph_walk(reader, args.index, q, args.max_width, 10, hdr, trace)
        trace.append((-np.inf, len(ids), reader.bytes_read, d, 0))
        reader.close()
        order = np.argsort(ids)
        refined = np.empty(ids.size, dtype=np.float32)
        exact = np.empty(ids.size, dtype=np.float32)
        refined[order] = nav[order] + V._adc_scores(V._lookup_table(ref_cb, q[hdr["perm_ref"]]),
                                                    np.asarray(ref_codes[ids[order]]), ref_bits)
        db_rows = np.empty(ids.size, dtype=np.int64)
        db_rows[order] = np.asarray(id_map[ids[order]])
        extra = {}
        if args.exact:
            vectors = fetch_rows(db_fd, db_rows[order], pool)
            exact[order] = (vectors @ q) / np.linalg.norm(vectors, axis=1)
            int8 = np.empty(ids.size, dtype=np.float32)
            int8[order] = fetch_rows(sq8_fd, ids[order], pool, dtype=np.int8).astype(np.float32) @ (q * sq8_scale)
            extra = {"exact": exact, "int8": int8}
        part = os.path.join(args.cache, f"q{i}.part.npz")
        np.savez(part, ids=ids.astype(np.int32), rows=db_rows.astype(np.int32), nav=nav, refined=refined, query=q,
                 steps=np.array(trace, dtype=np.float64), **extra)
        os.replace(part, os.path.join(args.cache, f"q{i}.npz"))
        if i % 25 == 0:
            print(f"traced {i + 1}/{len(Q)} (scored {ids.size:,}, steps {len(trace):,}, "
                  f"{time.time() - t0:.0f}s)", flush=True)
    pool.shutdown()
    os.close(db_fd)
    os.close(sq8_fd)


def fetch_rows(fd, ids, pool, dtype=np.float32, parts=8):
    """Rows `ids` of a file of DIMENSION-wide rows, read with parallel preads
    (scattered reads are bound by the disk's queue depth, not one thread)."""
    out = np.empty((ids.size, V.DIMENSION), dtype=dtype)
    row = V.DIMENSION * np.dtype(dtype).itemsize

    def work(lo, hi):
        for j in range(lo, hi):
            out[j] = np.frombuffer(os.pread(fd, row, int(ids[j]) * row), dtype=dtype)

    bounds = np.linspace(0, ids.size, parts + 1).astype(int)
    list(pool.map(work, bounds[:-1], bounds[1:]))
    return out


def rank_above(nav, n_before, popped, block=4096):
    """For every step, how many of the vectors scored before it score above
    the candidate taken."""
    out = np.zeros(popped.size, dtype=np.int64)
    for b in range(nav.size // block):
        full = n_before >= (b + 1) * block
        if full.any():
            s = np.sort(nav[b * block:(b + 1) * block])
            out[full] += block - np.searchsorted(s, popped[full], side="right")
    base = (n_before // block) * block
    for t in np.flatnonzero(n_before > base):
        out[t] += np.count_nonzero(nav[base[t]:n_before[t]] > popped[t])
    return out


def stream_stats(nav, n_before, k_patience=30, k_stop=10):
    """Steps at which a newly scored vector entered the k_patience best
    scores, and the k_stop-th best score before every step."""
    lead, tops, events = [], [], []
    kth = np.full(n_before.size, -np.inf)
    step = 0
    n0 = int(n_before[0])
    for i, s in enumerate(nav.tolist()):
        while step < n_before.size and n_before[step] <= i:
            if len(tops) >= k_stop:
                kth[step] = tops[0]
            step += 1
        if len(lead) < k_patience or s > lead[0]:
            (heapq.heappush if len(lead) < k_patience else heapq.heapreplace)(lead, s)
            if i >= n0 and (not events or events[-1] != step - 1):
                events.append(step - 1)
        if len(tops) < k_stop or s > tops[0]:
            (heapq.heappush if len(tops) < k_stop else heapq.heapreplace)(tops, s)
    while step < n_before.size:
        kth[step] = tops[0] if len(tops) >= k_stop else -np.inf
        step += 1
    return np.array(events, dtype=np.int64), kth


def patience_stop(events, n_steps, rho, p0):
    t = np.arange(n_steps)
    t_last = np.zeros(n_steps, dtype=np.int64)
    if events.size:
        idx = np.searchsorted(events, t, side="left") - 1
        t_last = np.where(idx >= 0, events[np.maximum(idx, 0)], 0)
    ok = (t - t_last) >= np.maximum(p0, rho * t_last)
    return int(np.argmax(ok)) if ok.any() else n_steps - 1


def first(mask):
    return int(np.argmax(mask)) if mask.any() else mask.size - 1


_DATA = {}


def load_set(path, index):
    """Makes the trace directory written by collect() the one simulate_query()
    reads.  Returns the number of queries traced and the largest width."""
    size = lambda name: os.path.getsize(os.path.join(index, name))
    reader = V._DiskReader()
    hdr = V._read_header(reader, index)
    reader.close()
    meta = np.load(os.path.join(path, "meta.npz"))
    nq = 0
    while nq < int(meta["query_count"]) and os.path.exists(os.path.join(path, f"q{nq}.npz")):
        nq += 1
    _DATA.clear()
    _DATA.update(dir=path, truth=meta["truth"], index=index)
    _DATA.update(db=str(meta["db"]), sq8=os.path.join(index, V.SQ8_FILE), sq8r=os.path.join(index, V.SQ8R_FILE),
                 sq8_scale=np.fromfile(os.path.join(index, V.SQ8_SCALE_FILE), dtype=np.float32),
                 fine_scale=np.fromfile(os.path.join(index, V.SQ8R_SCALE_FILE), dtype=np.float32))
    _DATA["fixed"] = {"header": int(meta["header_bytes"]), "ref": size(V.REF_CODEBOOK_FILE) * UNIT,
                      "ref_unit": hdr["ref_m"] * hdr["ref_bits"] // 8 * UNIT, "sq8": size(V.SQ8_SCALE_FILE) * UNIT,
                      "sq8r": size(V.SQ8R_SCALE_FILE) * UNIT, "half": hdr["nav_m"] * hdr["nav_bits"] // 16 * UNIT,
                      "stop_model": size(V.STOP_MODEL_FILE)}       # read, never compared
    with open(os.path.join(index, V.STOP_MODEL_FILE), "rb") as f:
        _DATA["stop_model_key"] = hashlib.sha1(f.read()).hexdigest()[:12]
    reader = V._DiskReader()
    _DATA["stop_model"] = V._read_stop_model(reader, os.path.join(index, V.STOP_MODEL_FILE))
    reader.close()
    return nq, int(meta["max_width"])


_FDS = {}


class _Rescorer:
    """Exact and int8 scores and residual-layer rows of traced vectors,
    read when the replay first needs them (only candidates near the top-k
    boundary ever are)."""

    def __init__(self, q, ids, rows):
        self.q, self.ids, self.rows, self.known = q, ids, rows, {}

    def __call__(self, sel):
        todo = [j for j in sel.tolist() if j not in self.known]
        if todo:
            for p in (_DATA["db"], _DATA["sq8"], _DATA["sq8r"]):
                if p not in _FDS:
                    _FDS[p] = os.open(p, os.O_RDONLY)
            db_fd, sq8_fd, sq8r_fd = _FDS[_DATA["db"]], _FDS[_DATA["sq8"]], _FDS[_DATA["sq8r"]]
            rows = np.stack([np.frombuffer(os.pread(db_fd, V.ROW_BYTES, int(self.rows[j]) * V.ROW_BYTES),
                                           dtype=np.float32) for j in todo])
            sq = np.stack([np.frombuffer(os.pread(sq8_fd, V.DIMENSION, int(self.ids[j]) * V.DIMENSION),
                                         dtype=np.int8) for j in todo])
            res = np.stack([np.frombuffer(os.pread(sq8r_fd, V.DIMENSION, int(self.ids[j]) * V.DIMENSION),
                                          dtype=np.int8) for j in todo])
            exact = V._exact_scores(rows, self.q)
            int8 = V._int8_scores(sq, self.q, _DATA["sq8_scale"])
            self.known.update(zip(todo, zip(exact.tolist(), int8.tolist(), res)))
        got = [self.known[j] for j in sel.tolist()]
        exact = np.array([g[0] for g in got], dtype=np.float64)
        int8 = np.array([g[1] for g in got], dtype=np.float64)
        res = np.array([g[2] for g in got], dtype=np.int8).reshape(-1, V.DIMENSION)
        return exact, int8, res


def checkpoint_inputs(nav, n_before, popped):
    """Checkpoint steps of a traced walk and the learned stop's inputs at
    each, from the same _StopState the search keeps (a vector scored before
    pop t was scored while expanding the candidate taken at t - 1)."""
    n0 = int(n_before[0])
    scores_list = nav.tolist()
    state = V._StopState(scores_list[:n0])
    steps, inputs = [], []
    i = n0
    for t in range(popped.size):
        if not np.isfinite(popped[t]):            # the row closing a walk that ran dry
            break
        while i < n_before[t]:
            state.add(scores_list[i], t - 1)
            i += 1
        if t % V.STOP_EVERY == 0:
            steps.append(t)
            inputs.append(state.inputs(t, int(n_before[t]), float(popped[t])))
    return np.array(steps, dtype=np.int64), inputs


def learned_scores(nav, n_before, popped, model=None):
    """Checkpoint steps of a traced walk and the learned stop's log-odds at
    each (default model: the one of the loaded index)."""
    steps, inputs = checkpoint_inputs(nav, n_before, popped)
    x = np.array(inputs, dtype=np.float64).reshape(len(inputs), -1)
    return steps, V._stop_scores(model or _DATA["stop_model"], x)


def load_cross_fit(prefix):
    """Replays every query with the model fitted on the other half of the
    queries (stopping.py export writes prefix.fold0, prefix.fold1 and
    prefix.folds.npy); the cost still counts the index's model."""
    _DATA["fold"] = np.load(prefix + ".folds.npy")
    _DATA["fold_models"], _DATA["fold_keys"] = [], []
    for f in (0, 1):
        with open(f"{prefix}.fold{f}", "rb") as fh:
            _DATA["fold_keys"].append(hashlib.sha1(fh.read()).hexdigest()[:12])
        reader = V._DiskReader()
        _DATA["fold_models"].append(V._read_stop_model(reader, f"{prefix}.fold{f}"))
        reader.close()


def cached_learned_scores(i, nav, n_before, popped):
    """learned_scores() of traced query i, kept next to the traces per model."""
    model, model_key = _DATA["stop_model"], _DATA["stop_model_key"]
    if "fold" in _DATA:
        f = int(_DATA["fold"][i])
        model, model_key = _DATA["fold_models"][f], _DATA["fold_keys"][f]
    key = hashlib.sha1(repr((model_key, V.STOP_EVERY)).encode())
    path = os.path.join(_DATA["dir"], f"learned_{key.hexdigest()[:12]}", f"q{i}.npz")
    st = os.stat(os.path.join(_DATA["dir"], f"q{i}.npz"))
    stamp = np.array([st.st_size, st.st_mtime_ns])
    if os.path.exists(path):
        d = np.load(path)
        if np.array_equal(d["stamp"], stamp):
            return d["steps"], d["scores"]
    steps, scores = learned_scores(nav, n_before, popped, model)
    _save_cache(path, steps=steps, scores=scores, stamp=stamp)
    return steps, scores


def count_above(values, prefix, x, block=1024):
    """For every k: how many of values[:prefix[k]] exceed x[k] (prefix is
    non-decreasing)."""
    out = np.zeros(x.size, dtype=np.int64)
    for b in range(values.size // block):
        sel = prefix >= (b + 1) * block
        if not sel.any():
            break
        s = np.sort(values[b * block:(b + 1) * block])
        out[sel] += block - np.searchsorted(s, x[sel], side="right")
    base = (prefix // block) * block
    starts = np.flatnonzero(np.r_[True, prefix[1:] != prefix[:-1]])
    for a, e in zip(starts, np.r_[starts[1:], prefix.size]):
        if prefix[a] > base[a]:
            seg = values[base[a]:prefix[a]]
            out[a:e] += (seg[None, :] > x[a:e, None]).sum(axis=1)
    return out


def _save_cache(path, **arrays):
    """Writes a cache file whole or not at all, so a replay running at the
    same time never reads half of one."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    part = f"{path[:-len('.npz')]}.{os.getpid()}.part.npz"
    np.savez(part, **arrays)
    os.replace(part, path)


def half_ranks(i, d, nav, n_before, margin):
    """For every vector scored in the walk of traced query i: how many
    vectors scored before its expansion score above its first-half guess
    plus `margin` (it is skipped at every width up to that count), and how
    many above its own score (it would have joined the candidate list at
    widths above that count).  Cached next to the traces."""
    key = hashlib.sha1(repr((V.HALF_SLOPE, V.HALF_BIAS, margin)).encode()).hexdigest()[:12]
    path = os.path.join(_DATA["dir"], f"half_{key}", f"q{i}.npz")
    st = os.stat(os.path.join(_DATA["dir"], f"q{i}.npz"))
    stamp = np.array([st.st_size, st.st_mtime_ns])
    if os.path.exists(path):
        c = np.load(path)
        if np.array_equal(c["stamp"], stamp):
            return c["skip"], c["true"]
    if "nav_codes" not in _DATA:
        reader = V._DiskReader()
        hdr = V._read_header(reader, _DATA["index"])
        cb, _ = V._read_codebook(reader, os.path.join(_DATA["index"], V.NAV_CODEBOOK_FILE), hdr["nav_m"], hdr["nav_bits"])
        reader.close()
        nav_bytes = hdr["nav_m"] * hdr["nav_bits"] // 8
        _DATA.update(nav_codes=np.memmap(os.path.join(_DATA["index"], V.NAV_CODES_FILE), dtype=np.uint8, mode="r")
                     .reshape(hdr["rows"], nav_bytes), nav_cb=cb, perm_nav=hdr["perm_nav"])
    ids = d["ids"].astype(np.int64)
    n0 = int(n_before[0])
    lut = V._lookup_table(_DATA["nav_cb"], d["query"][_DATA["perm_nav"]])
    walk_ids = ids[n0:]
    order = np.argsort(walk_ids)
    codes = np.empty((walk_ids.size, _DATA["nav_codes"].shape[1]), dtype=np.uint8)
    codes[order] = np.asarray(_DATA["nav_codes"][walk_ids[order]])
    m = _DATA["nav_cb"].shape[0]
    first = V._adc_scores(lut[:m // 2], np.ascontiguousarray(codes[:, :codes.shape[1] // 2]), 4)
    item = np.arange(n0, nav.size)
    prefix = n_before[np.searchsorted(n_before, item, side="right") - 1]
    guess = (V.HALF_SLOPE * first + V.HALF_BIAS) + margin               # float32, in the search's order
    skip = count_above(nav, prefix, guess)
    true = count_above(nav, prefix, nav[n0:])
    _save_cache(path, skip=skip, true=true, stamp=stamp)
    return skip, true


def stage_ranks(i, d, nav, n_before, wide):
    """For every vector scored in the walk of traced query i and every test
    of vec_db's staged reads (with the multipliers from HALF_WIDE if wide):
    how many vectors scored before its expansion score above the test's
    guess (the test drops it at every width up to that count), the guesses
    summed as the search sums them.  Cached next to the traces."""
    zs = V.STAGE_Z_WIDE if wide else V.STAGE_Z
    key = hashlib.sha1(repr((V.STAGE_BYTES, V.STAGE_GROUP, zs)).encode()).hexdigest()[:12]
    path = os.path.join(_DATA["dir"], f"stage_{key}", f"q{i}.npz")
    st = os.stat(os.path.join(_DATA["dir"], f"q{i}.npz"))
    stamp = np.array([st.st_size, st.st_mtime_ns])
    if os.path.exists(path):
        c = np.load(path)
        if np.array_equal(c["stamp"], stamp):
            return c["ranks"]
    if "nav_codes" not in _DATA:
        reader = V._DiskReader()
        hdr = V._read_header(reader, _DATA["index"])
        cb, _ = V._read_codebook(reader, os.path.join(_DATA["index"], V.NAV_CODEBOOK_FILE), hdr["nav_m"], hdr["nav_bits"])
        reader.close()
        nav_bytes = hdr["nav_m"] * hdr["nav_bits"] // 8
        _DATA.update(nav_codes=np.memmap(os.path.join(_DATA["index"], V.NAV_CODES_FILE), dtype=np.uint8, mode="r")
                     .reshape(hdr["rows"], nav_bytes), nav_cb=cb, perm_nav=hdr["perm_nav"])
    ids = d["ids"].astype(np.int64)
    n0 = int(n_before[0])
    lut = V._lookup_table(_DATA["nav_cb"], d["query"][_DATA["perm_nav"]])
    contrib, tests, _ = V._stage_plan(V._adc_table(lut, 4), V.HALF_WIDE if wide else 0)
    walk_ids = ids[n0:]
    order = np.argsort(walk_ids)
    codes = np.empty((walk_ids.size, _DATA["nav_codes"].shape[1]), dtype=np.uint8)
    codes[order] = np.asarray(_DATA["nav_codes"][walk_ids[order]])
    item = np.arange(n0, nav.size)
    prefix = n_before[np.searchsorted(n_before, item, side="right") - 1]
    ranks = np.empty((item.size, len(tests)), dtype=np.int64)
    part = 0.0
    for k, (_, cols, lift) in enumerate(tests):
        part = part + contrib[cols, codes[:, cols]].sum(axis=1)
        ranks[:, k] = count_above(nav, prefix, part + lift)
    _save_cache(path, ranks=ranks, stamp=stamp)
    return ranks


def simulate_query(i):
    """(hits, cost) of every plan for traced query i."""
    d, fixed = np.load(os.path.join(_DATA["dir"], f"q{i}.npz")), _DATA["fixed"]
    steps = d["steps"]
    nav, refined, ids, rows = d["nav"], d["refined"], d["ids"], d["rows"]
    rescore = _Rescorer(d["query"], ids, rows)
    truth = set(_DATA["truth"][i].tolist())
    popped, n_before = steps[:, 0], steps[:, 1].astype(np.int64)
    walk_cost = steps[:, 2] + 100 * steps[:, 3] / 256 + fixed["header"]
    rank = rank_above(nav, n_before, popped) - steps[:, 4].astype(np.int64)
    n_steps = popped.size
    learned_widths = [L for L in WIDTHS if V.STOP_MODEL_WIDTH is not None and L >= V.STOP_MODEL_WIDTH]
    if len(learned_widths) < len(WIDTHS):
        events, kth = stream_stats(nav, n_before)
        margin_stop = [n_steps - 1 if m is None else first(popped < kth - m) for m in MARGIN_STOPS]
    else:                                         # margin and patience stops unused
        events, margin_stop = np.zeros(0, dtype=np.int64), [n_steps - 1] * len(MARGIN_STOPS)
    width_stop = {L: first(rank >= L) for L in WIDTHS}
    out = np.zeros((len(PATIENCE), len(MARGIN_STOPS), len(REFINE_MARGINS), len(RERANK_MARGINS), len(WIDTHS), 2))
    finals = {}
    if learned_widths:
        check_steps, check_scores = cached_learned_scores(i, nav, n_before, popped)
    staged = V.STAGE_BYTES is not None and "query" in d.files
    halves = not staged and V.HALF_MARGIN is not None and "query" in d.files
    n0 = int(n_before[0])
    if staged:
        test_ranks = {w: stage_ranks(i, d, nav, n_before, w) for w in {L >= V.HALF_WIDE for L in WIDTHS}}
        unread_after = (2 * fixed["half"] / UNIT - np.array(V.STAGE_BYTES)) * UNIT
    if halves:
        skip_ranks = {m: half_ranks(i, d, nav, n_before, m)[0] for m in {V._half_margin(L) for L in WIDTHS}}
        half_cost = fixed["half"]
    for li, L in enumerate(WIDTHS):
        plan = V._search_plan(L, 10)
        saved, avail = np.zeros(n_steps), None
        if staged:                                # the rest of a code is not read once a test drops it
            fail = test_ranks[L >= V.HALF_WIDE] >= L
            dropped = fail.any(axis=1)
            unread = np.where(dropped, unread_after[fail.argmax(axis=1)], 0.0)
            saved = np.r_[0, np.cumsum(unread)][np.maximum(n_before - n0, 0)]
            avail = np.r_[np.ones(n0, dtype=bool), ~dropped]
        if halves:                                # second halves not read for vectors that cannot join
            skip = skip_ranks[V._half_margin(L)] >= L
            saved = np.r_[0, np.cumsum(skip)][np.maximum(n_before - n0, 0)] * half_cost
            avail = np.r_[np.ones(n0, dtype=bool), ~skip]
        model_read = 0
        if L in learned_widths:                   # the learned stop replaces margin and patience
            fired = np.flatnonzero(check_scores >= V._stop_threshold(L))
            t_learned = min(width_stop[L], int(check_steps[fired[0]]) if fired.size else n_steps - 1)
            model_read = fixed["stop_model"]
        for pi, rule in enumerate(PATIENCE):
            if rule is None or (V.PATIENCE_MAX_WIDTH is not None and L >= V.PATIENCE_MAX_WIDTH):
                tp = n_steps - 1
            else:
                tp = patience_stop(events, n_steps, rule[0], max(rule[1], rule[2] * L))
            for si, ts in enumerate(margin_stop):
                t = t_learned if L in learned_widths else min(width_stop[L], tp, ts)
                key = (t, plan, L if halves or staged else None)
                if key not in finals:
                    finals[key] = final_stage(nav, refined, rescore, d["query"], ids, rows, int(n_before[t]), plan,
                                              truth, fixed, avail)
                for (ri, rr), (hits, extra) in finals[key].items():
                    out[pi, si, ri, rr, li] = hits, walk_cost[t] - saved[t] + extra + model_read
    return out


def final_stage(nav, refined, rescore, q, ids, rows, n_t, plan, truth, fixed, avail=None):
    """Hits and the cost after the walk when it stops with n_t vectors
    scored (those with avail False were not fully scored); ids are internal,
    rows the database rows that name candidates from the int8 stage on."""
    res = {}
    cand = np.arange(n_t) if avail is None else np.flatnonzero(avail[:n_t])
    top = cand[V._top_indices(nav[cand], plan)]
    for ri, m in enumerate(REFINE_MARGINS):
        keep = top
        if m is not None and keep.size > 10:
            kth = np.partition(nav[keep], keep.size - 10)[keep.size - 10]
            keep = keep[nav[keep] >= kth - m]
        keep = keep[np.argsort(ids[keep], kind="stable")]
        sel = keep
        if keep.size > 10:
            r = refined[keep]
            kth_r = np.partition(r, r.size - 10)[r.size - 10]
            sel = keep[r >= kth_r - 2 * max(RERANK_MARGINS) - 1e-6]
        r, u = refined[sel], rows[sel]
        e, s8, layer = rescore(sel)
        refine_cost = fixed["ref"] + keep.size * fixed["ref_unit"]
        for rr_i, rr in enumerate(RERANK_MARGINS):
            inside, unsure = V._boundary_split(r, 10, rr)
            chosen, extra = [inside], 4.0 * (inside.size + unsure.size)       # their database rows
            need = 10 - inside.size
            if need > 0 and unsure.size:
                unsure = unsure[np.argsort(u[unsure], kind="stable")]
                inside2, unsure2 = V._boundary_split(s8[unsure], need, V.SQ8_MARGIN)
                chosen.append(unsure[inside2])
                extra += fixed["sq8"] + unsure.size * V.DIMENSION * UNIT
                need -= inside2.size
                rest = unsure[unsure2]
                if need > 0 and rest.size:
                    fine, bound = V._fine_scores(s8[rest], layer[rest], q, _DATA["fine_scale"])
                    if (layer[rest, 0] == -128).any():
                        inside3, unsure3 = np.empty(0, dtype=np.int64), np.arange(rest.size)
                    else:
                        inside3, unsure3 = V._boundary_split(fine, need, bound + V.FINE_SLACK)
                    last = rest[unsure3]
                    chosen += [rest[inside3], last[np.lexsort((u[last], -e[last]))][:max(need - inside3.size, 0)]]
                    extra += fixed["sq8r"] + rest.size * V.DIMENSION * UNIT + last.size * V.ROW_BYTES * UNIT
            hits = sum(int(c) in truth for c in u[np.concatenate(chosen)])
            res[(ri, rr_i)] = (hits, refine_cost + extra)
    return res


def run_set(path, index, workers):
    nq, max_width = load_set(path, index)
    t0 = time.time()
    with Pool(workers) as pool:
        total = sum(pool.imap_unordered(simulate_query, range(nq), chunksize=4))
    print(f"simulated {path}: {nq} queries in {time.time() - t0:.0f}s", flush=True)
    return total[..., 0] / (10 * nq), total[..., 1] / nq, max_width


def score_of(recall, cost):
    per_target = []
    for target in TARGETS:
        ok = np.flatnonzero(recall >= target)
        per_target.append(float(cost[ok].min()) if ok.size else None)
    if any(c is None for c in per_target):
        return None, per_target
    return sum(10 * math.log10(c) for c in per_target) / len(per_target), per_target


def simulate(args):
    sets = {}
    if args.off:
        sets["off"] = run_set(args.off, args.index, args.workers)
    if args.on:
        sets["on"] = run_set(args.on, args.index, args.workers)
    widths = np.array(WIDTHS)
    plans = []
    for pi, si, ri, rr in itertools.product(range(len(PATIENCE)), range(len(MARGIN_STOPS)),
                                            range(len(REFINE_MARGINS)), range(len(RERANK_MARGINS))):
        for deep in DEEP_WIDTHS:
            recall = np.full(widths.size, -1.0)
            cost = np.full(widths.size, np.inf)
            for li, L in enumerate(WIDTHS):
                use = "on" if deep is not None and L >= deep else "off"
                if use in sets and L <= sets[use][2]:
                    recall[li] = sets[use][0][pi, si, ri, rr, li]
                    cost[li] = sets[use][1][pi, si, ri, rr, li]
            score, per_target = score_of(recall, cost)
            plans.append({"patience": PATIENCE[pi], "margin_stop": MARGIN_STOPS[si],
                          "refine_margin": REFINE_MARGINS[ri], "rerank_margin": RERANK_MARGINS[rr],
                          "deep_width": deep, "score": score, "per_target_cost": per_target,
                          "recall": recall.tolist(), "cost": cost.tolist()})
    plans.sort(key=lambda p: (p["score"] is None, p["score"] or 0))
    v3_like = [p for p in plans if p["patience"] == (2.0, 400, 0.25) and p["margin_stop"] is None
               and p["refine_margin"] is None and p["rerank_margin"] == 0.04 and p["deep_width"] is None]
    for p in plans[:15] + v3_like:
        costs = " ".join("-" if c is None else f"{c / 1e3:,.0f}K" for c in p["per_target_cost"])
        print(f"score={p['score']}  patience={p['patience']} margin_stop={p['margin_stop']} "
              f"refine={p['refine_margin']} rerank={p['rerank_margin']} deep={p['deep_width']}  {costs}")
    if args.out:
        json.dump({"widths": WIDTHS, "plans": plans}, open(args.out, "w"))


KNOB_WIDTHS = tuple(itertools.chain(range(48, 256, 8), range(256, 512, 16), range(512, 1024, 32),
                                    range(1024, 2048, 64), range(2048, 4096, 128), range(4096, 8193, 256)))


def knobs(args):
    """Recall, its per-query spread and cost at every width of KNOB_WIDTHS of
    the plan set in vec_db.py, or of every plan of a grid given on the command
    line, replayed from traces (leaf-table-off traces below DEEP_WIDTH,
    leaf-table-on traces from it).  For each plan, prints the knobs
    choose_knobs.py picks and the score they give on the traced queries; a
    single plan is also written in evaluate.py's sweep format."""
    global WIDTHS, PATIENCE, MARGIN_STOPS, REFINE_MARGINS, RERANK_MARGINS
    for name in ("PATIENCE_TOP", "PATIENCE_RATIO", "PATIENCE_MIN", "PATIENCE_WIDTH", "PATIENCE_MAX_WIDTH",
                 "STOP_MARGIN", "REFINE_MARGIN", "RERANK_MARGIN", "REFINE_MARGIN_NARROW", "RERANK_MARGIN_NARROW",
                 "DEEP_WIDTH", "STOP_MODEL_WIDTH", "STOP_MISS", "STOP_MISS_EXP", "HALF_MARGIN", "HALF_SLOPE",
                 "HALF_BIAS", "HALF_WIDE", "HALF_MARGIN_WIDE", "STAGE_BYTES"):
        value = getattr(args, name.lower(), None)
        if value is not None:
            setattr(V, name, None if value == "none" else type(getattr(V, name) or 0.0)(value))

    def grid(text, default, parse):
        return default if not text else [None if t == "none" else parse(t) for t in text.split(";")]

    PATIENCE = grid(getattr(args, "patience_rules", None),
                    [(V.PATIENCE_RATIO, V.PATIENCE_MIN, V.PATIENCE_WIDTH) if V.PATIENCE_TOP else None],
                    lambda t: tuple(float(x) for x in t.split(",")))
    MARGIN_STOPS = grid(getattr(args, "stop_margins", None), [V.STOP_MARGIN], float)
    refine_grid = grid(getattr(args, "refine_margins", None), None, float)
    rerank_grid = grid(getattr(args, "rerank_margins", None), None, float)
    sets = [(path, lo, hi) for path, lo, hi in ((args.off, 0, V.DEEP_WIDTH), (args.on, V.DEEP_WIDTH, 1 << 30))
            if path]
    nq = min(load_set(path, args.index)[0] for path, _, _ in sets)      # queries traced in every set
    parts = []
    for path, lo, hi in sets:
        _, max_width = load_set(path, args.index)
        if getattr(args, "cross_fit", None):
            load_cross_fit(args.cross_fit)
        WIDTHS = tuple(w for w in KNOB_WIDTHS if lo <= w < hi and w <= max_width)
        refine, rerank = V._final_margins(lo)          # the margins the searches of these widths use
        REFINE_MARGINS, RERANK_MARGINS = refine_grid or [refine], rerank_grid or [rerank]
        if WIDTHS:
            with Pool(args.workers) as pool:
                parts.append((WIDTHS, np.array(pool.map(simulate_query, range(nq), chunksize=4))))
    if getattr(args, "per_query", None):            # hits and cost of every query at every width, first plan
        first = (slice(None), 0, 0, 0, 0)
        np.savez(args.per_query, widths=np.concatenate([np.array(w) for w, _ in parts]),
                 hits=np.concatenate([pq[first][..., 0] for _, pq in parts], axis=1),
                 cost=np.concatenate([pq[first][..., 1] for _, pq in parts], axis=1))
    spec = importlib.util.spec_from_file_location(
        "v12_choose_knobs", os.path.join(os.path.dirname(os.path.abspath(__file__)), "choose_knobs.py"))
    chooser = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(chooser)
    plans = []
    for combo in itertools.product(*(range(len(g)) for g in (PATIENCE, MARGIN_STOPS, REFINE_MARGINS, RERANK_MARGINS))):
        runs = []
        for widths, per_query in parts:
            part = per_query[(slice(None),) + combo]
            for li, L in enumerate(widths):
                recall = part[:, li, 0] / 10
                runs.append({"knob": L, "n": nq, "recall": float(recall.mean()),
                             "query_recall_sd": float(recall.std()), "cost": float(part[:, li, 1].mean())})
        chosen, _ = chooser.choose(runs)
        picks = chooser.serving(runs, chosen)
        plans.append({"patience": PATIENCE[combo[0]], "stop_margin": MARGIN_STOPS[combo[1]],
                      "refine_margin": REFINE_MARGINS[combo[2]] if refine_grid else "per width class",
                      "rerank_margin": RERANK_MARGINS[combo[3]] if rerank_grid else "per width class",
                      "deep_width": V.DEEP_WIDTH, "knobs": chosen, "runs": runs,
                      "misses": [t for t, r in picks.items() if not chooser.meets(r, t)],
                      "score": chooser.expected_score(picks)})
    plans.sort(key=lambda p: p["score"])
    for p in plans[:20]:
        print(f"score={p['score']:.3f}  patience={p['patience']} stop={p['stop_margin']} refine={p['refine_margin']} "
              f"rerank={p['rerank_margin']} deep={p['deep_width']}  knobs {' '.join(map(str, p['knobs']))}"
              + (f"  misses {p['misses']}" if p["misses"] else ""))
    out = {"num_queries": nq, "plans": plans, "replayed_from": [args.off, args.on]}
    if len(plans) == 1:
        out["runs"] = plans[0]["runs"]
    json.dump(out, open(args.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--db", required=True)
    c.add_argument("--index", required=True)
    c.add_argument("--queries", required=True)
    c.add_argument("--truth", required=True)
    c.add_argument("--max-width", type=int, default=16384)
    c.add_argument("--deep", type=int, default=1)
    c.add_argument("--n", type=int, default=300)
    c.add_argument("--cache", required=True)
    c.add_argument("--exact", type=int, default=0, help="also store exact and int8 scores of every scored vector "
                   "(otherwise the replay reads the few it needs)")
    c.add_argument("--shard", default="0/1", help="k/K: trace only the queries i with i %% K == k, so K "
                   "processes can share one cache directory")
    s = sub.add_parser("simulate")
    s.add_argument("--index", required=True)
    s.add_argument("--off")
    s.add_argument("--on")
    s.add_argument("--workers", type=int, default=3)
    s.add_argument("--out")
    k = sub.add_parser("knobs")
    k.add_argument("--index", required=True)
    k.add_argument("--off")
    k.add_argument("--on")
    k.add_argument("--workers", type=int, default=3)
    k.add_argument("--out", required=True)
    k.add_argument("--cross-fit", dest="cross_fit", help="model file prefix: replay every query with the model "
                   "fitted on the other half of the queries (stopping.py export)")
    k.add_argument("--per-query", dest="per_query", help="also write every query's hits and cost at every width "
                   "(.npz: widths, hits, cost) for the knob choice")
    for name in ("patience_top", "patience_ratio", "patience_min", "patience_width", "patience_max_width",
                 "stop_margin", "refine_margin", "rerank_margin", "refine_margin_narrow", "rerank_margin_narrow",
                 "deep_width", "stop_model_width", "stop_miss", "stop_miss_exp", "half_margin", "half_slope",
                 "half_bias", "half_wide", "half_margin_wide", "stage_bytes"):
        k.add_argument("--" + name.replace("_", "-"), dest=name, help="override vec_db's value ('none' for None)")
    for name in ("patience_rules", "stop_margins", "refine_margins", "rerank_margins"):
        k.add_argument("--" + name.replace("_", "-"), dest=name,
                       help="grid of values separated by ';' (patience rules as rho,P0,beta or none)")
    args = ap.parse_args()
    {"collect": collect, "simulate": simulate, "knobs": knobs}[args.cmd](args)


if __name__ == "__main__":
    main()
