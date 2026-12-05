"""
Index building. The build runs in stages. Each one leaves its output in
<index_dir>.work with a .done file, so a crashed build picks up where it
stopped:
  partition  k-means leaves over the database (only used to find candidates)
  reorder    copy of the database with each leaf's vectors stored together;
             this is also the index's own numbering (index id i = row
             order[i]), which keeps neighbour ids close -> small gaps
  knn        96 candidate neighbours per vector, from its 64 nearest leaves
  prune      robust prune (DiskANN) to at most 48 neighbours
  reverse    the incoming edges of every vector
  merge      forward + reverse edges, pruned again
  codes      navigation codebook (PQ) and the code of every vector
  entries    entry points: medoids of super-clusters of the leaves
  connect    makes every vector reachable from the root
Then the index files are written into <index_dir>.building, which is
renamed to index_dir at the very end.
"""

import json
import math
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .config import (ADJ_FILE, ANISO_ETA, BUILD_INFO_FILE, DIMENSION, HEADER_FILE, ID_MAP_FILE, INDEX_MAGIC,
                     NARROW_STOP_FILE, NAV_CODEBOOK_FILE, NAV_CODES_FILE, REPO_DIR, ROW_BYTES, STOP_MODEL_FILE)
from .quantization import (aniso_encode, assign_to_centroids, balanced_permutation, encode_codebook, normalize_rows,
                           pq_reconstruct, quantize_codebook, spherical_kmeans, train_pq, weighted_spherical_kmeans)
from .index_files import write_adjacency, write_query_files


def default_build_params(num_records):
    # ~600 vectors per partition leaf (32768 leaves at 20M)
    n_leaves = 2 ** int(round(math.log2(max(num_records / 600.0, 16))))
    here = REPO_DIR
    return {
        "degree": 48,             # max neighbours per vector (R)
        "knn": 96,                # candidates per vector before pruning
        "near_leaves": 64,        # leaves searched for each vector's candidates
        "knn_chunk": 131072,      # vectors per chunk in the candidate search
        "alpha": 1.2,             # robust prune alpha
        "sparsify_alpha": 1.05,   # second, stricter prune of the merged lists (None = off)
        "reverse_cap": 48,        # max incoming edges looked at per vector
        "nav_m": 32,              # navigation code 32 x 4 bits = 16 bytes
        "nav_bits": 4,
        "ref_m": 32,              # residual dimension order, stored in header.bin
        "ref_bits": 4,
        "aniso_eta": ANISO_ETA,
        "entries": 256,           # entry points (super-clusters of the leaves)
        "small_entries": 32,      # entry points stored in meta.bin
        "partition_leaves": n_leaves,
        "partition_sample": int(min(num_records, 64 * n_leaves)),
        "partition_iters": 10,
        "pq_sample": int(min(num_records, 200_000)),
        "pq_iters": 25,
        "threads": 4,
        "chunk_rows": 4096,
        "seed": 2026,
        "stop_model": os.path.join(here, STOP_MODEL_FILE),
        "stop_model_narrow": os.path.join(here, NARROW_STOP_FILE),
    }


def build_index(db_path, index_dir, params=None, log=print):
    """Builds the index for db_path into index_dir (stages above). index_dir
    is only replaced at the very end."""
    started = time.time()
    num_records = os.path.getsize(db_path) // ROW_BYTES
    p = default_build_params(num_records)
    p.update(params or {})
    if not os.path.isfile(p["stop_model"]):
        raise FileNotFoundError(f"no stop model at {p['stop_model']}")
    work = index_dir.rstrip(os.sep) + ".work"
    os.makedirs(work, exist_ok=True)
    X = np.memmap(db_path, dtype=np.float32, mode="r", shape=(num_records, DIMENSION))
    timings = {}

    def note(msg):
        log(f"[build {time.time() - started:7.1f}s] {msg}")

    def w(name):
        return os.path.join(work, name)

    def run_stage(name, fn, *args, **kwargs):
        done = w(name + ".done")
        if os.path.exists(done):
            note(f"{name}: already done")
            return
        t0 = time.time()
        fn(*args, **kwargs)
        timings[name] = round(time.time() - t0, 1)
        open(done, "w").close()
        note(f"{name}: done in {timings[name]}s")

    R = p["degree"]
    note(f"{num_records:,} rows; degree {R} pruned from {p['knn']} candidates in {p['near_leaves']} leaves; "
         f"alpha {p['alpha']}; navigation code {p['nav_m']}x{p['nav_bits']}b")

    run_stage("partition", stage_partition, X, p, w, note)
    run_stage("reorder", stage_reorder, X, p, w, note)
    # from here on we work on the reordered copy (index ids)
    Xs = np.memmap(w("sorted.f32"), dtype=np.float32, mode="r", shape=(num_records, DIMENSION))
    run_stage("knn", stage_knn, Xs, p, w, note, assign_file="sorted_assign.i32",
              centroids_file="sorted_centroids.f32")
    run_stage("prune", stage_prune, Xs, p, w, note)
    run_stage("reverse", stage_reverse, num_records, p, w, note)
    run_stage("merge", stage_merge, Xs, p, w, note)
    run_stage("codes", stage_codes, Xs, p, w, note)
    run_stage("entries", stage_entries, Xs, p, w, note)
    run_stage("connect", stage_connect, Xs, p, w, note)

    # write the index files into <index_dir>.building, then rename it.
    # stage outputs are copied (not moved) so a crash here can still resume
    tmp = index_dir.rstrip(os.sep) + ".building"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    adj = np.memmap(w(ADJ_FILE), dtype=np.int32, mode="r", shape=(num_records, R))
    degrees, gap_lengths = write_adjacency(adj, tmp)
    del adj
    perms = np.load(w("perms.npy"))
    entries = np.load(w("entries.npy"))
    n_leaves = int((np.load(w("medoids.npy")) >= 0).sum())
    write_header(os.path.join(tmp, HEADER_FILE), num_records, R, p, int(entries.size), id_bits(num_records),
                 perms[0], perms[1], n_leaves, gap_lengths)
    shutil.copyfile(w(NAV_CODES_FILE), os.path.join(tmp, NAV_CODES_FILE))
    order = np.fromfile(w("order.i32"), dtype=np.int32)
    order.astype("<u4").tofile(os.path.join(tmp, ID_MAP_FILE))
    shutil.copyfile(p["stop_model"], os.path.join(tmp, STOP_MODEL_FILE))
    write_query_files(Xs, tmp, w, perms[0], gap_lengths, int(entries[0]), int(entries.size), n_leaves, p, note)
    del Xs

    total_bytes = 0
    for f in os.listdir(tmp):
        total_bytes += os.path.getsize(os.path.join(tmp, f))
    info = {
        "params": p,
        "num_records": num_records,
        "build_seconds": round(time.time() - started, 1),
        "stage_seconds": timings,
        "peak_rss_mb": peak_rss_mb(),
        "degree": {"mean": float(degrees.mean()), "min": int(degrees.min()), "max": int(degrees.max())},
        "index_bytes": total_bytes,
    }
    if os.path.exists(w("connect.json")):
        with open(w("connect.json")) as f:
            info["connectivity"] = json.load(f)
    with open(os.path.join(tmp, BUILD_INFO_FILE), "w") as f:
        json.dump(info, f, indent=2)
    shutil.rmtree(index_dir, ignore_errors=True)
    os.rename(tmp, index_dir)
    shutil.rmtree(work, ignore_errors=True)
    note(f"index written to {index_dir} ({info['index_bytes'] / 1e9:,.2f} GB)")
    return info


def id_bits(num_records):
    return max(1, int(num_records - 1).bit_length())


def write_header(path, num_records, degree, p, n_entries, n_id_bits, perm_nav, perm_ref, n_leaves, gap_lengths):
    fields = np.array([INDEX_MAGIC, num_records, DIMENSION, degree, p["nav_m"], p["nav_bits"],
                       p["ref_m"], p["ref_bits"], n_entries, n_id_bits, n_leaves], dtype=np.int32)
    with open(path, "wb") as f:
        f.write(fields.tobytes())
        f.write(np.asarray(perm_nav, dtype=np.uint8).tobytes())
        f.write(np.asarray(perm_ref, dtype=np.uint8).tobytes())
        f.write(np.asarray(gap_lengths, dtype=np.uint8).tobytes())


# ---- build stages. each one is (X, p, w, note): data, params, work path, log ----


def stage_partition(X, p, w, note):
    # flat spherical k-means; the leaves are only used to find candidates
    n, k = X.shape[0], p["partition_leaves"]
    rng = np.random.default_rng(p["seed"])
    picked = np.sort(rng.choice(n, p["partition_sample"], replace=False))
    sample = normalize_rows(np.asarray(X[picked]))
    centroids, _ = spherical_kmeans(sample, k, p["partition_iters"], rng)
    parts = []
    for s in range(0, n, 65536):
        parts.append(assign_to_centroids(normalize_rows(np.asarray(X[s:s + 65536])), centroids))
    assign = np.concatenate(parts).astype(np.int32)
    centroids.astype(np.float32).tofile(w("partition_centroids.f32"))
    assign.astype(np.int32).tofile(w("partition_assign.i32"))


def leaf_order(centroids):
    # order the leaves so similar ones are next to each other
    # (recursive 2-means split of the centroids)
    unit = normalize_rows(centroids)
    out = []
    stack = [np.arange(unit.shape[0])]
    while stack:
        ids = stack.pop()
        if ids.size <= 2:
            out.extend(ids.tolist())
            continue
        x = unit[ids]
        c = x[np.argsort(x @ x.mean(axis=0))[[0, -1]]]
        for _ in range(4):
            side = x @ c[1] > x @ c[0]
            if side.all() or not side.any():
                side = np.arange(ids.size) >= ids.size // 2
            c = np.stack([x[~side].mean(axis=0), x[side].mean(axis=0)])
        stack.append(ids[side])
        stack.append(ids[~side])
    return np.array(out, dtype=np.int64)


def permute_rows(src, dest, out, budget_bytes=1 << 29):
    # out[dest[j]] = src[j] for big arrays on disk. A few sequential passes
    # over src, each one fills a range of output rows in memory.
    n = src.shape[0]
    row_bytes = src.dtype.itemsize * int(np.prod(src.shape[1:]))
    span = max(1, budget_bytes // row_bytes)
    chunk = max(1, (1 << 26) // row_bytes)
    for lo in range(0, n, span):
        hi = min(n, lo + span)
        buf = np.empty((hi - lo,) + src.shape[1:], dtype=src.dtype)
        for s in range(0, n, chunk):
            d = dest[s:s + chunk]
            m = (d >= lo) & (d < hi)
            if m.any():
                buf[d[m] - lo] = np.asarray(src[s:s + chunk])[m]
        out[lo:hi] = buf


def stage_reorder(X, p, w, note):
    # Copy of the database with every leaf's vectors stored together (leaves
    # in leaf_order). This is also the index's own numbering, which keeps
    # neighbour ids close -> small gaps. order[i] = database row of id i.
    centroids = np.fromfile(w("partition_centroids.f32"), dtype=np.float32).reshape(-1, DIMENSION)
    assign = np.fromfile(w("partition_assign.i32"), dtype=np.int32)
    k = centroids.shape[0]
    leaves = leaf_order(centroids)
    new_label = np.empty(k, dtype=np.int32)
    new_label[leaves] = np.arange(k, dtype=np.int32)
    assign = new_label[assign]
    order = np.argsort(assign, kind="stable").astype(np.int32)
    inv = np.empty_like(order)
    inv[order] = np.arange(order.size, dtype=np.int32)
    sorted_db = np.memmap(w("sorted.f32"), dtype=np.float32, mode="w+", shape=X.shape)
    permute_rows(X, inv, sorted_db, budget_bytes=1 << 30)
    sorted_db.flush()
    centroids[leaves].tofile(w("sorted_centroids.f32"))
    assign[order].tofile(w("sorted_assign.i32"))
    order.tofile(w("order.i32"))


def knn_for_rows(X, rows, centroids, order, starts, T, K, probe_rows):
    # K best candidates (ids, sims) for the vectors `rows`, looking only at
    # the T leaves nearest to each of them
    m = rows.size
    Xc = np.asarray(X[rows])
    # the T nearest leaves of every vector
    probes = np.empty((m, T), dtype=np.int64)
    for s in range(0, m, probe_rows):
        sims = Xc[s:s + probe_rows] @ centroids.T
        probes[s:s + probe_rows] = np.argpartition(-sims, T - 1, axis=1)[:, :T]
    # (vector, leaf) pairs grouped by leaf, so each leaf is read once
    pair_vec = np.repeat(np.arange(m), T)
    pair_leaf = probes.ravel()
    o = np.argsort(pair_leaf, kind="stable")
    pair_vec, pair_leaf = pair_vec[o], pair_leaf[o]
    leaves, first = np.unique(pair_leaf, return_index=True)
    first = np.append(first, pair_leaf.size)
    best_s = np.full((m, K), -np.inf, dtype=np.float32)
    best_i = np.full((m, K), -1, dtype=np.int64)
    for j, b in enumerate(leaves):
        vecs = pair_vec[first[j]:first[j + 1]]
        members = np.sort(order[starts[b]:starts[b + 1]])
        if members.size == 0:
            continue
        S = Xc[vecs] @ np.asarray(X[members]).T
        S[rows[vecs][:, None] == members[None, :]] = -np.inf     # not itself
        k = min(K, members.size)
        top = np.argpartition(-S, k - 1, axis=1)[:, :k]
        # merge with what we have so far, keep the K best
        cs = np.concatenate([best_s[vecs], np.take_along_axis(S, top, axis=1)], axis=1)
        ci = np.concatenate([best_i[vecs], members[top]], axis=1)
        sel = np.argpartition(-cs, K - 1, axis=1)[:, :K]
        best_s[vecs] = np.take_along_axis(cs, sel, axis=1)
        best_i[vecs] = np.take_along_axis(ci, sel, axis=1)
    o = np.argsort(-best_s, axis=1, kind="stable")
    best_s = np.take_along_axis(best_s, o, axis=1)
    best_i = np.take_along_axis(best_i, o, axis=1)
    missing = ~np.isfinite(best_s)
    best_i[missing] = -1
    best_s[missing] = -1
    return best_i, best_s


def leaf_chunks(starts, n_leaves, chunk):
    # split the leaves into runs of about `chunk` vectors
    bounds = [0]
    for leaf in range(n_leaves):
        if starts[leaf + 1] - starts[bounds[-1]] >= chunk:
            bounds.append(leaf + 1)
    if bounds[-1] != n_leaves:
        bounds.append(n_leaves)
    return bounds


def stage_knn(X, p, w, note, assign_file="partition_assign.i32", centroids_file="partition_centroids.f32"):
    """K best candidates of every vector (best first) among the vectors of the
    near_leaves leaves closest to that vector. Work goes in chunks of
    consecutive leaves; inside a chunk it is grouped by probed leaf so each
    leaf is read once per chunk."""
    n, K = X.shape[0], p["knn"]
    centroids = np.fromfile(w(centroids_file), dtype=np.float32).reshape(-1, DIMENSION)
    assign = np.fromfile(w(assign_file), dtype=np.int32)
    n_leaves = centroids.shape[0]
    T = min(p["near_leaves"], n_leaves)
    order = np.argsort(assign, kind="stable")
    counts = np.bincount(assign, minlength=n_leaves)
    starts = np.zeros(n_leaves + 1, dtype=np.int64)
    starts[1:] = np.cumsum(counts)
    probe_rows = max(1, (1 << 26) // n_leaves)
    knn = np.lib.format.open_memmap(w("knn.npy"), mode="w+", dtype=np.int32, shape=(n, K))
    knn_sim = np.lib.format.open_memmap(w("knn_sim.npy"), mode="w+", dtype=np.float16, shape=(n, K))
    chunk_bounds = leaf_chunks(starts, n_leaves, p["knn_chunk"])
    t0 = time.time()

    def work(c):
        rows = np.sort(order[starts[chunk_bounds[c]]:starts[chunk_bounds[c + 1]]])
        if rows.size == 0:
            return 0
        knn[rows], knn_sim[rows] = knn_for_rows(X, rows, centroids, order, starts, T, K, probe_rows)
        return rows.size

    done = 0
    with ThreadPoolExecutor(p["threads"]) as ex:
        for i, m in enumerate(ex.map(work, range(len(chunk_bounds) - 1))):
            done += m
            if i % 10 == 0:
                note(f"knn: {done:,}/{n:,} ({time.time() - t0:.0f}s)")
    knn.flush()
    knn_sim.flush()


def robust_prune(X, nodes, cand, cand_sim, R, alpha):
    """DiskANN robust prune for a batch of nodes. cand rows are sorted best
    first, -1 = padding. A candidate is kept only if no kept neighbour is
    closer to it by the factor alpha."""
    valid = (cand >= 0) & (cand != nodes[:, None])
    Vc = np.asarray(X[np.where(valid, cand, 0)])
    d_pc = np.sqrt(np.maximum(2.0 - 2.0 * cand_sim.astype(np.float32), 0.0))     # node -> candidate
    d_cc = np.sqrt(np.maximum(2.0 - 2.0 * np.matmul(Vc, Vc.transpose(0, 2, 1)), 0.0))  # candidate pairs
    alive = valid.copy()
    b = nodes.size
    kept = np.full((b, R), -1, dtype=np.int32)
    kept_sim = np.full((b, R), -1.0, dtype=np.float16)
    nk = np.zeros(b, dtype=np.int64)
    rows = np.arange(b)
    for _ in range(R):
        has = alive.any(axis=1)
        if not has.any():
            break
        sel = rows[has]
        j = np.argmax(alive[sel], axis=1)          # best candidate still alive
        kept[sel, nk[sel]] = cand[sel, j]
        kept_sim[sel, nk[sel]] = cand_sim[sel, j]
        nk[sel] += 1
        alive[sel] &= cand[sel] != cand[sel, j][:, None]
        # the 1e-3: float16 sims put near duplicates at distance 0
        alive[sel] &= ~(alpha * d_cc[sel, j, :] <= d_pc[sel, :] + 1e-3)
    return kept, kept_sim


def stage_prune(X, p, w, note):
    n, R = X.shape[0], p["degree"]
    knn = np.load(w("knn.npy"), mmap_mode="r")
    knn_sim = np.load(w("knn_sim.npy"), mmap_mode="r")
    fwd = np.lib.format.open_memmap(w("fwd.npy"), mode="w+", dtype=np.int32, shape=(n, R))
    fwd_sim = np.lib.format.open_memmap(w("fwd_sim.npy"), mode="w+", dtype=np.float16, shape=(n, R))
    step = p["chunk_rows"]
    t0 = time.time()

    def work(s):
        e = min(s + step, n)
        fwd[s:e], fwd_sim[s:e] = robust_prune(X, np.arange(s, e), np.asarray(knn[s:e]),
                                              np.asarray(knn_sim[s:e]), R, p["alpha"])

    with ThreadPoolExecutor(p["threads"]) as ex:
        for i, _ in enumerate(ex.map(work, range(0, n, step))):
            if i % 500 == 0:
                note(f"prune: {min((i + 1) * step, n):,}/{n:,} ({time.time() - t0:.0f}s)")
    fwd.flush()
    fwd_sim.flush()


def stage_reverse(n, p, w, note):
    # for every vector its reverse_cap most similar incoming edges.
    # done in ranges of target ids to keep the sort memory small
    R, cap = p["degree"], p["reverse_cap"]
    fwd = np.load(w("fwd.npy"), mmap_mode="r")
    fwd_sim = np.load(w("fwd_sim.npy"), mmap_mode="r")
    rev = np.lib.format.open_memmap(w("rev.npy"), mode="w+", dtype=np.int32, shape=(n, cap))
    rev_sim = np.lib.format.open_memmap(w("rev_sim.npy"), mode="w+", dtype=np.float16, shape=(n, cap))
    range_rows = max(1, int(p.get("reverse_range_rows", 2_500_000)))
    n_ranges = max(1, int(math.ceil(n / range_rows)))
    bounds = np.linspace(0, n, n_ranges + 1).astype(np.int64)
    for r in range(n_ranges):
        lo, hi = bounds[r], bounds[r + 1]
        parts_src, parts_dst, parts_sim = [], [], []
        for s in range(0, n, 1_000_000):
            dst = np.asarray(fwd[s:s + 1_000_000]).ravel()
            sim = np.asarray(fwd_sim[s:s + 1_000_000]).ravel()
            src = np.repeat(np.arange(s, s + dst.size // R, dtype=np.int32), R)
            m = (dst >= lo) & (dst < hi)
            parts_src.append(src[m])
            parts_dst.append(dst[m])
            parts_sim.append(sim[m])
        src = np.concatenate(parts_src)
        dst = np.concatenate(parts_dst)
        sim = np.concatenate(parts_sim)
        order = np.lexsort((-sim.astype(np.float32), dst))
        src, dst, sim = src[order], dst[order], sim[order]
        first = np.searchsorted(dst, np.arange(lo, hi + 1))
        rank = np.arange(dst.size) - first[dst - lo]
        keep = rank < cap
        block = np.full((hi - lo, cap), -1, dtype=np.int32)
        block_sim = np.full((hi - lo, cap), -1.0, dtype=np.float16)
        block[dst[keep] - lo, rank[keep]] = src[keep]
        block_sim[dst[keep] - lo, rank[keep]] = sim[keep]
        rev[lo:hi] = block
        rev_sim[lo:hi] = block_sim
        note(f"reverse: range {r + 1}/{n_ranges} ({dst.size:,} edges)")
    rev.flush()
    rev_sim.flush()


def merge_block(X, fwd, fwd_sim, rev, rev_sim, s, e, p):
    # forward + reverse edges, sorted by similarity, pruned again
    cand = np.concatenate([np.asarray(fwd[s:e]), np.asarray(rev[s:e])], axis=1)
    sim = np.concatenate([np.asarray(fwd_sim[s:e]), np.asarray(rev_sim[s:e])], axis=1).astype(np.float32)
    sim[cand < 0] = -np.inf
    order = np.argsort(-sim, axis=1, kind="stable")
    cand = np.take_along_axis(cand, order, axis=1)
    sim = np.take_along_axis(sim, order, axis=1)
    sim[~np.isfinite(sim)] = -1.0
    nodes = np.arange(s, e)
    kept, kept_sim = robust_prune(X, nodes, cand, sim.astype(np.float16), p["degree"], p["alpha"])
    a2 = p.get("sparsify_alpha")
    if a2:
        # second, stricter prune of the merged list: fewer, more spread out
        # neighbours. Every neighbour we expand costs code bytes, so a sparser
        # graph walked a little longer is cheaper for the same recall.
        # (the connect stage afterwards restores reachability from the root)
        ksim = np.where(kept >= 0, kept_sim.astype(np.float32), -np.inf)
        order = np.argsort(-ksim, axis=1, kind="stable")
        kept = np.take_along_axis(kept, order, axis=1)
        ksim = np.take_along_axis(ksim, order, axis=1)
        ksim[~np.isfinite(ksim)] = -1.0
        kept, _ = robust_prune(X, nodes, kept.astype(np.int64), ksim.astype(np.float16), p["degree"], a2)
    return kept


def stage_merge(X, p, w, note):
    n, R = X.shape[0], p["degree"]
    fwd = np.load(w("fwd.npy"), mmap_mode="r")
    fwd_sim = np.load(w("fwd_sim.npy"), mmap_mode="r")
    rev = np.load(w("rev.npy"), mmap_mode="r")
    rev_sim = np.load(w("rev_sim.npy"), mmap_mode="r")
    adj = np.memmap(w(ADJ_FILE), dtype=np.int32, mode="w+", shape=(n, R))
    step = p["chunk_rows"]
    t0 = time.time()

    def work(s):
        e = min(s + step, n)
        adj[s:e] = merge_block(X, fwd, fwd_sim, rev, rev_sim, s, e, p)

    with ThreadPoolExecutor(p["threads"]) as ex:
        for i, _ in enumerate(ex.map(work, range(0, n, step))):
            if i % 500 == 0:
                note(f"merge: {min((i + 1) * step, n):,}/{n:,} ({time.time() - t0:.0f}s)")
    adj.flush()


def train_codebooks(X, p):
    """Navigation codebook (PQ, trained on a sample) and two dimension
    orders: the navigation code's and the residual one (header.bin). The
    codebook comes back rounded the way it is stored, so the codes are
    picked against what queries will see."""
    n, eta = X.shape[0], p["aniso_eta"]
    rng = np.random.default_rng(p["seed"] + 1)
    picked = np.sort(rng.choice(n, p["pq_sample"], replace=False))
    sample = normalize_rows(np.asarray(X[picked]))
    perm_nav = balanced_permutation(sample.var(axis=0), p["nav_m"])
    nav_cb = train_pq(sample[:, perm_nav], p["nav_m"], 1 << p["nav_bits"], p["pq_iters"], rng)
    nav_cb = quantize_codebook(nav_cb)
    c = aniso_encode(sample[:, perm_nav], sample[:, perm_nav], nav_cb, p["nav_bits"], eta)
    residual = sample - pq_reconstruct(nav_cb, p["nav_bits"], perm_nav, c)
    perm_ref = balanced_permutation(residual.var(axis=0), p["ref_m"])
    return perm_nav, nav_cb, perm_ref


def encode_nav_codes(x, perm_nav, nav_cb, p):
    # navigation codes of normalized rows x
    return aniso_encode(x[:, perm_nav], x[:, perm_nav], nav_cb, p["nav_bits"], p["aniso_eta"])


def save_codebooks(w, perm_nav, nav_cb, perm_ref):
    with open(w(NAV_CODEBOOK_FILE), "wb") as f:
        f.write(encode_codebook(nav_cb))
    np.save(w("perms.npy"), np.stack([perm_nav, perm_ref]).astype(np.int64))


def stage_codes(X, p, w, note):
    n = X.shape[0]
    perm_nav, nav_cb, perm_ref = train_codebooks(X, p)
    nav_bytes = p["nav_m"] * p["nav_bits"] // 8
    nav = np.memmap(w(NAV_CODES_FILE), dtype=np.uint8, mode="w+", shape=(n, nav_bytes))
    for s in range(0, n, 262144):
        x = normalize_rows(np.asarray(X[s:s + 262144]))
        nav[s:s + x.shape[0]] = encode_nav_codes(x, perm_nav, nav_cb, p)
    nav.flush()
    save_codebooks(w, perm_nav, nav_cb, perm_ref)


def stage_entries(X, p, w, note):
    # entry points from the partition (see hierarchical_entries)
    centroids = np.fromfile(w("sorted_centroids.f32"), dtype=np.float32).reshape(-1, DIMENSION)
    assign = np.fromfile(w("sorted_assign.i32"), dtype=np.int32)
    medoids = leaf_medoids(X, centroids, assign)
    sizes = np.bincount(assign, minlength=centroids.shape[0])
    entries = hierarchical_entries(X, centroids, sizes, medoids, p["entries"], p["seed"] + 2)
    np.save(w("medoids.npy"), medoids)
    np.save(w("entries.npy"), entries)
    note(f"entries: {entries.size} super-cluster medoids over {int((medoids >= 0).sum()):,} leaves")


def leaf_medoids(X, centroids, assign, chunk=1 << 18):
    # the member closest to the centroid of every leaf (-1 = empty leaf)
    k = centroids.shape[0]
    unit = normalize_rows(centroids)
    best_s = np.full(k, -np.inf, dtype=np.float32)
    best_i = np.full(k, -1, dtype=np.int64)
    for s in range(0, X.shape[0], chunk):
        a = np.asarray(assign[s:s + chunk])
        sim = np.einsum("ij,ij->i", normalize_rows(np.asarray(X[s:s + chunk])), unit[a])
        order = np.lexsort((-sim, a))
        first = order[np.r_[True, a[order][1:] != a[order][:-1]]]     # best row of each leaf in the chunk
        better = first[sim[first] > best_s[a[first]]]
        best_s[a[better]] = sim[better]
        best_i[a[better]] = better + s
    return best_i


def hierarchical_entries(X, centroids, sizes, medoids, n_entries, seed):
    """Cluster the leaf centroids (weighted by leaf size) into n_entries
    super-clusters. The entry of a super-cluster is the medoid of its leaf
    closest to the super-cluster centre. The root (entry 0) is the entry
    closest to the mean direction. Returns the entries, root first."""
    rng = np.random.default_rng(seed)
    leaves = np.flatnonzero(medoids >= 0)
    unit = normalize_rows(centroids[leaves])
    weight = sizes[leaves].astype(np.float64)
    centres, label = weighted_spherical_kmeans(unit, weight, min(n_entries, leaves.size), 25, rng)
    ids = medoids[leaves]
    order = np.argsort(ids)
    vec = np.empty((ids.size, DIMENSION), dtype=np.float32)
    vec[order] = normalize_rows(np.asarray(X[ids[order]]))
    sim = np.einsum("ij,ij->i", vec, centres[label])
    by_label = np.lexsort((-sim, label))
    first = by_label[np.r_[True, label[by_label][1:] != label[by_label][:-1]]]   # one per super-cluster
    entries = ids[first].astype(np.int64)
    mean = (unit * weight[:, None]).sum(axis=0, keepdims=True).astype(np.float32)
    mean = normalize_rows(mean)[0]
    c_root = int(np.argmax(vec[first] @ mean))
    # root first, the others keep their order
    perm = np.r_[c_root, np.delete(np.arange(first.size), c_root)]
    return entries[perm].astype(np.int32)


def stage_connect(X, p, w, note):
    """Make every vector reachable from the root. A vector nobody reachable
    links to gets an edge from its best reachable candidate (free slot first,
    else replacing the parent's most linked-to neighbour). Reachability is
    checked again after every round since a replaced edge can cut someone off."""
    n, R = X.shape[0], p["degree"]
    adj = np.memmap(w(ADJ_FILE), dtype=np.int32, mode="r+", shape=(n, R))
    knn = np.load(w("knn.npy"), mmap_mode="r")
    entries = np.load(w("entries.npy")).astype(np.int64)
    indegree = np.zeros(n, dtype=np.int64)
    has_free = np.zeros(n, dtype=bool)
    for s in range(0, n, 1 << 20):
        rows = np.asarray(adj[s:s + (1 << 20)])
        has_free[s:s + rows.shape[0]] = (rows < 0).any(axis=1)
        a = rows.ravel()
        indegree += np.bincount(a[a >= 0], minlength=n)

    def explore(seen, frontier):
        # BFS, marks everything reachable from frontier
        seen[frontier] = True
        while frontier.size:
            mark = np.zeros(n, dtype=bool)
            for s in range(0, frontier.size, 1 << 21):
                nb = np.asarray(adj[frontier[s:s + (1 << 21)]]).ravel()
                nb = nb[nb >= 0]
                mark[nb[~seen[nb]]] = True
            frontier = np.flatnonzero(mark)
            seen[frontier] = True
        return seen

    t0 = time.time()
    seen = explore(np.zeros(n, dtype=bool), entries[:1])
    unreachable_start = int(n - seen.sum())
    note(f"connect: {unreachable_start:,} vectors unreachable from the root ({time.time() - t0:.0f}s)")
    added = rounds = checks = 0
    while not seen.all() and checks < 20:
        checks += 1
        while not seen.all() and rounds < 1000:
            rounds += 1
            lost = np.flatnonzero(~seen)
            cands = np.asarray(knn[lost])
            safe = np.where(cands >= 0, cands, 0)
            ok = (cands >= 0) & seen[safe]
            has = ok.any(axis=1)
            if has.any():
                # prefer a reachable candidate that still has a free slot
                free = ok & has_free[safe]
                pick = np.where(free.any(axis=1), np.argmax(free, axis=1), np.argmax(ok, axis=1))
                child = lost[has]
                parent = cands[has][np.arange(child.size), pick[has]].astype(np.int64)
            else:
                # whole groups cut off: every reachable entry links to its
                # most similar lost vector
                parent = np.sort(entries[seen[entries]])
                probe = lost[:1 << 18]
                sims = np.asarray(X[probe]) @ np.asarray(X[parent]).T
                child = probe[np.argmax(sims, axis=0)]
                child, first = np.unique(child, return_index=True)
                parent = parent[first]
            # max R/2 new edges per parent per round, each in its own slot:
            # free slots first, then the slots of the most linked-to neighbours
            order = np.argsort(parent, kind="stable")
            parent, child = parent[order], child[order]
            rank = np.arange(parent.size) - np.searchsorted(parent, parent)
            keep = rank < R // 2
            parent, child, rank = parent[keep], child[keep], rank[keep]
            rows = np.asarray(adj[parent])
            filled = rows >= 0
            load = np.where(filled, indegree[np.where(filled, rows, 0)], np.iinfo(np.int64).max)
            slot = np.argsort(-load, axis=1, kind="stable")[np.arange(parent.size), rank]
            old = rows[np.arange(parent.size), slot]
            np.subtract.at(indegree, old[old >= 0], 1)
            np.add.at(indegree, child, 1)
            adj[parent, slot] = child.astype(np.int32)
            touched = np.unique(parent)
            has_free[touched] = (np.asarray(adj[touched]) < 0).any(axis=1)
            added += child.size
            seen = explore(seen, child)
            note(f"connect: round {rounds}: {child.size:,} edges added, {int(n - seen.sum()):,} still unreachable "
                 f"({time.time() - t0:.0f}s)")
        # check again from scratch
        seen = explore(np.zeros(n, dtype=bool), entries[:1])
    adj.flush()
    info = {"unreachable_before": unreachable_start, "edges_added": added, "rounds": rounds,
            "unreachable_after": int(n - seen.sum())}
    with open(w("connect.json"), "w") as f:
        json.dump(info, f)
    note(f"connect: {info}")


def peak_rss_mb():
    # build report only; the resource module does not exist on Windows
    try:
        import resource
    except ImportError:
        return None
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
