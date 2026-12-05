"""
Same index as VecDB(db, new_db=True) but using every core.

vec_db's thread pools hold the GIL most of the time, so here knn, prune,
merge and codes run their blocks in forked processes (one per core) and the
partition assignment runs in threads with 1 BLAS thread each. Every block
writes only its own rows, so the result is byte-identical.

    python tools/build_index.py data/OpenSubtitles_en_20M_emb_64.dat
"""
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import vec_db  # noqa: E402
from vecsearch import build, quantization  # noqa: E402

CORES = min(os.cpu_count(), 64)    # numpy's OpenBLAS (pip wheels) crashes with more than 64 threads
POOLED = {"stage_partition", "stage_knn", "stage_prune", "stage_merge", "stage_codes"}
BLOCK = 262144      # rows per block, same as stage_codes
job = {}            # set before forking, the workers read it
maps = {}


def mapped(path, mode, shape=None):
    # one memmap per process and file
    key = (os.getpid(), path, mode)
    if key not in maps:
        if shape is None:
            maps[key] = np.load(path, mmap_mode=mode)
        else:
            maps[key] = np.memmap(path, dtype=np.int32, mode=mode, shape=shape)
    return maps[key]


def pool_map(fn, items, note, label, every):
    done, t0 = 0, time.time()
    with mp.get_context("fork").Pool(CORES) as pool:
        for i, m in enumerate(pool.imap_unordered(fn, items)):
            done += m
            if i % every == 0:
                note(f"{label}: {done:,} rows ({time.time() - t0:.0f}s)")
    os.sync()


def assign_parallel(x, centroids):
    # vec_db.assign_to_centroids with the blocks spread over threads
    step = max(64, (1 << 22) // centroids.shape[0])
    ct = np.ascontiguousarray(centroids.T)
    out = np.empty(x.shape[0], dtype=np.int32)
    span = step * max(1, -(-x.shape[0] // (step * CORES * 4)))

    def work(lo):
        for s in range(lo, min(lo + span, x.shape[0]), step):
            out[s:s + step] = np.argmax(x[s:s + step] @ ct, axis=1)

    with ThreadPoolExecutor(CORES) as ex:
        list(ex.map(work, range(0, x.shape[0], span)))
    return out


def knn_chunk(c):
    j = job
    lo, hi = j["chunk_bounds"][c], j["chunk_bounds"][c + 1]
    rows = np.sort(j["order"][j["starts"][lo]:j["starts"][hi]])
    if rows.size == 0:
        return 0
    best_i, best_s = vec_db.knn_for_rows(j["X"], rows, j["centroids"], j["order"], j["starts"],
                                         j["T"], j["K"], j["probe_rows"])
    mapped(j["knn"], "r+")[rows] = best_i
    mapped(j["knn_sim"], "r+")[rows] = best_s
    return rows.size


def stage_knn_parallel(X, p, w, note, assign_file="partition_assign.i32", centroids_file="partition_centroids.f32"):
    n, K = X.shape[0], p["knn"]
    centroids = np.fromfile(w(centroids_file), dtype=np.float32).reshape(-1, vec_db.DIMENSION)
    assign = np.fromfile(w(assign_file), dtype=np.int32)
    n_leaves = centroids.shape[0]
    order = np.argsort(assign, kind="stable")
    starts = np.zeros(n_leaves + 1, dtype=np.int64)
    starts[1:] = np.cumsum(np.bincount(assign, minlength=n_leaves))
    np.lib.format.open_memmap(w("knn.npy"), mode="w+", dtype=np.int32, shape=(n, K)).flush()
    np.lib.format.open_memmap(w("knn_sim.npy"), mode="w+", dtype=np.float16, shape=(n, K)).flush()
    chunk_bounds = vec_db.leaf_chunks(starts, n_leaves, p["knn_chunk"])
    job.update(X=X, K=K, T=min(p["near_leaves"], n_leaves), order=order, starts=starts, centroids=centroids,
               chunk_bounds=chunk_bounds, probe_rows=max(1, (1 << 26) // n_leaves),
               knn=w("knn.npy"), knn_sim=w("knn_sim.npy"))
    pool_map(knn_chunk, range(len(chunk_bounds) - 1), note, "knn", 10)
    job.clear()


def prune_block(s):
    j = job
    e = min(s + j["step"], j["n"])
    knn, knn_sim = mapped(j["knn"], "r"), mapped(j["knn_sim"], "r")
    kept, kept_sim = vec_db.robust_prune(j["X"], np.arange(s, e), np.asarray(knn[s:e]), np.asarray(knn_sim[s:e]),
                                         j["R"], j["alpha"])
    mapped(j["fwd"], "r+")[s:e] = kept
    mapped(j["fwd_sim"], "r+")[s:e] = kept_sim
    return e - s


def stage_prune_parallel(X, p, w, note):
    n, R = X.shape[0], p["degree"]
    np.lib.format.open_memmap(w("fwd.npy"), mode="w+", dtype=np.int32, shape=(n, R)).flush()
    np.lib.format.open_memmap(w("fwd_sim.npy"), mode="w+", dtype=np.float16, shape=(n, R)).flush()
    job.update(X=X, n=n, R=R, step=p["chunk_rows"], alpha=p["alpha"],
               knn=w("knn.npy"), knn_sim=w("knn_sim.npy"), fwd=w("fwd.npy"), fwd_sim=w("fwd_sim.npy"))
    pool_map(prune_block, range(0, n, p["chunk_rows"]), note, "prune", 500)
    job.clear()


def merge_block(s):
    j = job
    e = min(s + j["p"]["chunk_rows"], j["n"])
    kept = vec_db.merge_block(j["X"], mapped(j["fwd"], "r"), mapped(j["fwd_sim"], "r"),
                              mapped(j["rev"], "r"), mapped(j["rev_sim"], "r"), s, e, j["p"])
    mapped(j["adj"], "r+", shape=(j["n"], j["p"]["degree"]))[s:e] = kept
    return e - s


def stage_merge_parallel(X, p, w, note):
    n, R = X.shape[0], p["degree"]
    np.memmap(w(vec_db.ADJ_FILE), dtype=np.int32, mode="w+", shape=(n, R)).flush()
    job.update(X=X, n=n, p=p, fwd=w("fwd.npy"), fwd_sim=w("fwd_sim.npy"), rev=w("rev.npy"),
               rev_sim=w("rev_sim.npy"), adj=w(vec_db.ADJ_FILE))
    pool_map(merge_block, range(0, n, p["chunk_rows"]), note, "merge", 500)
    job.clear()


def encode_block(lo):
    j = job
    x = vec_db.normalize_rows(np.asarray(j["X"][lo:lo + BLOCK]))
    perm_nav, nav_cb, _ = j["books"]
    codes = vec_db.encode_nav_codes(x, perm_nav, nav_cb, j["p"])
    out = np.memmap(j["nav_path"], dtype=np.uint8, mode="r+", shape=(j["n"], codes.shape[1]))
    out[lo:lo + x.shape[0]] = codes
    out.flush()
    return x.shape[0]


def stage_codes_parallel(X, p, w, note):
    n = X.shape[0]
    books = vec_db.train_codebooks(X, p)
    nav_path = w(vec_db.NAV_CODES_FILE)
    np.memmap(nav_path, dtype=np.uint8, mode="w+", shape=(n, p["nav_m"] * p["nav_bits"] // 8)).flush()
    job.update(X=X, n=n, p=p, books=books, nav_path=nav_path)
    pool_map(encode_block, range(0, n, BLOCK), note, "codes", 10)
    job.clear()
    vec_db.save_codebooks(w, *books)


def with_blas_threads(fn, n):
    def run(*args, **kwargs):
        with threadpool_limits(limits=n, user_api="blas"):
            return fn(*args, **kwargs)
    return run


def patch_vec_db(wrap=None):
    # swap in the parallel stages, then give each stage its BLAS threads.
    # build_index looks the stages up in vecsearch.build, and the k-means
    # helpers look assign_to_centroids up in vecsearch.quantization, so
    # those are the modules patched.
    if wrap is None:
        wrap = lambda fn, n, name: with_blas_threads(fn, n)  # noqa: E731
    build.assign_to_centroids = assign_parallel
    quantization.assign_to_centroids = assign_parallel
    build.stage_knn = stage_knn_parallel
    build.stage_prune = stage_prune_parallel
    build.stage_merge = stage_merge_parallel
    build.stage_codes = stage_codes_parallel
    for name in dir(build):
        if name.startswith("stage_"):
            threads = 1 if name in POOLED else CORES
            setattr(build, name, wrap(getattr(build, name), threads, name))


if __name__ == "__main__":
    patch_vec_db()
    db_path = sys.argv[1]
    index_dir = vec_db.VecDB(db_path, new_db=False)._index_dir()
    vec_db.build_index(db_path, index_dir, params={"threads": CORES}, log=lambda msg: print(msg, flush=True))
