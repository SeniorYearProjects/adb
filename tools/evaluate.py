"""Score the index like the course evaluator: 7 widths, recall@10, cost, score.

    python tools/evaluate.py DB QUERIES [--index DIR] [--truth FILE] [--out FILE]

Every width runs in its own process so its peak memory is measured alone.
Ground truth is exact cosine top-10 (ties: lower id first), cached in --truth.
"""
import argparse
import hashlib
import json
import math
import os
import resource
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

WIDTHS = (136, 216, 360, 1000, 2400, 9000, 22000)
TARGETS = (0.75, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99)
PENALTY = 7.12e9


def ground_truth(db_path, queries, k=10, block=1_000_000):
    rows = os.path.getsize(db_path) // 256
    X = np.memmap(db_path, dtype=np.float32, mode="r", shape=(rows, 64))
    q = queries / np.linalg.norm(queries, axis=1, keepdims=True)
    best_s = np.full((len(q), k), -np.inf, dtype=np.float32)
    best_i = np.zeros((len(q), k), dtype=np.int64)
    for start in range(0, rows, block):
        x = np.asarray(X[start:start + block])
        s = (q @ x.T) / np.linalg.norm(x, axis=1)
        top = np.argpartition(-s, k, axis=1)[:, :k + 1] if s.shape[1] > k + 1 else np.tile(np.arange(s.shape[1]), (len(q), 1))
        cs = np.concatenate([best_s, np.take_along_axis(s, top, 1)], 1)
        ci = np.concatenate([best_i, top + start], 1)
        order = np.lexsort((ci, -cs), axis=1)[:, :k]
        best_s = np.take_along_axis(cs, order, 1)
        best_i = np.take_along_axis(ci, order, 1)
    return best_i


def one_width(db_path, index, queries_path, width, out):
    import vec_db as V
    queries = np.fromfile(queries_path, dtype=np.float32).reshape(-1, 64)
    base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    db = V.VecDB(database_file_path=db_path, index_file_path=index, new_db=False)
    results, times, total_b, total_d = [], [], 0, 0
    for q in queries:
        t0 = time.perf_counter()
        r, b, d = db.retrieve_one(q, width, 10)
        times.append(time.perf_counter() - t0)
        results.append(r)
        total_b += b
        total_d += d
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    json.dump({"results": results, "bytes_read": total_b, "dist_bytes": total_d,
               "max_s": max(times), "mean_s": sum(times) / len(times),
               "peak_kb": peak, "peak_over_base_kb": peak - base}, open(out, "w"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("db")
    p.add_argument("queries")
    p.add_argument("--index")
    p.add_argument("--truth")
    p.add_argument("--out")
    p.add_argument("--width", type=int)
    p.add_argument("--part")
    a = p.parse_args()
    if a.width is not None:
        return one_width(a.db, a.index, a.queries, a.width, a.part)

    queries = np.fromfile(a.queries, dtype=np.float32).reshape(-1, 64)
    if a.truth and os.path.exists(a.truth):
        truth = np.load(a.truth)
    else:
        truth = ground_truth(a.db, queries)
        if a.truth:
            np.save(a.truth, truth)

    runs = []
    for w in WIDTHS:
        part = f"/tmp/eval_{os.getpid()}_{w}.json"
        cmd = [sys.executable, __file__, a.db, a.queries, "--width", str(w), "--part", part]
        if a.index:
            cmd += ["--index", a.index]
        subprocess.run(cmd, check=True)
        r = json.load(open(part))
        recall = float(np.mean([len(set(x) & set(t.tolist())) / 10 for x, t in zip(r["results"], truth)]))
        cost = (r["bytes_read"] + 100 * r["dist_bytes"] / 256) / len(queries)
        runs.append({"width": w, "recall": recall, "cost": cost, **{k: r[k] for k in r if k != "results"},
                     "results_sha256": hashlib.sha256(json.dumps(r["results"]).encode()).hexdigest()})
        print(f"L={w:5d} recall={recall:.4f} cost={cost:12,.0f} max={r['max_s']:.2f}s "
              f"mean={r['mean_s']:.3f}s peak={r['peak_kb'] / 1024:.0f}MB "
              f"(+{r['peak_over_base_kb'] / 1024:.0f}MB)", flush=True)

    values = []
    for t in TARGETS:
        ok = [r["cost"] for r in runs if r["recall"] >= t and r["max_s"] < 3.0]
        values.append(10 * math.log10(min(ok) if ok else PENALTY))
    score = sum(values) / len(values)
    print("targets:", " ".join(f"{t}:{v:.2f}" for t, v in zip(TARGETS, values)))
    print(f"SCORE {score:.4f}")
    if a.out:
        json.dump({"runs": runs, "values": values, "score": score}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
