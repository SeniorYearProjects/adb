"""
The learned stop's model (stop_model.bin): boosted decision trees on the
state of a wide walk, trained on traced walks of practice queries.

extract reads the traced wide walks that calibrate.py collect --deep 1 writes
(collect turns every stop off, so each walk runs to its end) and keeps, at
every checkpoint, the inputs the search computes there and the hits and cost
of stopping there and of the whole traced walk.  A checkpoint is labelled
"stopping here loses no hit" when it already has every hit of the whole walk.

compare fits, for a grid of tree counts and depths, gradient-boosted trees
on that label (and a logistic model as the baseline) on one half of the
queries and replays the other half: for every model the cost at which a stop
at the first checkpoint with probability >= 1 - miss reaches a given recall,
the model as stored (float16) and its size, which every wide search reads.
export fits one model on every checkpoint and writes it in the format
_read_stop_model() reads, plus the two half-query models calibrate.py knobs
--cross-fit replays each query with (a model replayed on the queries it was
fitted on looks better than it is).

    python experiments/stopping.py extract --index data/OpenSubtitles_en_20M_emb_64_v17_index \
        --traces data/traces_tune_deep --out data/stop_tune.npz
    python experiments/stopping.py compare data/stop_tune.npz --trees 32,64,128 --depth 2,3,4
    python experiments/stopping.py export data/stop_tune.npz --trees 64 --depth 3 --out data/stop_model.bin
"""
import argparse
import importlib.util
import itertools
import os
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("calibrate_for_stopping", os.path.join(HERE, "calibrate.py"))
cal = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cal)
V = cal.V
RECALLS = (0.95, 0.97, 0.98, 0.985, 0.99, 0.993)
MISSES = np.geomspace(1e-4, 0.5, 80)


def load(path):
    d = dict(np.load(path))
    d["done"] = (d["hits"] >= d["end_hits"][d["query"]]).astype(int)
    return d


def extract_query(i):
    d = np.load(os.path.join(cal._DATA["dir"], f"q{i}.npz"))
    steps, fixed = d["steps"], cal._DATA["fixed"]
    nav, refined, ids, rows = d["nav"], d["refined"], d["ids"], d["rows"]
    rescore = cal._Rescorer(d["query"], ids, rows)
    truth = set(cal._DATA["truth"][i].tolist())
    popped, n_before = steps[:, 0], steps[:, 1].astype(np.int64)
    walk_cost = steps[:, 2] + 100 * steps[:, 3] / 256 + fixed["header"]
    at, inputs = cal.checkpoint_inputs(nav, n_before, popped)
    plan = V._search_plan(cal._DATA["max_width"], 10)
    hits, cost = [], []
    for t in np.r_[at, popped.size - 1]:
        h, extra = cal.final_stage(nav, refined, rescore, d["query"], ids, rows, int(n_before[t]), plan, truth,
                                   fixed)[(0, 0)]
        hits.append(h)
        cost.append(walk_cost[t] + extra)
    return np.array(inputs, dtype=np.float64), at, np.array(hits[:-1]), np.array(cost[:-1]), hits[-1], cost[-1]


def extract(args):
    nq, max_width = cal.load_set(args.traces, args.index)
    if not int(np.load(os.path.join(args.traces, "meta.npz"))["deep"]):
        V.STOP_EVERY = V.NARROW_STOP_EVERY      # narrow walks: the narrow model's checkpoints
    cal._DATA["max_width"] = max_width
    cal.REFINE_MARGINS, cal.RERANK_MARGINS = [[m] for m in V._final_margins(max_width)]
    with Pool(args.workers) as pool:
        parts = pool.map(extract_query, range(nq), chunksize=4)
    query = np.concatenate([np.full(p[1].size, q) for q, p in enumerate(parts)])
    np.savez(args.out, inputs=np.concatenate([p[0] for p in parts]), step=np.concatenate([p[1] for p in parts]),
             hits=np.concatenate([p[2] for p in parts]), cost=np.concatenate([p[3] for p in parts]), query=query,
             end_hits=np.array([p[4] for p in parts]), end_cost=np.array([p[5] for p in parts]),
             max_width=max_width)
    print(f"{nq} queries, {query.size:,} checkpoints -> {args.out}")


def stops(prob, d, miss):
    """Mean recall and cost when every query stops at its first checkpoint
    with prob >= 1 - miss, else at the end of its trace."""
    hits, cost = d["end_hits"].astype(np.float64).copy(), d["end_cost"].astype(np.float64).copy()
    fire = np.flatnonzero(prob >= 1 - miss)
    q, first = np.unique(d["query"][fire], return_index=True)      # checkpoints are in query, step order
    hits[q], cost[q] = d["hits"][fire[first]], d["cost"][fire[first]]
    return hits.mean() / 10, cost.mean()


def cost_at_recalls(prob, d):
    """For every recall of RECALLS: the lowest mean cost of a miss level whose
    stops reach it (None if none does)."""
    runs = [stops(prob, d, m) for m in MISSES]
    return [min((c for r, c in runs if r >= target), default=None) for target in RECALLS]


GRID_LEVELS = 255          # packed models: input codes 0..254; threshold code 255: always left


def make_grid(x):
    """Per input, the float16 start and step of a grid of GRID_LEVELS values
    over its 0.1% .. 99.9% range."""
    lo, hi = np.quantile(x, 0.001, axis=0), np.quantile(x, 0.999, axis=0)
    lo = lo.astype("<f2").astype(np.float64)
    step = ((hi - lo) / (GRID_LEVELS - 1)).astype("<f2").astype(np.float64)
    return lo, np.where(step > 0, step, 1.0)


def to_codes(x, grid):
    lo, step = grid
    return np.clip(np.floor((x - lo) / step + 0.5), 0, GRID_LEVELS - 1)


def fit_trees(x, y, trees, depth, seed=0, packed=False):
    """Packed models are fitted on the inputs' grid codes, so that every
    threshold is a grid point and fits in one byte."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    model = HistGradientBoostingClassifier(max_iter=trees, max_depth=depth, max_leaf_nodes=None, learning_rate=0.1,
                                           l2_regularization=1.0, min_samples_leaf=200, early_stopping=False,
                                           random_state=seed)
    model.grid = make_grid(x) if packed else None
    return model.fit(to_codes(x, model.grid) if packed else x, y)


def complete_trees(model, depth):
    """The trees of a fitted HistGradientBoostingClassifier as complete trees
    of `depth` in heap order: split inputs, thresholds (a row goes right where
    its input exceeds the threshold), leaf values, and the bias.  A leaf above
    full depth becomes nodes that always go left (threshold +inf) over leaves
    that all hold its value."""
    inner = (1 << depth) - 1
    n_trees = len(model._predictors)
    split = np.zeros((n_trees, inner), dtype=np.intp)
    threshold = np.full((n_trees, inner), np.inf)
    value = np.zeros((n_trees, inner + 1))
    for t, (predictor,) in enumerate(model._predictors):
        nodes = predictor.nodes
        stack = [(0, 0, 0)]                          # (node of the fitted tree, heap position, level)
        while stack:
            src, dst, level = stack.pop()
            node = nodes[src]
            if level == depth:
                assert node["is_leaf"]
                value[t, dst - inner] = node["value"]
            elif node["is_leaf"]:
                stack += [(src, 2 * dst + 1, level + 1), (src, 2 * dst + 2, level + 1)]
            else:
                split[t, dst], threshold[t, dst] = node["feature_idx"], node["num_threshold"]
                stack += [(node["left"], 2 * dst + 1, level + 1), (node["right"], 2 * dst + 2, level + 1)]
    return split, threshold, value, float(model._baseline_prediction.ravel()[0]), model.grid


def _leaf_scale(value):
    return float(np.float16(max(np.abs(value).max(), 1e-6) / 127))


def _grid_codes(threshold):
    """Packed thresholds: a row of grid codes goes right where its code
    exceeds t, that is exceeds floor(t) + 1/2; 255 for always left."""
    finite = np.isfinite(threshold)
    return np.where(finite, np.floor(np.where(finite, threshold, 0)), 255).astype(np.int64)


def stored(trees):
    """The model as _read_stop_model() returns it after a round trip through
    the file.  Plain: thresholds, leaves and bias in float16.  Packed:
    thresholds at their grid points, leaves as int8 times one float16 scale,
    bias in float16."""
    split, threshold, value, bias, grid = trees
    if grid is None:
        return (split, threshold.astype("<f2").astype(np.float64), value.astype("<f2").astype(np.float64),
                float(np.float16(bias)))
    lo, step = grid
    code = _grid_codes(threshold)
    scale = _leaf_scale(value)
    return (split, np.where(code == 255, np.inf, lo[split] + (code + 0.5) * step[split]),
            np.clip(np.round(value / scale), -127, 127).astype(np.int8) * scale, float(np.float16(bias)))


def pack(trees, n_inputs):
    """The file _read_stop_model() reads (packed: depth + 128 in the head)."""
    split, threshold, value, bias, grid = trees
    n_trees, inner = split.shape
    if grid is None:
        head = int(n_trees).to_bytes(2, "little") + bytes([inner.bit_length(), n_inputs])
        return (head + split.astype(np.uint8).tobytes() + threshold.astype("<f2").tobytes()
                + value.astype("<f2").tobytes() + np.array([bias], dtype="<f2").tobytes())
    head = int(n_trees).to_bytes(2, "little") + bytes([inner.bit_length() + 128, n_inputs])
    nib = split.astype(np.uint8).ravel()
    nib = np.concatenate([nib, np.zeros(nib.size % 2, dtype=np.uint8)])
    scale = _leaf_scale(value)
    return (head + np.concatenate(grid).astype("<f2").tobytes() + ((nib[0::2] << 4) | nib[1::2]).tobytes()
            + _grid_codes(threshold).astype(np.uint8).tobytes() + np.array([scale], dtype="<f2").tobytes()
            + np.clip(np.round(value / scale), -127, 127).astype(np.int8).tobytes()
            + np.array([bias], dtype="<f2").tobytes())


def scores(model, x, chunk=1 << 14):
    """V._stop_scores() in blocks of rows, so that big models fit in memory."""
    return np.concatenate([V._stop_scores(model, x[s:s + chunk]) for s in range(0, len(x), chunk)])


def logistic_prob(x_train, y_train, x_test):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(x_train)
    model = LogisticRegression(max_iter=5000, C=1.0).fit(scaler.transform(x_train), y_train)
    return model.predict_proba(scaler.transform(x_test))[:, 1]


def compare(args):
    d = load(args.data)
    nq, n_inputs = d["end_hits"].size, d["inputs"].shape[1]
    print(f"{nq} queries, {d['query'].size:,} checkpoints, {d['done'].mean():.3f} of them lose nothing; "
          f"whole traced walks: recall {d['end_hits'].mean() / 10:.4f}, cost {d['end_cost'].mean() / 1e3:.0f}K")
    fold = np.random.default_rng(0).permutation(nq) % 2
    models = {"logistic": None}
    models.update({f"trees {t}x{dp}": (t, dp) for t, dp in itertools.product(args.trees, args.depth)})
    prob = {name: np.zeros(d["query"].size) for name in models}
    size = {"logistic": 0}
    for f in (0, 1):
        train = fold[d["query"]] != f
        x, y, test = d["inputs"][train], d["done"][train], d["inputs"][~train]
        prob["logistic"][~train] = logistic_prob(x, y, test)
        for name, spec in models.items():
            if spec is None:
                continue
            trees = complete_trees(fit_trees(x, y, *spec, packed=args.packed), spec[1])
            prob[name][~train] = 1 / (1 + np.exp(-scores(stored(trees), test)))
            size[name] = len(pack(trees, n_inputs))
    print(f"out of fold, cost (K) at which the stops reach a recall of {' / '.join(map(str, RECALLS))}:")
    for name, p in prob.items():
        costs = " ".join("     -" if c is None else f"{c / 1e3:6.0f}" for c in cost_at_recalls(p, d))
        print(f"  {name:<16} {size[name]:>6} bytes  {costs}")


def export(args):
    """The model fitted on every checkpoint into args.out and, for the knob
    replay, one model per half of the queries fitted on the other half
    (args.out + ".fold0", ".fold1") with every query's half (".folds.npy")."""
    d = load(args.data)
    n_trees, depth, n_inputs = args.trees[0], args.depth[0], d["inputs"].shape[1]
    trees = complete_trees(fit_trees(d["inputs"], d["done"], n_trees, depth, packed=args.packed), depth)
    raw = pack(trees, n_inputs)
    with open(args.out, "wb") as f:
        f.write(raw)
    show = lambda p: " ".join("     -" if c is None else f"{c / 1e3:6.0f}" for c in cost_at_recalls(p, d))
    print(f"wrote {args.out} ({len(raw)} bytes); cost (K) at recall {' / '.join(map(str, RECALLS))}")
    print(f"  in sample:   {show(1 / (1 + np.exp(-scores(stored(trees), d['inputs']))))}")
    fold = np.random.default_rng(0).permutation(d["end_hits"].size) % 2
    np.save(args.out + ".folds.npy", fold)
    prob = np.zeros(d["query"].size)
    for f in (0, 1):
        train = fold[d["query"]] != f
        half = complete_trees(fit_trees(d["inputs"][train], d["done"][train], n_trees, depth, packed=args.packed),
                              depth)
        with open(f"{args.out}.fold{f}", "wb") as out:
            out.write(pack(half, n_inputs))
        prob[~train] = 1 / (1 + np.exp(-scores(stored(half), d["inputs"][~train])))
    print(f"  out of fold: {show(prob)}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--index", required=True)
    e.add_argument("--traces", required=True)
    e.add_argument("--workers", type=int, default=os.cpu_count())
    e.add_argument("--out", required=True)
    for name in ("compare", "export"):
        s = sub.add_parser(name)
        s.add_argument("data")
        s.add_argument("--trees", type=lambda t: [int(v) for v in t.split(",")], default=[64])
        s.add_argument("--depth", type=lambda t: [int(v) for v in t.split(",")], default=[3])
        s.add_argument("--packed", action="store_true", help="the packed layout (one-byte thresholds and leaves)")
        if name == "export":
            s.add_argument("--out", required=True)
    args = ap.parse_args()
    {"extract": extract, "compare": compare, "export": export}[args.cmd](args)


if __name__ == "__main__":
    main()
