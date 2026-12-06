"""
One query, steps 1-4 of VecDB.retrieve_one:
  1. read_meta: codebook, scales and entry points from meta.bin.
  2. graph_walk: best-first search on the navigation codes, with staged
     code reads and the learned stop model.
  3. refine_set / residual_lut: the residual code for the best candidates.
  4. rerank helpers: int8 copies, int8 + residual, exact float32 rows.
"""

import heapq
import math
import os
import time
from bisect import bisect_right

import numpy as np

from .config import (ADAPTIVE_FROM, ADJ_SLOTS_FILE, ADJ_SLOT_BYTES, C, DIMENSION, EARLY_PATIENCE_FRAC,
                     EARLY_STOP_MIN, FINE_STAGE_MAX, FLOAT32_VECTOR_BYTES, GAP_CLASSES, GAUSS_LEVELS, META_FILE,
                     META_MAGIC, NARROW_STOP_EVERY, NARROW_STOP_EVERY_LOW, NAV_BITS, NAV_BYTES, NAV_CB_BYTES,
                     NAV_CODES_FILE, NAV_M, PARENT_FIT, PARENT_STAGES, PARENT_Z, REFINE_CAP_LINE, REFINE_FACTOR,
                     REFINE_MARGIN, REFINE_MARGIN_LINE, RERANK_MARGIN, RERANK_MARGIN_LINE, SEED_ENTRIES,
                     SMALL_STOP_EXP, SMALL_STOP_FILE, SMALL_STOP_MISS, SMALL_STOP_REF, STAGE_BYTES_MID,
                     STAGE_BYTES_NARROW, STAGE_BYTES_WIDE, STAGE_GROUP, STAGE_Z_MID, STAGE_Z_NARROW, STAGE_Z_WIDE,
                     STOP_EVERY, STOP_MIN_WIDTH, STOP_MISS, STOP_MISS_EXP, STOP_MODEL_FILE, STOP_MODEL_WIDTH,
                     STOP_TUNE_MAX_WIDTH, WALK_COST_CAP, WIDE_FROM, WIDE_REFINE_CAP, WIDE_REFINE_FROM,
                     WIDE_REFINE_MARGIN)
from .codes import adc_table, code_scores, decode_codebook, decode_list, gap_decoder, lookup_table
from .storage import pread


# ----------------------------------------------------------------------
# Step 1: the meta file
# ----------------------------------------------------------------------
def read_meta(reader, index_dir):
    """Reads meta.bin (one read). Returns a dict with what the query needs
    and the dist_bytes of what it compares against right away (codebook,
    entry codes) plus the two scale vectors (they get multiplied with the
    query).

    Layout: magic (4 bytes), number of entry points (2), two build counts
    (2 + 2, not used by queries), gap code lengths, the dimension order of
    the navigation code, the navigation codebook, the residual scale and the
    int8 scale (float16 per dimension), the entry ids (uint32) and their
    navigation codes."""
    raw = reader.read_file(os.path.join(index_dir, META_FILE))
    if int.from_bytes(raw[0:4], "little") != META_MAGIC:
        raise ValueError(f"{index_dir} has no meta file of this index version")
    n_entries = int.from_bytes(raw[4:6], "little")
    pos = 10
    lengths = [int(x) for x in raw[pos:pos + GAP_CLASSES]]
    pos += GAP_CLASSES
    perm = np.frombuffer(raw, dtype=np.uint8, count=DIMENSION, offset=pos).astype(np.int64)
    pos += DIMENSION
    nav_cb = decode_codebook(raw[pos:pos + NAV_CB_BYTES], NAV_M, NAV_BITS)
    pos += NAV_CB_BYTES
    ref_scale = np.frombuffer(raw, dtype="<f2", count=DIMENSION, offset=pos).astype(np.float32)
    pos += 2 * DIMENSION
    int8_scale = np.frombuffer(raw, dtype="<f2", count=DIMENSION, offset=pos).astype(np.float32)
    pos += 2 * DIMENSION
    e_ids = np.frombuffer(raw, dtype="<u4", count=n_entries, offset=pos).astype(np.int64)
    pos += 4 * n_entries
    e_codes = np.frombuffer(raw, dtype=np.uint8, count=n_entries * NAV_BYTES, offset=pos).reshape(
        n_entries, NAV_BYTES)
    hdr = {"perm_nav": perm, "gap_decoder": gap_decoder(lengths), "nav_cb": nav_cb,
           "ref_scale": ref_scale, "int8_scale": int8_scale, "e_ids": e_ids, "e_codes": e_codes}
    dist = NAV_CB_BYTES + 2 * DIMENSION + 2 * DIMENSION + n_entries * NAV_BYTES
    return hdr, dist


# ----------------------------------------------------------------------
# Step 2: the graph walk
# ----------------------------------------------------------------------
def graph_walk(reader, index_dir, q, width, top_k, hdr, deadline, stopped):
    """Best-first search keeping the `width` best candidates. Returns the ids
    and navigation scores of every vector we scored (in the order they were
    scored) and the dist_bytes."""
    codes_path = os.path.join(index_dir, NAV_CODES_FILE)
    codes_fd = reader.fd(codes_path)
    if codes_fd is None:
        raise IOError(f"{codes_path} must be one file, not split")
    read_list = neighbour_list_reader(reader, os.path.join(index_dir, ADJ_SLOTS_FILE), hdr["gap_decoder"])

    # tab[b, x, :] = what code byte b adds to this query's score when it is x
    tab = adc_table(lookup_table(hdr["nav_cb"], q[hdr["perm_nav"]]))
    contrib = tab.sum(axis=2, dtype=np.float64)
    rank = byte_rank(contrib, width)
    staged_plan = staged_read_plan(contrib, rank, width)
    parent_plan = parent_read_plan(contrib, rank)

    scored, seeds = pick_seeds(contrib, hdr)
    model, every, stop_at = load_stop_model(reader, index_dir, width)
    state = StopState(scored.values())
    h100 = state.heaps[100]

    # best = min-heap of the `width` best (score, id) in the candidate list
    # frontier = max-heap of candidates not expanded yet
    # bar = min-heap of the `width` best scores seen so far (also the ones we
    #       did not push); a new vector that can't beat bar[0] is dropped
    best, frontier = [], []
    considered, expanded = set(), set()
    full_codes = {}      # navigation codes read whole this query (parents of later reads)

    def consider(u, s):
        considered.add(u)
        if len(best) < width:
            heapq.heappush(best, (s, u))
            heapq.heappush(frontier, (-s, u))
        elif s > best[0][0]:
            heapq.heapreplace(best, (s, u))
            heapq.heappush(frontier, (-s, u))

    # dict.fromkeys drops duplicate seeds but keeps their order
    for u in dict.fromkeys(seeds):
        consider(u, scored[u])
    bar = sorted(scored.values(), reverse=True)[:width]
    heapq.heapify(bar)

    dist_bytes = 0
    step = -1
    skipped = 0          # neighbours dropped by the staged reads
    cost_cap = WALK_COST_CAP or math.inf
    dist_weight = C / FLOAT32_VECTOR_BYTES
    while frontier:
        if time.perf_counter() >= deadline:
            if stopped is not None:
                stopped[0] = True
            break
        if reader.bytes_read + dist_weight * dist_bytes >= cost_cap:
            break
        neg, v = heapq.heappop(frontier)
        step += 1
        if len(best) >= width and -neg < best[0][0]:
            break        # not in the candidate list anymore, so nothing better is left
        if model is not None and step % every == 0:
            inputs = state.inputs(step, len(scored) + skipped, -neg)
            if stop_score(model, inputs) >= stop_at:
                break
            if (EARLY_PATIENCE_FRAC and width >= EARLY_STOP_MIN
                    and (step - state.last[10]) >= int(EARLY_PATIENCE_FRAC * width)):
                break
        if v in expanded:
            continue
        expanded.add(v)

        # split v's neighbours into new ones and ones scored up front
        new, known = [], []
        for u in read_list(v):
            if u not in considered:
                if u in scored:
                    known.append(u)
                else:
                    new.append(u)
        considered.update(new)

        # score the new ones: the whole code while the list is not full yet,
        # else a few bytes at a time (dropping the hopeless ones early)
        if new:
            count = len(new)
            parent_code = full_codes.get(v)
            if len(bar) < width:
                codes, scores, spent = score_full(reader, codes_path, new, tab)
            elif parent_code is not None:
                new, codes, scores, spent = score_with_parent(
                    reader, codes_fd, codes_path, new, tab, contrib, parent_code, parent_plan, bar[0])
            else:
                new, codes, scores, spent = score_staged(reader, codes_path, new, tab, contrib,
                                                         staged_plan, bar[0])
            dist_bytes += spent
            skipped += count - len(new)

        if new:
            for u, c in zip(new, codes):
                full_codes[u] = c
            for u, s in zip(new, scores.tolist()):
                scored[u] = s
                if len(bar) < width:
                    heapq.heappush(bar, s)
                elif s > bar[0]:
                    heapq.heapreplace(bar, s)
                if len(h100) < 100 or s > h100[0]:     # otherwise it changes nothing
                    state.add(s, step)
                if len(best) < width:
                    heapq.heappush(best, (s, u))
                    heapq.heappush(frontier, (-s, u))
                elif s > best[0][0]:
                    heapq.heapreplace(best, (s, u))
                    heapq.heappush(frontier, (-s, u))
        for u in known:
            consider(u, scored[u])

    ids = np.fromiter(scored.keys(), dtype=np.int64, count=len(scored))
    scores = np.fromiter(scored.values(), dtype=np.float32, count=len(scored))
    return ids, scores, dist_bytes


def neighbour_list_reader(reader, slots_path, decoder):
    """Returns read_list(v): the neighbour ids of v. One 128-byte slot per
    vector: a length byte, then the coded list. Only length + 1 bytes are
    read. Every part of a split file holds whole slots, so a slot is read
    from its part directly."""
    starts, fds, _ = reader.open(slots_path)
    if any(s % ADJ_SLOT_BYTES for s in starts):
        raise IOError(f"{slots_path}: a part does not hold whole slots")
    first_slot = [s // ADJ_SLOT_BYTES for s in starts]

    def read_list(v):
        i = bisect_right(first_slot, v) - 1
        fd, offset = fds[i], (v - first_slot[i]) * ADJ_SLOT_BYTES
        head = pread(fd, 1, offset)
        if len(head) != 1:
            raise IOError(f"short read from {slots_path} at slot {v}")
        length = head[0]
        packed = pread(fd, length, offset + 1) if length else b""
        if len(packed) != length:
            raise IOError(f"short read from {slots_path} at slot {v}")
        reader.bytes_read += 1 + length
        return decode_list(packed, v, decoder) if length else []

    return read_list


def pick_seeds(contrib, hdr):
    """Scores the entry points from meta.bin (their codes came with it).
    Returns {id: score} and the seeds: the SEED_ENTRIES best + the root."""
    e_ids = hdr["e_ids"]
    e_scores = contrib[np.arange(NAV_BYTES)[None, :], hdr["e_codes"]].sum(axis=1)
    scored = dict(zip(e_ids.tolist(), e_scores.tolist()))
    by_score = np.argsort(-e_scores, kind="stable")
    seeds = [int(e_ids[i]) for i in by_score[:SEED_ENTRIES]] + [int(e_ids[0])]
    return scored, seeds


# ---- reading codes a few bytes at a time ----
def byte_rank(contrib, width):
    # code bytes ordered by how much they vary for this query, most first
    # (from L = FINE_STAGE_MAX in groups of STAGE_GROUP bytes)
    var = contrib.var(axis=1)
    g = STAGE_GROUP if width >= FINE_STAGE_MAX else 1
    groups = np.argsort(-var.reshape(-1, g).sum(axis=1), kind="stable")
    return (groups[:, None] * g + np.arange(g)).ravel()


def byte_runs(cols):
    # sorted byte positions -> list of (start, length) runs
    runs = []
    for c in cols.tolist():
        if runs and runs[-1][0] + runs[-1][1] == c:
            runs[-1][1] += 1
        else:
            runs.append([c, 1])
    return [tuple(r) for r in runs]


def staged_read_plan(contrib, rank, width):
    """The steps of score_staged. Per step: the byte runs to read, their
    positions, and the lift = mean + z * std of what the bytes not read yet
    can add. Then the runs and positions of the bytes left."""
    mean = contrib.mean(axis=1)
    var = contrib.var(axis=1)
    if width < WIDE_FROM:
        stage_bytes, stage_z = STAGE_BYTES_NARROW, STAGE_Z_NARROW
    elif width < FINE_STAGE_MAX:
        stage_bytes, stage_z = STAGE_BYTES_MID, STAGE_Z_MID
    else:
        stage_bytes, stage_z = STAGE_BYTES_WIDE, STAGE_Z_WIDE
    tests = []
    start = 0
    for k, z in zip(stage_bytes, stage_z):
        cols = np.sort(rank[start:k])
        rest = rank[k:]
        lift = float(mean[rest].sum() + z * math.sqrt(var[rest].sum()))
        tests.append((byte_runs(cols), cols, lift))
        start = k
    cols = np.sort(rank[start:])
    return tests, byte_runs(cols), cols


def parent_read_plan(contrib, rank):
    """The steps of score_with_parent: one byte per step, in `rank` order.
    Per step: the byte, what each of its 256 values adds (a list), the bytes
    not read yet, and (base, b) of the bound on what they can add:
        base + b * (what the parent's code scores on them)
    Also returns the bytes of all steps and the last byte."""
    mean = contrib.mean(axis=1)
    var = contrib.var(axis=1)
    steps = []
    for k in PARENT_STAGES:
        byte = int(rank[k - 1])
        rest = rank[k:]
        mu = float(mean[rest].sum())
        sd = math.sqrt(float(var[rest].sum()))
        a, b, c, sres = PARENT_FIT[k - 1]
        steps.append((byte, contrib[byte].tolist(), rest, a * sd + c * mu + PARENT_Z * sres * sd, b))
    step_bytes = np.array([step[0] for step in steps])
    return steps, step_bytes, int(rank[PARENT_STAGES[-1]])


def score_full(reader, codes_path, new, tab):
    """Reads the whole code of every vector in `new`.
    Returns the codes, the scores and the dist_bytes."""
    raw = reader.read_at(codes_path, NAV_BYTES, new, NAV_BYTES)
    codes = np.frombuffer(raw, dtype=np.uint8).reshape(len(new), NAV_BYTES)
    return codes, code_scores(tab, codes), len(new) * NAV_BYTES


def score_staged(reader, codes_path, new, tab, contrib, plan, bar_min):
    """Reads the codes of `new` a few bytes at a time (see STAGE_BYTES_*) and
    drops a vector as soon as it can't beat bar_min. Returns the vectors
    left, their codes and scores (None if none is left) and the dist_bytes."""
    tests, last_runs, last_cols = plan
    codes = np.empty((len(new), NAV_BYTES), dtype=np.uint8)
    rows = np.arange(len(new))
    part = 0.0
    spent = 0
    for runs, cols, lift in tests:
        m = len(new)
        raw = reader.read_runs(codes_path, runs, new, NAV_BYTES)
        chunk = np.frombuffer(raw, dtype=np.uint8).reshape(m, cols.size)
        spent += m * cols.size
        codes[rows[:, None], cols] = chunk
        part = part + contrib[cols, chunk].sum(axis=1)
        go = part + lift >= bar_min
        new = [u for u, ok in zip(new, go.tolist()) if ok]
        if not new:
            return new, None, None, spent
        rows = rows[go]
        part = part[go]
    m = len(new)
    raw = reader.read_runs(codes_path, last_runs, new, NAV_BYTES)
    codes[rows[:, None], last_cols] = np.frombuffer(raw, dtype=np.uint8).reshape(m, last_cols.size)
    spent += m * last_cols.size
    codes = codes[rows]
    return new, codes, code_scores(tab, codes), spent


def score_with_parent(reader, codes_fd, codes_path, new, tab, contrib, parent_code, plan, bar_min):
    """Same as score_staged, but the bound on the bytes not read yet comes
    from the parent's code (see PARENT_FIT). One byte per step and per
    vector, so a hopeless vector costs only the bytes read until it fails."""
    steps, step_bytes, last_byte = plan
    parent = contrib[np.arange(NAV_BYTES), parent_code]     # what the parent scores on each byte
    tests = [(byte, values, base + b * float(np.add.reduce(parent[rest])))
             for byte, values, rest, base, b in steps]
    survivors, survivor_bytes = [], []
    nread = 0
    try:
        for u in new:
            offset = u * NAV_BYTES
            part = 0.0
            got = []
            for byte, values, bound in tests:
                x = pread(codes_fd, 1, offset + byte)[0]
                got.append(x)
                part = part + values[x]
                if not (part + bound >= bar_min):
                    break
            else:
                survivors.append(u)
                survivor_bytes.append(got)
            nread += len(got)
    except IndexError:
        raise IOError(f"short read from {codes_path}") from None
    reader.bytes_read += nread
    if not survivors:
        return survivors, None, None, nread
    m = len(survivors)
    codes = np.empty((m, NAV_BYTES), dtype=np.uint8)
    codes[:, step_bytes] = np.array(survivor_bytes, dtype=np.uint8)
    raw = reader.read_at(codes_path, 1, survivors, NAV_BYTES, start=last_byte)
    codes[:, last_byte] = np.frombuffer(raw, dtype=np.uint8)
    return survivors, codes, code_scores(tab, codes), nread + m


# ---- learned stop ----
class StopState:
    """What the stop model looks at: the 10/30/100 best scores so far, when a
    new vector last got into the top 10 / top 30, and the 10th best score at
    every checkpoint."""

    def __init__(self, scores):
        ordered = sorted(scores, reverse=True)
        self.heaps = {}
        for k in (10, 30, 100):
            h = ordered[:k]
            heapq.heapify(h)
            self.heaps[k] = h
        self.last = {10: 0, 30: 0}
        self.history = []

    def add(self, s, step):
        for k, h in self.heaps.items():
            if len(h) < k:
                heapq.heappush(h, s)
            elif s > h[0]:
                heapq.heapreplace(h, s)
            else:
                continue
            if k in self.last:
                self.last[k] = step + 1

    def inputs(self, step, n_scored, popped):
        h10, h100 = self.heaps[10], self.heaps[100]
        s1 = max(h10) if h10 else -1.0
        s10 = h10[0] if len(h10) == 10 else -1.0
        s100 = h100[0] if len(h100) == 100 else -1.0
        self.history.append(s10)
        past = self.history
        since10 = step - self.last[10]
        since30 = step - self.last[30]
        near = 0
        if s10 > -1:
            for s in h100:
                if s >= s10 - 0.02:
                    near += 1
        return (math.log1p(step), math.log1p(n_scored), s1, s10, s1 - s10, s10 - s100,
                popped - s10, popped - s100, math.log1p(since10), math.log1p(since30),
                since10 / (step + 1), since30 / (step + 1),
                s10 - past[max(0, len(past) - 3)],
                s10 - past[max(0, len(past) - 9)],
                s10 - past[max(0, len(past) - 33)],
                near / 100.0)


def load_stop_model(reader, index_dir, width):
    """The stop model for this width: (model, check every n steps, stop
    threshold). model is None below STOP_MIN_WIDTH: never stop early."""
    if width < STOP_MIN_WIDTH:
        return None, 0, 0.0
    if width >= WIDE_FROM:
        model = read_stop_model(reader, os.path.join(index_dir, STOP_MODEL_FILE))
        miss = STOP_MISS * (width / STOP_MODEL_WIDTH) ** -STOP_MISS_EXP
        return model, STOP_EVERY, math.log((1 - miss) / miss)
    model = read_stop_model(reader, os.path.join(index_dir, SMALL_STOP_FILE))
    every = NARROW_STOP_EVERY_LOW if width <= STOP_TUNE_MAX_WIDTH else NARROW_STOP_EVERY
    miss = SMALL_STOP_MISS * min(1.0, SMALL_STOP_REF / width) ** SMALL_STOP_EXP
    return model, every, math.log((1 - miss) / miss)


def read_stop_model(reader, path):
    """Boosted trees (heap order, node i -> children 2i+1, 2i+2). Byte 0-1:
    number of trees, byte 2: depth (low 5 bits) + layout flag, byte 3:
    number of inputs. Two layouts:
      flag 64  (stop_model.bin): split inputs as 4 bits, float16
               thresholds, float16 leaf values, float16 bias.
      flag 128 (stop_narrow_small.bin): per input a float16 start and step
               of a threshold grid, split inputs as 4 bits, thresholds as
               grid index (255 = always left), float16 scale + int8 leaf
               values, float16 bias.
    Returns (split, threshold, value, bias) as python lists."""
    raw = reader.read_file(path)
    n_trees = int.from_bytes(raw[:2], "little")
    depth = raw[2] & 31
    n_inputs = raw[3]
    inner = (1 << depth) - 1
    leaves = 1 << depth
    n = n_trees * inner
    if raw[2] & 64 and not raw[2] & 32:
        o = 4
        nib = np.frombuffer(raw, dtype=np.uint8, count=(n + 1) // 2, offset=o)
        split = np.stack([nib >> 4, nib & 15], axis=1).ravel()[:n].astype(np.intp).reshape(n_trees, inner)
        o += (n + 1) // 2
        threshold = np.frombuffer(raw, dtype="<f2", count=n, offset=o).reshape(n_trees, inner)
        o += 2 * n
        value = np.frombuffer(raw, dtype="<f2", count=n_trees * leaves, offset=o).reshape(n_trees, leaves)
        o += 2 * n_trees * leaves
        bias = float(np.frombuffer(raw, dtype="<f2", count=1, offset=o)[0])
    elif raw[2] & 128:
        grid = np.frombuffer(raw, dtype="<f2", count=2 * n_inputs, offset=4).astype(np.float64)
        lo, step = grid[:n_inputs], grid[n_inputs:]
        o = 4 + 4 * n_inputs
        nib = np.frombuffer(raw, dtype=np.uint8, count=(n + 1) // 2, offset=o)
        split = np.stack([nib >> 4, nib & 15], axis=1).ravel()[:n].astype(np.intp).reshape(n_trees, inner)
        o += (n + 1) // 2
        code = np.frombuffer(raw, dtype=np.uint8, count=n, offset=o).reshape(n_trees, inner)
        threshold = np.where(code == 255, np.inf, lo[split] + (code + 0.5) * step[split])
        o += n
        scale = float(np.frombuffer(raw, dtype="<f2", count=1, offset=o)[0])
        value = np.frombuffer(raw, dtype=np.int8, count=n_trees * leaves, offset=o + 2)
        value = value.reshape(n_trees, leaves) * scale
        bias = float(np.frombuffer(raw, dtype="<f2", count=1, offset=o + 2 + n_trees * leaves)[0])
    else:
        raise ValueError(f"{path}: unknown stop model layout")
    return (split.astype(np.intp).tolist(), threshold.astype(np.float64).tolist(),
            value.astype(np.float64).tolist(), bias)


def stop_score(model, inputs):
    # log-odds that stopping now is safe. values are float16 numbers added in
    # float64 so the order of the sum does not matter (it is exact)
    split, threshold, value, bias = model
    inner = len(split[0])
    depth = inner.bit_length()
    total = 0.0
    for t in range(len(split)):
        node = 0
        for _ in range(depth):
            if inputs[split[t][node]] > threshold[t][node]:
                node = 2 * node + 2
            else:
                node = 2 * node + 1
        total += value[t][node - inner]
    return bias + total


# ----------------------------------------------------------------------
# Step 3: refinement with the residual code
# ----------------------------------------------------------------------
def refine_set(scores, width, top_k):
    # the 1.5 * L best navigation scores, only those near the k-th best
    keep = top_indices(scores, max(top_k, math.ceil(REFINE_FACTOR * width)))
    if keep.size <= top_k:
        return keep
    kth = np.partition(scores[keep], keep.size - top_k)[keep.size - top_k]
    s10 = float(kth)
    margin = adaptive_refine_margin(s10, width)
    keep = keep[scores[keep] >= kth - margin]
    cap = adaptive_refine_cap(s10, width)
    if cap is not None and keep.size > cap:
        keep = keep[np.argpartition(-scores[keep], cap - 1)[:cap]]
    return keep


def clip_line(x, x0, y0, slope, lo, hi):
    return float(min(hi, max(lo, y0 - slope * (x - x0))))


def adaptive_refine_margin(s10, width):
    if width < ADAPTIVE_FROM:
        return REFINE_MARGIN
    margin = clip_line(s10, *REFINE_MARGIN_LINE)
    return margin * WIDE_REFINE_MARGIN if width >= WIDE_REFINE_FROM else margin


def adaptive_refine_cap(s10, width):
    # None (no cap) below ADAPTIVE_FROM
    if width < ADAPTIVE_FROM:
        return None
    cap = clip_line(s10, *REFINE_CAP_LINE)
    if width >= WIDE_REFINE_FROM:
        cap *= WIDE_REFINE_CAP
    return int(round(cap))


def adaptive_rerank_margin(s10, width):
    if width < ADAPTIVE_FROM:
        return RERANK_MARGIN
    return clip_line(s10, *RERANK_MARGIN_LINE)


def residual_lut(q, ref_scale):
    # lut[j, c] for the residual code: 2 bits per dimension, 4 levels of a
    # gaussian times the dimension's scale (low 2 bits = even dimension)
    a = (q * ref_scale)[:, None] * GAUSS_LEVELS[None, :]          # 64 x 4
    c = np.arange(16)
    return (a[0::2][:, c & 3] + a[1::2][:, c >> 2]).astype(np.float64)


def top_indices(scores, k):
    # indices of the k largest scores (any order)
    if k >= scores.size:
        return np.arange(scores.size)
    return np.argpartition(-scores, k - 1)[:k]


# ----------------------------------------------------------------------
# Step 4: rerank helpers
# ----------------------------------------------------------------------
def database_rows(reader, path, ids):
    # index ids -> database rows (4 bytes each, read in id order)
    order = np.argsort(ids, kind="stable")
    raw = reader.read_at(path, 4, ids[order].tolist(), 4)
    rows = np.empty(ids.size, dtype=np.int64)
    rows[order] = np.frombuffer(raw, dtype="<u4")
    return rows


def boundary_split(scores, k, margin):
    # If every score is within `margin` of the true one: which candidates are
    # surely in the top k, and which we can't tell yet. The rest are out.
    n = scores.size
    if n <= k:
        return np.arange(n), np.empty(0, dtype=np.int64)
    order = np.argsort(-scores, kind="stable")
    s = scores[order]
    kth, next_score = s[k - 1], s[k]
    sure = s[:k] > next_score + 2 * margin
    unsure = np.concatenate([order[:k][~sure], order[k:][s[k:] >= kth - 2 * margin]])
    return order[:k][sure], unsure


def exact_scores(vectors, q):
    # cosine in float64 (near duplicates can differ by less than a float32 step)
    v64 = vectors.astype(np.float64)
    norms = np.sqrt((v64 * v64).sum(axis=1))
    norms[norms == 0] = 1.0
    return (v64 * q.astype(np.float64)).sum(axis=1) / norms


def int8_scores(sq, q, scale):
    # row by row in float64 so a score doesn't depend on the other rows
    return (sq.astype(np.float64) * (q.astype(np.float64) * scale)).sum(axis=1)


def fine_scores(int8_score, residual, q, fine_scale):
    # int8 score + residual layer, and the error bound for this query
    # (every coordinate is within fine_scale / 2 of the real one)
    q64 = q.astype(np.float64)
    fine = int8_score + (residual.astype(np.float64) * (q64 * fine_scale)).sum(axis=1)
    bound = float((np.abs(q64) * fine_scale).sum()) / 2
    return fine, bound
