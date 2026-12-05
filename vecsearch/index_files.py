"""
Writing the index files: coded neighbour-list slots, residual codes,
int8 copies, meta.bin and the small stop model.
"""

import heapq
import os

import numpy as np

from .config import (ADJ_SLOTS_FILE, ADJ_SLOT_BYTES, ANISO_ETA, DIMENSION, GAP_CLASSES, GAP_CODE_MAX, GAUSS_LEVELS,
                     INT8_FILE, INT8_RESIDUAL_FILE, META_FILE, META_MAGIC, NAV_BITS, NAV_BYTES, NAV_CB_BYTES,
                     NAV_CODEBOOK_FILE, NAV_CODES_FILE, NAV_M, RESIDUAL_BYTES, RESIDUAL_FILE, SMALL_STOP_FILE)
from .quantization import aniso_encode, normalize_rows, pq_reconstruct, spherical_kmeans
from .codes import canonical_codes, decode_codebook


def write_adjacency(adj, out_dir, chunk=1 << 14):
    # gap code lengths are fitted on a sample of 200k lists
    n = adj.shape[0]
    sample = np.sort(np.random.default_rng(0).choice(n, min(n, 200_000), replace=False))
    rows = np.asarray(adj[sample]).astype(np.int64)
    gaps_up, gaps_down, n_up, degree = list_gaps(sample, rows)
    k = np.arange(rows.shape[1])
    used = np.concatenate([k < n_up[:, None], k < (degree - n_up)[:, None]], axis=1)
    gaps = np.concatenate([gaps_up, gaps_down], axis=1)[used]
    classes = np.frexp(gaps.astype(np.float64))[1]
    counts = np.bincount(classes, minlength=GAP_CLASSES)[:GAP_CLASSES]
    lengths = gap_code_lengths(counts)

    degree = np.zeros(n, dtype=np.int64)
    slots = np.memmap(os.path.join(out_dir, ADJ_SLOTS_FILE), dtype=np.uint8, mode="w+",
                      shape=(n, ADJ_SLOT_BYTES))
    for s in range(0, n, chunk):
        rows = np.asarray(adj[s:s + chunk]).astype(np.int64)
        nodes = np.arange(s, s + rows.shape[0], dtype=np.int64)
        data, nbytes = encode_lists(nodes, rows, lengths)
        while nbytes.size and nbytes.max() >= ADJ_SLOT_BYTES:
            # list too long for its slot (rare hub): drop its last neighbour
            for r in np.flatnonzero(nbytes >= ADJ_SLOT_BYTES):
                rows[r, np.flatnonzero(rows[r] >= 0)[-1]] = -1
            data, nbytes = encode_lists(nodes, rows, lengths)
        slots[s:s + rows.shape[0]] = slot_block(data, nbytes)
        degree[s:s + rows.shape[0]] = (rows >= 0).sum(axis=1)
    slots.flush()
    return degree, lengths


def slot_block(data, nbytes):
    # one 128-byte slot per list: length byte, then the list
    block = np.zeros((nbytes.size, ADJ_SLOT_BYTES), dtype=np.uint8)
    block[:, 0] = nbytes
    mask = np.arange(ADJ_SLOT_BYTES - 1)[None, :] < nbytes[:, None]
    block[:, 1:][mask] = np.frombuffer(data, dtype=np.uint8)
    return block


def gap_code_lengths(counts):
    # huffman code lengths for the gap classes, at most GAP_CODE_MAX bits
    counts = np.maximum(np.asarray(counts, dtype=np.int64), 0)
    counts[1:] = np.maximum(counts[1:], 1)
    while True:
        heap = []
        for c, n in enumerate(counts):
            if c and n:
                heap.append((int(n), [c]))
        heapq.heapify(heap)
        lengths = [0] * GAP_CLASSES
        while len(heap) > 1:
            a = heapq.heappop(heap)
            b = heapq.heappop(heap)
            for c in a[1] + b[1]:
                lengths[c] += 1
            heapq.heappush(heap, (a[0] + b[0], a[1] + b[1]))
        if max(lengths) <= GAP_CODE_MAX:
            return lengths
        # too long, flatten the counts and try again
        counts[1:] = counts[1:] // 2 + 1


def list_gaps(nodes, nbrs):
    # padded lists (-1 = empty). neighbours above the node ascending and
    # below it descending, as gaps going outwards from the node
    valid = nbrs >= 0
    up = valid & (nbrs > nodes[:, None])
    far = np.int64(1) << 40
    above = np.sort(np.where(up, nbrs, far), axis=1)
    below = -np.sort(np.where(valid & ~up, -nbrs, far), axis=1)
    gaps_up = np.diff(np.concatenate([nodes[:, None], above], axis=1), axis=1)
    gaps_down = -np.diff(np.concatenate([nodes[:, None], below], axis=1), axis=1)
    return gaps_up, gaps_down, up.sum(axis=1), valid.sum(axis=1)


def encode_lists(nodes, nbrs, lengths):
    # Bit layout of one list: 6 bits degree, 6 bits how many are above the
    # node, then every gap = class code + the bits under its leading one.
    # MSB first, padded to whole bytes, empty list = 0 bytes.
    # Done with numpy for a whole chunk of rows at once (python is too slow
    # for 20M lists).
    codes = np.array(canonical_codes(lengths), dtype=np.int64)
    code_len = np.asarray(lengths, dtype=np.int64)
    gaps_up, gaps_down, n_up, degree = list_gaps(nodes, nbrs)
    k = np.arange(nbrs.shape[1])
    gaps = np.concatenate([gaps_up, gaps_down], axis=1)
    used = np.concatenate([k < n_up[:, None], k < (degree - n_up)[:, None]], axis=1)
    gaps = np.where(used, gaps, 1)
    cls = np.frexp(gaps.astype(np.float64))[1].astype(np.int64)     # bit length of the gap

    # value and bit width of every field (header first)
    value = (codes[cls] << (cls - 1)) | (gaps - (np.int64(1) << (cls - 1)))
    width = np.where(used, code_len[cls] + cls - 1, 0)
    header = (degree << 6) | n_up
    value = np.concatenate([header[:, None], value], axis=1)
    width = np.concatenate([np.where(degree > 0, 12, 0)[:, None], width], axis=1)

    row_bytes = (width.sum(axis=1) + 7) // 8
    row_start = np.concatenate([[0], np.cumsum(row_bytes)[:-1]]) * 8
    field_start = row_start[:, None] + np.cumsum(width, axis=1) - width

    # write every field bit by bit into one long bit array
    keep = width > 0
    v, w, s = value[keep], width[keep], field_start[keep]
    t = np.arange(int(w.max()) if w.size else 0)
    bit_on = t[None, :] < w[:, None]
    bits = (v[:, None] >> np.maximum(w[:, None] - 1 - t[None, :], 0)) & 1
    stream = np.zeros(int(row_bytes.sum()) * 8, dtype=np.uint8)
    stream[(s[:, None] + t[None, :])[bit_on]] = bits[bit_on]
    return np.packbits(stream).tobytes(), row_bytes


def write_query_files(Xs, out, w, perm, gap_lengths, root, n_entries, n_leaves, p, log):
    """Writes the files queries read besides the graph and the navigation
    codes: the residual codes, the int8 copies, meta.bin and the small stop
    model. Xs = the vectors in index order, out already holds the
    navigation codes."""
    n = Xs.shape[0]
    seed = p["seed"]
    eta = ANISO_ETA
    perm = np.asarray(perm, dtype=np.int64)
    cb_raw = open(w(NAV_CODEBOOK_FILE), "rb").read()
    assert len(cb_raw) == NAV_CB_BYTES
    nav_cb = decode_codebook(cb_raw, NAV_M, NAV_BITS)
    nav_codes = np.memmap(os.path.join(out, NAV_CODES_FILE), dtype=np.uint8, mode="r", shape=(n, NAV_BYTES))

    # residual code: what the navigation code misses, 2 bits per dimension,
    # scale per dimension from a sample
    rng = np.random.default_rng(seed + 11)
    rows = np.sort(rng.choice(n, min(n, 200_000), replace=False))
    x = normalize_rows(np.asarray(Xs[rows]))
    r = x - pq_reconstruct(nav_cb, NAV_BITS, perm, np.asarray(nav_codes[rows]))
    ref_scale = f16_up(r.std(axis=0)).astype(np.float32)
    cb = residual_codebook(ref_scale)
    ref = np.memmap(os.path.join(out, RESIDUAL_FILE), dtype=np.uint8, mode="w+", shape=(n, RESIDUAL_BYTES))
    chunk = 1 << 17
    for s in range(0, n, chunk):
        x = normalize_rows(np.asarray(Xs[s:s + chunk]))
        r = x - pq_reconstruct(nav_cb, NAV_BITS, perm, np.asarray(nav_codes[s:s + chunk]))
        ref[s:s + x.shape[0]] = aniso_encode(r, x, cb, 4, eta)
    ref.flush()
    del ref
    log("residual codes written")

    # int8 copies: scale per dimension = max |x| over a sample / 127, as a
    # float16 rounded up (rare bigger values get clipped). The residual
    # layer uses scale / 254.
    srows = np.sort(np.random.default_rng(seed + 4).choice(n, min(n, 1_000_000), replace=False))
    scale = (np.abs(np.asarray(Xs[srows])).max(axis=0) / 127.0).astype(np.float32)
    scale[scale == 0] = 1.0
    scale = f16_up(scale).astype(np.float32)
    fine_scale = (scale / 254.0).astype(np.float32)
    o8 = np.memmap(os.path.join(out, INT8_FILE), dtype=np.int8, mode="w+", shape=(n, DIMENSION))
    o8r = np.memmap(os.path.join(out, INT8_RESIDUAL_FILE), dtype=np.int8, mode="w+", shape=(n, DIMENSION))
    for s in range(0, n, 1 << 20):
        x = np.asarray(Xs[s:s + (1 << 20)])
        q8 = sq8(x, scale)
        o8[s:s + x.shape[0]] = q8
        o8r[s:s + x.shape[0]] = sq8_residual(x, q8, scale, fine_scale)
    o8.flush()
    o8r.flush()
    del o8, o8r
    log("int8 copies written")

    # meta.bin (layout in read_meta) with a small entry table
    e_ids, e_codes = small_entries(Xs, nav_codes, root, p["small_entries"], seed + 12)
    with open(os.path.join(out, META_FILE), "wb") as f:
        f.write(META_MAGIC.to_bytes(4, "little"))
        f.write(int(e_ids.size).to_bytes(2, "little"))
        f.write(n_entries.to_bytes(2, "little"))
        f.write(n_leaves.to_bytes(2, "little"))
        f.write(np.asarray(gap_lengths, dtype=np.uint8).tobytes())
        f.write(perm.astype(np.uint8).tobytes())
        f.write(cb_raw)
        f.write(ref_scale.astype("<f2").tobytes())
        f.write(scale.astype("<f2").tobytes())
        f.write(e_ids.astype("<u4").tobytes())
        f.write(np.ascontiguousarray(e_codes, dtype=np.uint8).tobytes())
    truncate_stop_model(p["stop_model_narrow"], os.path.join(out, SMALL_STOP_FILE), 16)
    log(f"meta {os.path.getsize(os.path.join(out, META_FILE))} bytes, {e_ids.size} entries")


def small_entries(Xs, nav_codes, root, n_small, seed, sample=200_000):
    # n_small entry points: medoids of a spherical k-means on a sample, root first
    n = Xs.shape[0]
    rng = np.random.default_rng(seed)
    rows = np.sort(rng.choice(n, min(n, sample), replace=False))
    x = normalize_rows(np.asarray(Xs[rows]))
    centres, label = spherical_kmeans(x, n_small - 1, 25, rng)
    ids = [int(root)]
    for c in range(centres.shape[0]):
        members = np.flatnonzero(label == c)
        if members.size == 0:
            continue
        best = members[np.argmax(x[members] @ centres[c])]
        if int(rows[best]) != int(root):
            ids.append(int(rows[best]))
    ids = np.array(ids, dtype=np.int64)
    return ids, np.asarray(nav_codes[ids])


def f16_up(x):
    # float16 values >= x (so int8 copies never clip more than with x)
    h = np.asarray(x, dtype=np.float32).astype(np.float16)
    low = h.astype(np.float32) < x
    h[low] = np.nextafter(h[low], np.float16(np.inf))
    return h


def residual_codebook(ref_scale):
    cb = np.empty((32, 16, 2))
    c = np.arange(16)
    cb[:, :, 0] = ref_scale[0::2, None] * GAUSS_LEVELS[c & 3][None, :]
    cb[:, :, 1] = ref_scale[1::2, None] * GAUSS_LEVELS[c >> 2][None, :]
    return cb


def sq8(x, scale):
    return np.clip(np.rint(x / scale), -127, 127).astype(np.int8)


def sq8_residual(x, q8, scale, fine_scale):
    # what the int8 copy misses, in steps of fine_scale. If some coordinate
    # doesn't fit (the int8 copy clipped it) the row is marked with -128
    e = (x.astype(np.float64) - q8.astype(np.float64) * scale) / fine_scale
    r = np.clip(np.rint(e), -127, 127).astype(np.int8)
    r[(np.abs(e) > 127.5).any(axis=1), 0] = -128
    return r


def truncate_stop_model(src, dst, n_keep):
    raw = open(src, "rb").read()
    nt = int.from_bytes(raw[:2], "little")
    depth = raw[2] & 127
    ni = raw[3]
    assert raw[2] & 128, "packed model expected"
    inner, leaves = (1 << depth) - 1, 1 << depth
    n = nt * inner
    o = 4 + 4 * ni
    grid = raw[4:o]
    nib = np.frombuffer(raw, dtype=np.uint8, count=(n + 1) // 2, offset=o)
    split = np.stack([nib >> 4, nib & 15], axis=1).ravel()[:n]
    o += (n + 1) // 2
    code = raw[o:o + n]
    o += n
    scale = raw[o:o + 2]
    vals = raw[o + 2:o + 2 + nt * leaves]
    bias = raw[o + 2 + nt * leaves:o + 4 + nt * leaves]
    m = n_keep * inner
    sp = split[:m]
    if m % 2:
        sp = np.r_[sp, 0]
    nib2 = ((sp[0::2] << 4) | sp[1::2]).astype(np.uint8).tobytes()
    out = n_keep.to_bytes(2, "little") + bytes([raw[2], ni]) + grid + nib2 + code[:m] + scale \
        + vals[:n_keep * leaves] + bias
    with open(dst, "wb") as f:
        f.write(out)
