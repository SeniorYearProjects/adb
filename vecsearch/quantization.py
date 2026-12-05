"""
k-means and product quantization helpers used by the build.
"""

import math

import numpy as np

from .codes import decode_codebook


def normalize_rows(x):
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (x / norms).astype(np.float32, copy=False)


def assign_to_centroids(x, centroids):
    # centroid with the largest dot product, in blocks of ~16 MB of scores
    step = max(64, (1 << 22) // centroids.shape[0])
    ct = np.ascontiguousarray(centroids.T)
    out = np.empty(x.shape[0], dtype=np.int32)
    for s in range(0, x.shape[0], step):
        out[s:s + step] = np.argmax(x[s:s + step] @ ct, axis=1)
    return out


def nearest_l2(x, centroids):
    # nearest centroid in L2 = argmax(2 x.c - |c|^2)
    step = max(64, (1 << 22) // centroids.shape[0])
    ct2 = np.ascontiguousarray(2.0 * centroids.T, dtype=np.float32)
    sq = (centroids * centroids).sum(axis=1).astype(np.float32)
    out = np.empty(x.shape[0], dtype=np.int32)
    for s in range(0, x.shape[0], step):
        out[s:s + step] = np.argmax(x[s:s + step] @ ct2 - sq, axis=1)
    return out


def sum_by_label(x, labels, k):
    # sum of the rows of every cluster (sparse one-hot matrix, much faster
    # than np.add.at)
    from scipy import sparse
    n = x.shape[0]
    onehot = sparse.csr_matrix((np.ones(n, dtype=np.float32), (labels, np.arange(n))), shape=(k, n))
    return np.asarray(onehot @ x, dtype=np.float64)


def spherical_kmeans(x, k, n_iter, rng):
    # k-means on the unit sphere, empty clusters get a random row
    n = x.shape[0]
    centroids = x[rng.choice(n, size=k, replace=False)].copy()
    for _ in range(n_iter):
        labels = assign_to_centroids(x, centroids)
        sums = sum_by_label(x, labels, k)
        empty = np.flatnonzero(np.bincount(labels, minlength=k) == 0)
        if empty.size:
            sums[empty] = x[rng.choice(n, size=empty.size, replace=False)]
        centroids = normalize_rows(sums.astype(np.float32))
    return centroids, assign_to_centroids(x, centroids)


def weighted_spherical_kmeans(x, weight, k, n_iter, rng):
    # same but row i counts weight[i] times. empty clusters get the row
    # that fits its centroid worst
    n = x.shape[0]
    centroids = x[rng.choice(n, size=k, replace=False, p=weight / weight.sum())].copy()
    weighted = (x * weight[:, None]).astype(np.float32)
    for _ in range(n_iter):
        labels = assign_to_centroids(x, centroids)
        sums = sum_by_label(weighted, labels, k)
        empty = np.flatnonzero(np.bincount(labels, minlength=k) == 0)
        if empty.size:
            fit = np.einsum("ij,ij->i", x, centroids[labels])
            sums[empty] = x[np.argsort(fit)[:empty.size]]
        centroids = normalize_rows(sums.astype(np.float32))
    return centroids, assign_to_centroids(x, centroids)


def kmeans_l2(x, k, n_iter, rng):
    n = x.shape[0]
    centroids = x[rng.choice(n, size=k, replace=n < k)].astype(np.float32)
    for _ in range(n_iter):
        labels = nearest_l2(x, centroids)
        counts = np.bincount(labels, minlength=k)
        new = (sum_by_label(x, labels, k) / np.maximum(counts, 1)[:, None]).astype(np.float32)
        empty = counts == 0
        if empty.any():
            new[empty] = x[rng.choice(n, size=int(empty.sum()), replace=False)]
        centroids = new
    return centroids


def balanced_permutation(variances, m):
    # deal the dimensions to the m subspaces in snake order of variance so
    # every subspace gets about the same total variance
    buckets = [[] for _ in range(m)]
    for rank, dim in enumerate(np.argsort(-variances)):
        row, col = divmod(rank, m)
        if row % 2 == 0:
            buckets[col].append(int(dim))
        else:
            buckets[m - 1 - col].append(int(dim))
    perm = []
    for b in buckets:
        perm.extend(b)
    return np.array(perm, dtype=np.int32)


def train_pq(x, m, ksub, n_iter, rng):
    dsub = x.shape[1] // m
    books = []
    for j in range(m):
        books.append(kmeans_l2(np.ascontiguousarray(x[:, j * dsub:(j + 1) * dsub]), ksub, n_iter, rng))
    return np.stack(books)


def encode_codebook(codebook):
    # stored as int8 times a float16 scale per subspace
    scales = (np.abs(codebook).max(axis=(1, 2)) / 127.0).astype(np.float16)
    scales[scales == 0] = 1.0
    entries = np.clip(np.rint(codebook / scales.astype(np.float32)[:, None, None]), -127, 127).astype(np.int8)
    return entries.tobytes() + scales.tobytes()


def quantize_codebook(codebook):
    # the codebook the way queries see it after storing
    m, k, _ = codebook.shape
    return decode_codebook(encode_codebook(codebook), m, int(math.log2(k)))


def aniso_encode(target, direction, codebook, bits, eta, sweeps=3, chunk=16384):
    """PQ codes for the rows of `target` that minimise
        eta * ((t - t~) . u)^2 + |t - t~|^2       (u = row of `direction`)
    i.e. error along the vector's own direction costs 1 + eta times more
    (score-aware quantization, Guo et al. 2020). Start from the nearest
    codewords and do a few coordinate descent sweeps over the subspaces."""
    m, _, dsub = codebook.shape
    codes = np.empty((target.shape[0], m), dtype=np.int64)
    for s in range(0, target.shape[0], chunk):
        t = target[s:s + chunk].reshape(-1, m, dsub)
        u = direction[s:s + chunk].reshape(-1, m, dsub)
        err = ((t[:, :, None, :] - codebook[None]) ** 2).sum(axis=3)    # |t_j - c|^2 for every codeword
        par = np.einsum("nms,mks->nmk", u, codebook)                     # u_j . c
        tu = np.einsum("nms,nms->nm", t, u)                              # u_j . t_j
        c = err.argmin(axis=2)
        if eta:
            rows = np.arange(t.shape[0])
            proj = (tu - np.take_along_axis(par, c[:, :, None], axis=2)[:, :, 0]).sum(axis=1)
            for _ in range(sweeps):
                for j in range(m):
                    proj -= tu[:, j] - par[rows, j, c[:, j]]
                    cost = eta * (proj[:, None] + tu[:, j:j + 1] - par[:, j]) ** 2 + err[:, j]
                    c[:, j] = cost.argmin(axis=1)
                    proj += tu[:, j] - par[rows, j, c[:, j]]
        codes[s:s + t.shape[0]] = c
    if bits == 4:
        return (codes[:, 0::2] | (codes[:, 1::2] << 4)).astype(np.uint8)
    return codes.astype(np.uint8)


def pq_reconstruct(codebook, bits, perm, codes):
    # vectors back from their codes (in the original dimension order)
    m, _, dsub = codebook.shape
    if bits == 4:
        unpacked = np.empty((codes.shape[0], m), dtype=np.uint8)
        unpacked[:, 0::2] = codes & 0x0F
        unpacked[:, 1::2] = codes >> 4
        codes = unpacked
    approx = np.empty((codes.shape[0], m * dsub), dtype=np.float32)
    for j in range(m):
        approx[:, j * dsub:(j + 1) * dsub] = codebook[j][codes[:, j]]
    out = np.empty_like(approx)
    out[:, perm] = approx
    return out
