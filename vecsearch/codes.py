"""
Decoding of the stored codes: the navigation codebook (product
quantization), its per-query scoring tables, and the prefix-coded
neighbour lists.
"""

import numpy as np

from .config import GAP_CODE_MAX, NAV_BYTES


# ----------------------------------------------------------------------
# Navigation codebook and scoring tables
# ----------------------------------------------------------------------
def decode_codebook(raw, m, bits):
    # int8 centroids times a float16 scale per sub-space
    size = len(raw) - 2 * m
    entries = np.frombuffer(raw, dtype=np.int8, count=size).reshape(m, 1 << bits, -1)
    scales = np.frombuffer(raw, dtype=np.float16, offset=size, count=m).astype(np.float32)
    return entries.astype(np.float32) * scales[:, None, None]


def lookup_table(codebook, q_permuted):
    # lut[j, c] = dot(query part j, centroid c of sub-space j)
    m, _, dsub = codebook.shape
    return np.einsum("mkd,md->mk", codebook, q_permuted.reshape(m, dsub))


def adc_table(lut):
    # per code byte: the lut values of its two sub-spaces for each of the 256
    # byte values (low nibble = even sub-space)
    x = np.arange(256)
    low = lut[0::2][:, x & 0x0F]
    high = lut[1::2][:, x >> 4]
    return np.stack([low, high], axis=-1)


def adc_scores(lut, codes):
    # dot product of the query with 4-bit coded vectors (low nibble = even sub-space)
    scores = np.zeros(codes.shape[0], dtype=np.float32)
    for j in range(lut.shape[0]):
        if j % 2 == 0:
            sub = codes[:, j // 2] & 0x0F
        else:
            sub = codes[:, j // 2] >> 4
        scores += lut[j, sub]
    return scores


def code_scores(tab, codes):
    # navigation scores of whole codes, added up in byte order (the same
    # order however the code was read, so a score never depends on that)
    return tab[np.arange(NAV_BYTES), codes].reshape(codes.shape[0], -1).cumsum(axis=1)[:, -1]


# ----------------------------------------------------------------------
# Neighbour lists: gaps between sorted ids, prefix coded per gap class
# ----------------------------------------------------------------------
def canonical_codes(lengths):
    # canonical prefix code from the code lengths (length 0 = unused class)
    pairs = []
    for c, length in enumerate(lengths):
        if length:
            pairs.append((length, c))
    pairs.sort()
    codes = [0] * len(lengths)
    code, prev = 0, 0
    for length, c in pairs:
        code <<= length - prev
        codes[c] = code
        code += 1
        prev = length
    return codes


def gap_decoder(lengths):
    # tables indexed by the next GAP_CODE_MAX bits: total bits of the gap,
    # its leading bit and the mask of its low bits
    n = 1 << GAP_CODE_MAX
    size, lead, low = [0] * n, [0] * n, [0] * n
    codes = canonical_codes(lengths)
    for c in range(1, len(lengths)):
        length = lengths[c]
        if not length:
            continue
        start = codes[c] << (GAP_CODE_MAX - length)
        for i in range(start, start + (1 << (GAP_CODE_MAX - length))):
            size[i] = length + c - 1
            lead[i] = 1 << (c - 1)
            low[i] = lead[i] - 1
    return size, lead, low


def decode_list(data, node, decoder):
    # Bit layout (see encode_lists): 6 bits degree, 6 bits how many
    # neighbours are above the node, then every gap = class code + the bits
    # under its leading one.
    size, lead, low = decoder
    n = len(data) * 8
    v = int.from_bytes(data, "big")
    degree = (v >> (n - 6)) & 63
    up = min((v >> (n - 12)) & 63, degree)
    # pad with zeros so the last gap can be peeked like the others
    v <<= GAP_CODE_MAX
    r = n - 12 + GAP_CODE_MAX
    mask = (1 << GAP_CODE_MAX) - 1
    out = []
    prev = node
    for _ in range(up):                  # larger ids, ascending
        peek = (v >> (r - GAP_CODE_MAX)) & mask
        r -= size[peek]
        prev += lead[peek] | ((v >> r) & low[peek])
        out.append(prev)
    prev = node
    for _ in range(degree - up):         # smaller ids, descending
        peek = (v >> (r - GAP_CODE_MAX)) & mask
        r -= size[peek]
        prev -= lead[peek] | ((v >> r) & low[peek])
        out.append(prev)
    return out
