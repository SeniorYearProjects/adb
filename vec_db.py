"""
vec_db.py -- ADB project: top-10 cosine search over 20M x 64-d vectors.

The index is a proximity graph on disk: every vector has up to 48
neighbours and a 16-byte navigation code (product quantization, PQ).

A query (VecDB.retrieve_one) runs four steps:
  1. Read meta.bin: codebook, scales and 32 entry points, in one small read.
  2. Graph walk: best-first search from the best entry points, scoring
     vectors with their navigation codes. A learned stop model ends the walk
     once more steps are unlikely to change the top 10.
  3. Refine: the best candidates get a residual code (2 bits per dimension)
     added to their score.
  4. Rerank: candidates near the top-10 boundary are scored again with int8
     copies, then int8 + residual (has an error bound), then the exact
     float32 rows, until the top 10 is certain.

The 2nd parameter of retrieve_one / retrieve is the search width L: how many
candidates the walk keeps. Bigger L = better recall, more cost.

Every query opens its own DiskReader and reads everything it needs from
disk; nothing is kept between queries.

Cost model (from the project document):
    cost = bytes_read + C * dist_bytes / 256,  C = 100

The index is built by build_index() (see "Index building" below).
"""

import heapq
import json
import math
import os
import shutil
import time
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, List, Tuple

import numpy as np

DIMENSION = 64                                           # embedding size
FLOAT32_ELEMENT_SIZE = np.dtype(np.float32).itemsize     # 4 bytes
ROW_BYTES = DIMENSION * FLOAT32_ELEMENT_SIZE             # 256 bytes per stored vector

C = 100                     # cost model: exchange rate between computation and bytes
FLOAT32_VECTOR_BYTES = 256  # 64 * 4

# ---- index files (all inside the index folder) ----
HEADER_FILE = "header.bin"                # sizes; only used to find and check the index
META_FILE = "meta.bin"                    # everything a query needs up front, one read
ADJ_SLOTS_FILE = "adj_slots.bin"          # 128 bytes per vector: length byte + coded neighbour list
ID_MAP_FILE = "id_map.u32"                # index id -> database row
NAV_CODES_FILE = "nav_codes.u8"           # navigation code: 32 x 4 bits = 16 bytes per vector
RESIDUAL_FILE = "ref_sq2.u8"              # residual code: 2 bits per dimension = 16 bytes per vector
INT8_FILE = "sq8h.i8"                     # int8 copy of every vector (scale per dimension in meta.bin)
INT8_RESIDUAL_FILE = "sq8rh.i8"           # what the int8 copy misses, in steps of scale / 254
STOP_MODEL_FILE = "stop_model.bin"        # learned stop for wide searches
SMALL_STOP_FILE = "stop_narrow_small.bin" # learned stop for narrow searches (first 16 trees of the next one)
NARROW_STOP_FILE = "stop_model_narrow.bin"  # in the repo, not in the index; the build cuts it down
BUILD_INFO_FILE = "build_info.json"       # build report, queries never read it

# A file over the Git LFS size limit (2 GB) is stored as <name>.part000,
# <name>.part001, ... and DiskReader reads the parts as one file.
PART_SUFFIX = ".part"
REPO_INDEX_DIR = "index"                  # index folder inside the repo (Git LFS)
LFS_POINTER = b"version https://git-lfs"

# header.bin: 11 int32 (magic, rows, dim, degree, nav_m, nav_bits, ref_m,
# ref_bits, entries, id bits, leaves), then two dimension orders as uint8,
# then the code length of every gap class
INDEX_MAGIC = 0x43505247                  # "GRPC"
HEADER_FIELDS = 11
META_MAGIC = 0x32424D54

NAV_M = 32                                # navigation code: 32 sub-spaces of 2 dimensions
NAV_BITS = 4                              # 16 centroids per sub-space
NAV_BYTES = NAV_M * NAV_BITS // 8         # 16
NAV_CB_BYTES = 32 * 16 * 2 + 2 * 32       # int8 centroids + float16 scale per sub-space
RESIDUAL_BYTES = 16
GAUSS_LEVELS = np.array([-1.510, -0.4528, 0.4528, 1.510])   # Lloyd-Max, 4 levels, N(0,1)

# Neighbour lists are stored as gaps between sorted ids with a prefix code
# per gap class (class c = gaps in [2^(c-1), 2^c)).
GAP_CLASSES = 26
GAP_CODE_MAX = 12         # longest class code in bits
ADJ_SLOT_BYTES = 128

# ---- query settings (tuned on dev query sets) ----
SEED_ENTRIES = 8          # the walk starts from the 8 best entry points (+ the root)
WIDE_FROM = 640           # searches with L >= 640 are "wide": other read stages, wide stop model

# Staged code reads. Once the candidate list is full, a new neighbour's code
# is read a few bytes at a time, the bytes that vary most for this query
# first. After each step it is dropped if
#   (score so far) + mean(rest) + z * std(rest) < L-th best score.
STAGE_GROUP = 4           # from L = 4096 bytes are ranked in groups of 4
FINE_STAGE_MAX = 4096
STAGE_BYTES_NARROW = (4, 5, 6, 7, 8, 9, 10, 11, 12)      # L < 640: bytes read after each step
STAGE_Z_NARROW = (4.7, 4.425, 4.15, 3.875, 3.6, 3.325, 3.05, 2.775, 2.5)
STAGE_BYTES_MID = (4, 5, 6, 7, 8, 9, 10, 11, 12)         # 640 <= L < 4096
STAGE_Z_MID = (4.0, 3.8125, 3.625, 3.4375, 3.25, 3.125, 3.0, 2.875, 2.75)
STAGE_BYTES_WIDE = (4, 8, 12)                             # L >= 4096
STAGE_Z_WIDE = (4.0, 3.25, 2.75)

# Parent-conditioned staged reads: a neighbour u of the expanded node v is
# close to v, so the bytes of u's code we have not read yet are predicted from
# v's code at those bytes. After k bytes (most varying for this query first):
#   rest(u) <= sd_k * (A + B * vrest_k / sd_k + C * mu_k / sd_k + z * S)
# mu_k / sd_k: mean / spread of the unread bytes over all 256 values of each
# byte, vrest_k: what v's code scores on the unread bytes. Fitted (least
# squares) on walks over a 2M sample (dev queries only). One row (A, B, C, S)
# per k = 1..15.
PARENT_FIT = (
    (-0.684, 0.772, 0.74, 0.736), (-0.642, 0.759, 0.798, 0.764), (-0.514, 0.727, 0.838, 0.773),
    (-0.392, 0.698, 0.822, 0.774), (-0.296, 0.68, 0.82, 0.767), (-0.228, 0.667, 0.792, 0.76),
    (-0.152, 0.644, 0.79, 0.757), (-0.11, 0.633, 0.718, 0.761), (-0.06, 0.613, 0.754, 0.754),
    (-0.024, 0.603, 0.688, 0.754), (0.001, 0.591, 0.716, 0.754), (0.022, 0.578, 0.636, 0.746),
    (0.038, 0.562, 0.602, 0.743), (0.034, 0.546, 0.605, 0.738), (0.017, 0.569, 0.463, 0.738))
PARENT_STAGES = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)
PARENT_Z = 2.0

# Learned stop (boosted trees, see read_stop_model). Every few steps the
# model says how sure it is that stopping now loses nothing; the walk stops
# when that is above log((1 - miss) / miss).
STOP_MIN_WIDTH = 64       # searches below this width never stop early
STOP_MODEL_WIDTH = 1024   # wide model: allowed miss is STOP_MISS at L = 1024 ...
STOP_MISS = 0.08
STOP_MISS_EXP = 1.0       # ... and shrinks as 1 / L
STOP_EVERY = 32           # wide model: checked every 32 steps
SMALL_STOP_MISS = 0.15    # narrow model: allowed miss up to L = 200 ...
SMALL_STOP_REF = 200
SMALL_STOP_EXP = 0.6      # ... then shrinks as (200 / L) ^ 0.6
NARROW_STOP_EVERY = 16    # narrow model: checked every 16 steps ...
NARROW_STOP_EVERY_LOW = 8
STOP_TUNE_MAX_WIDTH = 400  # ... every 8 steps up to L = 400
# Also stop once the top 10 has not changed for 20% of L steps (L >= 4500).
EARLY_STOP_MIN = 4500
EARLY_PATIENCE_FRAC = 0.20

# Refinement and rerank. Only candidates this close to the 10th best score
# are re-scored; the rest are clearly in or clearly out.
REFINE_FACTOR = 1.5       # at most 1.5 * L candidates get the residual code
REFINE_MARGIN = 0.10      # ... and only those this close to the 10th score
RERANK_MARGIN = 0.010     # error we allow for a refined score
INT8_MARGIN = 0.005       # error we allow for an int8 score
FINE_SLACK = 1e-6         # float rounding on top of the int8 + residual error bound
LATE_REFINE = 1000        # candidates refined when the walk ran out of time
# From L = 1000 the three numbers below follow the query: each is a clipped
# line of the 10th navigation score s10,
#   y = clip(y0 - slope * (s10 - x0), lo, hi)      given as (x0, y0, slope, lo, hi)
# Fitted on q1234 + q5, checked on q777.
ADAPTIVE_FROM = 1000
REFINE_MARGIN_LINE = (0.70, 0.12, 0.30, 0.08, 0.12)
REFINE_CAP_LINE = (0.77, 1500.0, 2000.0, 700.0, 2500.0)   # max candidates refined
RERANK_MARGIN_LINE = (0.84, 0.02, 0.03, 0.016, 0.02)

# Time budget of one query (the limit is 3 s): the walk stops at 2.0 s, the
# refinement and rerank are cut short after 2.3 s.
WALK_SECONDS = 2.0
FINISH_SECONDS = 2.3
# The walk also ends once the query's cost reaches this. Query time follows
# its cost, so this bounds the time the same way on any CPU and the clock
# deadline above is only a safety net.
WALK_COST_CAP = 1_000_000


class VecDB:
    def __init__(self, database_file_path="saved_db.dat", index_file_path=None,
                 new_db=True) -> None:
        # Only simple values (strings, integers) may be stored here.
        # Do NOT read files or build arrays in __init__: that would be a cache.
        # If index_file_path is None the index goes next to the database.
        self.db_path = database_file_path
        self.index_path = index_file_path
        if new_db:
            # a new database: build the index over the existing database file
            self._build_index()

    def _get_num_records(self) -> int:
        return os.path.getsize(self.db_path) // ROW_BYTES

    def _index_dir(self) -> str:
        # first folder with a header.bin; only file names are checked here,
        # nothing is read
        for folder in index_candidates(self.db_path, self.index_path):
            if os.path.isfile(os.path.join(folder, HEADER_FILE)):
                return folder
        return self.index_path or os.path.splitext(self.db_path)[0] + "_index"

    def insert_records(self, rows: Annotated[np.ndarray, (int, DIMENSION)]):
        """Appends new rows to the database file and rebuilds the index.
        OPTIONAL: the evaluator does not call this."""
        num_old_records = self._get_num_records()
        num_new_records = len(rows)
        full_shape = (num_old_records + num_new_records, DIMENSION)
        mmap_vectors = np.memmap(self.db_path, dtype=np.float32, mode="r+", shape=full_shape)
        mmap_vectors[num_old_records:] = rows
        mmap_vectors.flush()
        del mmap_vectors
        # row count changed so the old index is not complete anymore -> rebuild
        self._build_index()

    def get_one_row(self, row_num: int) -> np.ndarray:
        """Reads ONE row from disk without loading the whole file."""
        offset = row_num * ROW_BYTES
        mmap_vector = np.memmap(self.db_path, dtype=np.float32, mode="r",
                                shape=(1, DIMENSION), offset=offset)
        return np.array(mmap_vector[0])

    def get_all_rows(self) -> np.ndarray:
        """Loads the ENTIRE database into memory (debugging only, 5 GB at 20M)."""
        num_records = self._get_num_records()
        vectors = np.memmap(self.db_path, dtype=np.float32, mode="r",
                            shape=(num_records, DIMENSION))
        return np.array(vectors)

    def _build_index(self):
        num_records = self._get_num_records()
        for folder in index_candidates(self.db_path, self.index_path):
            if index_is_complete(folder, num_records):
                return
        build_index(self.db_path, self.index_path or os.path.splitext(self.db_path)[0] + "_index")

    def retrieve_one(self, query: Annotated[np.ndarray, (DIMENSION,)],
                     search_width: int, top_k: int = 10, *,
                     stopped=None) -> Tuple[List[int], int, int]:
        """Top-k cosine search for ONE query. search_width = L (the knob).
        Returns (row ids best first, bytes_read, dist_bytes).

        stopped: optional one-element list; set to True if this query ran
        out of time and returned early. The evaluator does not pass it.
        """
        query = np.asarray(query, dtype=np.float32)
        if query.size != DIMENSION:
            raise ValueError(f"retrieve_one takes ONE query of {DIMENSION} values; "
                             f"got shape {query.shape}")
        q = query.reshape(-1)
        norm = float(np.linalg.norm(q))
        if norm > 0:
            q = q / norm

        # the time budget is local to this call
        started = time.perf_counter()
        deadline = started + WALK_SECONDS
        finish_by = started + FINISH_SECONDS
        if stopped is not None:
            stopped[0] = False

        # new reader for every query -> nothing survives between calls
        reader = DiskReader()
        try:
            result, dist_bytes = self._search(
                reader, q, int(search_width), int(top_k), deadline, finish_by, stopped)
        finally:
            reader.close()
        return result, int(reader.bytes_read), int(dist_bytes)

    def _search(self, reader, q, search_width, top_k, deadline, finish_by, stopped):
        index_dir = self._index_dir()
        width = max(search_width, top_k, 1)

        # step 1: the meta file
        hdr, dist_bytes = read_meta(reader, index_dir)

        # step 2: the graph walk on the navigation codes
        ids, scores, walk_bytes = graph_walk(reader, index_dir, q, width, top_k, hdr, deadline, stopped)
        dist_bytes += walk_bytes

        # the 10th best navigation score sets the adaptive margins
        if scores.size > top_k:
            nav_s10 = float(np.partition(scores, scores.size - top_k)[scores.size - top_k])
        else:
            nav_s10 = float(scores.min()) if scores.size else 0.0

        # step 3: add the residual code to the scores of the best candidates
        keep = refine_set(scores, width, top_k)
        if time.perf_counter() >= deadline:
            if stopped is not None:
                stopped[0] = True
            # the walk used its whole budget: refine a smaller set (on a cold
            # disk the true neighbours the walk found often rank 100-500 on
            # the navigation code, so this can't be too small either)
            keep = top_indices(scores, min(int(keep.size), max(top_k * 8, LATE_REFINE)))
        ids = ids[keep]
        scores = scores[keep]
        order = np.argsort(ids)
        ids = ids[order]
        scores = scores[order]

        if time.perf_counter() < finish_by:
            raw = reader.read_at(os.path.join(index_dir, RESIDUAL_FILE), RESIDUAL_BYTES, ids.tolist(),
                                 RESIDUAL_BYTES)
            codes = np.frombuffer(raw, dtype=np.uint8).reshape(ids.size, RESIDUAL_BYTES)
            scores = scores + adc_scores(residual_lut(q, hdr["ref_scale"]), codes)
            dist_bytes += ids.size * RESIDUAL_BYTES
        elif stopped is not None:
            stopped[0] = True

        # step 4: settle the top-k boundary with int8 / residual / exact rows
        result, rerank_bytes = self._rerank(reader, index_dir, q, ids, scores, width, top_k,
                                            finish_by, stopped, hdr["int8_scale"], nav_s10)
        return result, dist_bytes + rerank_bytes

    def _rerank(self, reader, index_dir, q, ids, scores, width, top_k, finish_by, stopped,
                int8_scale, nav_s10):
        """Candidates clearly inside the top k are taken as they are. The ones
        near the boundary are scored again with something more exact, in
        three steps: int8 copy -> int8 + residual (has an error bound) ->
        float32 row. Each step keeps what is now sure and passes on the rest.
        From here on we use database rows (they also break ties)."""
        dist_bytes = 0
        found_rows, found_scores = [], []

        def take(rows, row_scores, n):
            # the n best of these rows go into the result
            best = np.lexsort((rows, -row_scores))[:n]
            found_rows.append(rows[best])
            found_scores.append(row_scores[best])

        def result():
            rows = np.concatenate(found_rows)
            final = np.concatenate(found_scores)
            order = np.lexsort((rows, -final))[:top_k]
            return [int(i) for i in rows[order]], dist_bytes

        def out_of_time():
            # past the finish time: the caller takes what it has
            if time.perf_counter() < finish_by:
                return False
            if stopped is not None:
                stopped[0] = True
            return True

        id_map = os.path.join(index_dir, ID_MAP_FILE)
        if out_of_time():
            keep = top_indices(scores, top_k)
            take(database_rows(reader, id_map, ids[keep]), scores[keep], top_k)
            return result()

        # sure on the refined score
        margin = adaptive_rerank_margin(nav_s10, width)
        inside, unsure = boundary_split(scores, top_k, margin)
        rows = database_rows(reader, id_map, ids[np.concatenate([inside, unsure])])
        found_rows.append(rows[:inside.size])
        found_scores.append(scores[inside])
        need = top_k - inside.size
        if need <= 0 or not unsure.size:
            return result()
        unsure_rows = rows[inside.size:]
        order = np.argsort(unsure_rows, kind="stable")
        cand = ids[unsure][order]
        cand_rows = unsure_rows[order]
        cand_scores = scores[unsure][order]
        if out_of_time():
            take(cand_rows, cand_scores, need)
            return result()

        # 1. int8 copies (their scale came with the meta file)
        raw = reader.read_at(os.path.join(index_dir, INT8_FILE), DIMENSION, cand.tolist(), DIMENSION)
        int8_rows = np.frombuffer(raw, dtype=np.int8).reshape(cand.size, DIMENSION)
        int8_score = int8_scores(int8_rows, q, int8_scale)
        dist_bytes += cand.size * DIMENSION
        inside, unsure = boundary_split(int8_score, need, INT8_MARGIN)
        found_rows.append(cand_rows[inside])
        found_scores.append(int8_score[inside])
        need -= inside.size
        cand = cand[unsure]
        cand_rows = cand_rows[unsure]
        cand_scores = int8_score[unsure]
        if need <= 0 or not cand.size:
            return result()
        if out_of_time():
            take(cand_rows, cand_scores, need)
            return result()

        # 2. int8 + residual layer: every coordinate is within half a step
        # of the real one, which bounds the error of the score
        fine_scale = (int8_scale / 254.0).astype(np.float32)
        raw = reader.read_at(os.path.join(index_dir, INT8_RESIDUAL_FILE), DIMENSION, cand.tolist(), DIMENSION)
        dist_bytes += cand.size * DIMENSION
        residual = np.frombuffer(raw, dtype=np.int8).reshape(cand.size, DIMENSION)
        fine, bound = fine_scores(cand_scores, residual, q, fine_scale)
        if (residual[:, 0] == -128).any():
            # some row has no error bound, so nothing is sure
            inside = np.empty(0, dtype=np.int64)
            unsure = np.arange(cand.size)
        else:
            inside, unsure = boundary_split(fine, need, bound + FINE_SLACK)
        found_rows.append(cand_rows[inside])
        found_scores.append(fine[inside])
        need -= inside.size
        if need <= 0 or not unsure.size:
            return result()
        if out_of_time():
            take(cand_rows[unsure], fine[unsure], need)
            return result()

        # 3. exact float32 rows for whatever is left
        exact_rows = np.sort(cand_rows[unsure])
        raw = reader.read_at(self.db_path, ROW_BYTES, exact_rows.tolist(), ROW_BYTES)
        vectors = np.frombuffer(raw, dtype=np.float32).reshape(exact_rows.size, DIMENSION)
        exact = exact_scores(vectors, q)
        dist_bytes += exact_rows.size * ROW_BYTES
        take(exact_rows, exact, need)
        return result()

    def retrieve(self, queries: Annotated[np.ndarray, (int, DIMENSION)],
                 skip: int, top_k: int = 10) -> Tuple[List[List[int]], int, int]:
        """
        PROVIDED -- DO NOT CHANGE.
        Calls retrieve_one for every query and sums the counters, so costs are
        counted per query.

        Returns
        -------
        results    : list with one list of top_k row ids per query
        bytes_read : sum of bytes_read over all queries
        dist_bytes : sum of dist_bytes over all queries
        """
        queries = np.atleast_2d(np.asarray(queries, dtype=np.float32))
        results = []
        total_bytes_read = 0
        total_dist_bytes = 0
        for query in queries:
            result, bytes_read, dist_bytes = self.retrieve_one(query, skip, top_k)
            results.append(result)
            total_bytes_read += bytes_read
            total_dist_bytes += dist_bytes
        return results, total_bytes_read, total_dist_bytes

    # ------------------------------------------------------------------
    # Similarity measure (provided; kept for reference / checking)
    # ------------------------------------------------------------------
    def _cal_score(self, vec1, vec2):
        dot_product = np.dot(vec1, vec2)
        norm_vec1 = np.linalg.norm(vec1)
        norm_vec2 = np.linalg.norm(vec2)
        return dot_product / (norm_vec1 * norm_vec2)


# ----------------------------------------------------------------------
# Finding the index
# ----------------------------------------------------------------------
def index_candidates(db_path, index_path=None):
    # Where the index may be: the given path, next to the database, or in the
    # repo next to this file (Git LFS), each also one folder deeper (a
    # downloaded folder often ends up inside a folder of the same name).
    name = os.path.basename(os.path.splitext(db_path)[0]) + "_index"
    here = os.path.dirname(os.path.abspath(__file__))
    roots = [os.path.splitext(db_path)[0] + "_index",
             os.path.join(here, REPO_INDEX_DIR), os.path.join(here, name),
             os.path.join(os.getcwd(), REPO_INDEX_DIR), os.path.join(os.getcwd(), name)]
    if index_path:
        roots.insert(0, index_path)
    folders = []
    for root in roots:
        for folder in (root, os.path.join(root, name)):
            if folder not in folders:
                folders.append(folder)
    return folders


def index_is_complete(index_dir, num_records):
    try:
        with open(os.path.join(index_dir, HEADER_FILE), "rb") as f:
            raw = f.read(HEADER_FIELDS * 4)
    except FileNotFoundError:
        return False
    if raw.startswith(LFS_POINTER):
        raise RuntimeError(f"{index_dir} holds Git LFS pointers, not the index files. "
                           f"Run `git lfs install && git lfs pull` in the repo.")
    fields = np.frombuffer(raw, dtype=np.int32)
    if fields.size < HEADER_FIELDS or fields[0] != INDEX_MAGIC or fields[1] != num_records:
        return False
    dim = int(fields[2])
    nav_bytes = int(fields[4]) * int(fields[5]) // 8

    def size(name):
        return file_size(os.path.join(index_dir, name))

    try:
        checks = [
            size(ADJ_SLOTS_FILE) == num_records * ADJ_SLOT_BYTES,
            size(ID_MAP_FILE) == num_records * 4,
            size(INT8_FILE) == num_records * dim,
            size(INT8_RESIDUAL_FILE) == num_records * dim,
            size(NAV_CODES_FILE) == num_records * nav_bytes,
            size(RESIDUAL_FILE) == num_records * RESIDUAL_BYTES,
            size(META_FILE) > 1000,
            size(SMALL_STOP_FILE) > 4,
        ]
    except FileNotFoundError:
        return False
    return all(checks)


def part_names(path):
    names = []
    while os.path.exists(f"{path}{PART_SUFFIX}{len(names):03d}"):
        names.append(f"{path}{PART_SUFFIX}{len(names):03d}")
    return names


def file_size(path):
    # size of a file, or the summed size of its parts if it is split
    if os.path.exists(path):
        return os.path.getsize(path)
    names = part_names(path)
    if not names:
        raise FileNotFoundError(path)
    return sum(os.path.getsize(name) for name in names)


# ----------------------------------------------------------------------
# Disk reads (the only way a query touches the disk)
# ----------------------------------------------------------------------
if hasattr(os, "pread"):
    pread = os.pread
else:
    def pread(fd, nbytes, offset):
        # Windows has no os.pread: seek, then read the same bytes
        os.lseek(fd, offset, os.SEEK_SET)
        return os.read(fd, nbytes)


class DiskReader:
    """Counts every byte a query reads. Made per query and closed after it."""

    def __init__(self):
        self.bytes_read = 0
        self.files = {}

    def open(self, path):
        # (part start offsets, part fds, total size); a whole file is one part
        if path not in self.files:
            names = [path] if os.path.exists(path) else part_names(path)
            if not names:
                raise FileNotFoundError(path)
            starts, fds, size = [], [], 0
            for name in names:
                # O_BINARY only exists (and only matters) on Windows
                fd = os.open(name, os.O_RDONLY | getattr(os, "O_BINARY", 0))
                starts.append(size)
                fds.append(fd)
                size += os.fstat(fd).st_size
            self.files[path] = (starts, fds, size)
        return self.files[path]

    def fd(self, path):
        # the fd of a file that is not split, else None
        _, fds, _ = self.open(path)
        return fds[0] if len(fds) == 1 else None

    def pread(self, path, nbytes, offset):
        # pread on a split file; a read can cross from one part to the next
        starts, fds, size = self.open(path)
        i = bisect_right(starts, offset) - 1
        chunks = []
        while nbytes > 0 and 0 <= i < len(fds):
            end = starts[i + 1] if i + 1 < len(fds) else size
            chunk = pread(fds[i], min(nbytes, end - offset), offset - starts[i])
            if not chunk:
                break
            chunks.append(chunk)
            nbytes -= len(chunk)
            offset += len(chunk)
            if offset >= end:
                i += 1
        return b"".join(chunks)

    def read(self, path, nbytes, offset):
        fd = self.fd(path)
        if fd is not None:
            data = pread(fd, nbytes, offset)
        else:
            data = self.pread(path, nbytes, offset)
        if len(data) != nbytes:
            raise IOError(f"short read from {path} at offset {offset}")
        self.bytes_read += len(data)
        return data

    def read_at(self, path, nbytes, ids, stride, start=0):
        # nbytes at start + u * stride for every u in ids
        fd = self.fd(path)
        if fd is not None:
            data = b"".join([pread(fd, nbytes, start + u * stride) for u in ids])
        else:
            parts = []
            for u in ids:
                parts.append(self.pread(path, nbytes, start + u * stride))
            data = b"".join(parts)
        if len(data) != nbytes * len(ids):
            raise IOError(f"short read from {path}")
        self.bytes_read += len(data)
        return data

    def read_runs(self, path, runs, ids, stride):
        # for every u: each (start, length) run at start + u * stride
        fd = self.fd(path)
        if fd is not None:
            data = b"".join([pread(fd, length, start + u * stride) for u in ids for start, length in runs])
        else:
            parts = []
            for u in ids:
                for start, length in runs:
                    parts.append(self.pread(path, length, start + u * stride))
            data = b"".join(parts)
        total = 0
        for _, length in runs:
            total += length
        if len(data) != total * len(ids):
            raise IOError(f"short read from {path}")
        self.bytes_read += len(data)
        return data

    def read_file(self, path):
        return self.read(path, self.open(path)[2], 0)

    def close(self):
        for _, fds, _ in self.files.values():
            for fd in fds:
                os.close(fd)
        self.files = {}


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
    return clip_line(s10, *REFINE_MARGIN_LINE)


def adaptive_refine_cap(s10, width):
    # None (no cap) below ADAPTIVE_FROM
    if width < ADAPTIVE_FROM:
        return None
    return int(round(clip_line(s10, *REFINE_CAP_LINE)))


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


# ----------------------------------------------------------------------
# Index building
# ----------------------------------------------------------------------
# The build runs in stages. Each one leaves its output in <index_dir>.work
# with a .done file, so a crashed build picks up where it stopped:
#   partition  k-means leaves over the database (only used to find candidates)
#   reorder    copy of the database with each leaf's vectors stored together;
#              this is also the index's own numbering (index id i = row
#              order[i]), which keeps neighbour ids close -> small gaps
#   knn        96 candidate neighbours per vector, from its 64 nearest leaves
#   prune      robust prune (DiskANN) to at most 48 neighbours
#   reverse    the incoming edges of every vector
#   merge      forward + reverse edges, pruned again
#   codes      navigation codebook (PQ) and the code of every vector
#   entries    entry points: medoids of super-clusters of the leaves
#   connect    makes every vector reachable from the root
# Then the index files are written into <index_dir>.building, which is
# renamed to index_dir at the very end.
ADJ_FILE = "adj.i32"                      # plain padded neighbour lists (work folder only)
NAV_CODEBOOK_FILE = "nav_codebook.i8"     # stored navigation codebook (work folder only)
ANISO_ETA = 8.0                           # extra weight of PQ error along the vector direction


def default_build_params(num_records):
    # ~600 vectors per partition leaf (32768 leaves at 20M)
    n_leaves = 2 ** int(round(math.log2(max(num_records / 600.0, 16))))
    here = os.path.dirname(os.path.abspath(__file__))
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


# ----------------------------------------------------------------------
# Writing the index files
# ----------------------------------------------------------------------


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


# ----------------------------------------------------------------------
# k-means / PQ helpers
# ----------------------------------------------------------------------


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


# ----------------------------------------------------------------------
# Cost and recall helpers (use them to check your own numbers)
# ----------------------------------------------------------------------


def peak_rss_mb():
    # build report only; the resource module does not exist on Windows
    try:
        import resource
    except ImportError:
        return None
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)


def total_cost(bytes_read: int, dist_bytes: int) -> float:
    """cost = bytes_read + C * dist_bytes / 256"""
    return bytes_read + C * dist_bytes / FLOAT32_VECTOR_BYTES


def recall_at_k(results: List[List[int]], truth: List[List[int]]) -> float:
    """Mean fraction of the true top-k found, averaged over queries."""
    hits = [len(set(r) & set(t)) / len(t) for r, t in zip(results, truth)]
    return float(np.mean(hits))


if __name__ == "__main__":
    # quick test: 30k clustered unit vectors, build in a temp folder and
    # compare with brute force
    import tempfile

    rng = np.random.default_rng(123)
    with tempfile.TemporaryDirectory() as tmp:
        demo_path = os.path.join(tmp, "demo_db.dat")
        centers = rng.standard_normal((60, DIMENSION))
        rows = centers[rng.integers(0, 60, 30_000)] + 0.3 * rng.standard_normal((30_000, DIMENSION))
        rows = (rows / np.linalg.norm(rows, axis=1, keepdims=True)).astype(np.float32)
        rows.tofile(demo_path)
        db = VecDB(database_file_path=demo_path, new_db=True)
        queries = (centers[rng.integers(0, 60, 30)] + 0.3 * rng.standard_normal((30, DIMENSION))).astype(np.float32)
        truth = []
        for q in queries:
            sims = rows @ (q / np.linalg.norm(q))
            truth.append(list(np.lexsort((np.arange(len(rows)), -sims))[:10]))
        for width in (104, 160, 288, 736, 1920, 3200, 8192):
            t0 = time.time()
            res, b, d = db.retrieve(queries, width, 10)
            print(f"L={width:<4d} recall={recall_at_k(res, truth):.3f}  "
                  f"cost/query={total_cost(b, d) / len(queries):,.0f}  ({time.time() - t0:.2f}s)")
