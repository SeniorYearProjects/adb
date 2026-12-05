"""
vec_db.py -- ADB project, semantic search over 20M x 64-d vectors.

Index = a proximity graph on disk (Vamana style pruning, max 48 neighbours)
searched with 16-byte PQ codes, then the best candidates are re-scored with a
second (residual) PQ code, int8 copies and finally the exact float32 rows.

The 2nd parameter of retrieve_one / retrieve is the search width L (size of
the candidate list during the graph walk). Bigger L = better recall, more cost.

Every query opens its own reader and reads everything it needs from disk,
nothing is kept between queries (see DiskReader).

Cost model (from the project document):
    cost = bytes_read + C * dist_bytes / 256,  C = 100
"""

import heapq
import itertools
import json
from bisect import bisect_right
import math
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, List, Tuple

import numpy as np

DIMENSION = 64                                   # embedding size
FLOAT32_ELEMENT_SIZE = np.dtype(np.float32).itemsize     # 4 bytes
ROW_BYTES = DIMENSION * FLOAT32_ELEMENT_SIZE             # 256 bytes per stored vector

# ---- index files (all inside the index folder) ----
HEADER_FILE = "header.bin"
NAV_CODEBOOK_FILE = "nav_codebook.i8"     # int8 centroids + float16 scale per subspace
REF_CODEBOOK_FILE = "ref_codebook.i8"
ENTRIES_FILE = "entries.bin"              # ids, first code halves, second code halves
ENTRY_GROUPS_FILE = "entry_groups.bin"    # start of each entry's leaf group (+ end)
ENTRY_LEAVES_FILE = "entry_leaves.bin"    # leaf medoids, same layout as ENTRIES_FILE
ENTRIES_Q_FILE = "entries_q.bin"          # ids, then the codes split in 4-byte blocks
ENTRY_LEAVES_Q_FILE = "entry_leaves_q.bin"
ENTRIES_B_FILE = "entries_b.bin"          # ids, then the codes split in 1-byte blocks
ENTRY_LEAVES_B_FILE = "entry_leaves_b.bin"
ADJ_SLOTS_FILE = "adj_slots.bin"          # 128 bytes per vector: length byte + coded list
ID_MAP_FILE = "id_map.u32"                # internal id -> database row
NAV_CODES_FILE = "nav_codes.u8"
REF_CODES_FILE = "ref_codes.u8"
SQ8_FILE = "sq8.i8"                       # int8 copy of every vector
SQ8_SCALE_FILE = "sq8_scale.f32"          # one scale per dimension
SQ8R_FILE = "sq8r.i8"                     # int8 residual of the int8 copy (-128 first = bad row)
SQ8R_SCALE_FILE = "sq8r_scale.f32"
STOP_MODEL_FILE = "stop_model.bin"        # learned stop for wide searches
NARROW_STOP_FILE = "stop_model_narrow.bin"  # learned stop for narrow searches
BUILD_INFO_FILE = "build_info.json"       # just for us, queries never read it
META_FILE = "meta.bin"                    # everything a query needs up front, one read
REF2_FILE = "ref_sq2.u8"                  # residual: 2 bits per dimension, gaussian levels
SQ8H_FILE = "sq8h.i8"                     # int8 copy, float16 scale per dimension (in meta)
SQ8RH_FILE = "sq8rh.i8"                   # its residual layer (scale / 254)
STOP_SMALL_FILE = "stop_narrow_small.bin" # first 16 trees of the narrow stop model
META_MAGIC = 0x32424D54
META_MAGIC4 = 0x34424D54                  # same, navigation codebook stored as int4
GAUSS_LEVELS = np.array([-1.510, -0.4528, 0.4528, 1.510])   # Lloyd-Max, 4 levels, N(0,1)
ADJ_FILE = "adj.i32"                      # plain padded lists, only used while building

# A file over the Git LFS size limit (2 GB) is stored as <name>.part000,
# <name>.part001, ... and DiskReader reads the parts as one file.
PART_SUFFIX = ".part"
REPO_INDEX_DIR = "index"                  # index folder inside the repo (Git LFS)
LFS_POINTER = b"version https://git-lfs"

INDEX_MAGIC = 0x43505247                  # "GRPC"
# header: 11 int32 (magic, rows, dim, degree, nav_m, nav_bits, ref_m, ref_bits,
# entries, id bits, leaves), then the two dim permutations as uint8, then the
# code length of every gap class
HEADER_FIELDS = 11
GAP_CLASSES = 26          # class c = gaps in [2^(c-1), 2^c)
GAP_CODE_MAX = 12         # longest class code in bits
ADJ_SLOT_BYTES = 128
ID_BYTES = 4
ANISO_ETA = 8.0           # extra weight of PQ error along the vector direction

# ---- query settings ----
SEED_ENTRIES = 8          # best entries we start from
DEEP_WIDTH = 1 << 30     # bottom2: narrow mode (small entry table + small stop model) at every width
DEEP_GROUPS = 4           # wide: leaf groups of the 4 best entries are scored
NARROW_GROUPS = 2         # narrow: only 2
DEEP_SEEDS = 8            # best leaf medoids that also start the walk
ENTRY_RESCORE = 32        # narrow: entries / leaves scored with the whole code
LEAF_RESCORE = 16
WIDE_RESCORE = (64, 32)   # same for wide searches
RANK_QUARTERS = 1         # 4-byte blocks used for the first ranking (wide)
REFINE_FACTOR = 1.5       # at most 1.5 * L candidates get the refinement code
REFINE_FACTOR_NARROW = 1.5   # rf25 off (it did not stack)
RF_NARROW_WIDTH = 200
REFINE_MARGIN = 0.12      # ... and only those this close to the k-th score
REFINE_MARGIN_NARROW = 0.10
# Continuous adaptivity at L >= 1000 only (0.95/0.98/0.99 picks).
# All three knobs are linear clips of the 10th navigation score s10, computed
# at query time from the walk (no cache, no extra IO). Replaces the adp.py
# step (m=0.09 if s10>0.77 else 0.12). Simulated on all 500 q1234 + q5, with
# q777 as a holdout. Form: y = clip(Y0 - SLOPE * (s10 - X0), LO, HI).
#
#   refine margin  m(s10)  = clip(0.12 - 0.30*(s10-0.70), 0.08, 0.12)
#   n_refine cap   cap(s10)= clip(1500 - 2000*(s10-0.77), 700, 2500)
#   rerank margin  rm(s10) = clip(0.02 - 0.03*(s10-0.84), 0.016, 0.02)
#
# An int8-count cap was also tried; needed_icap max is 343 (p99 ~90) so a
# useful cap drops official true hits. Left unused. Do not apply any of this
# below L=1000 — mid-narrow q5 slack is already tighter than +0.003.
ADP2_WIDTH = 1000
ADP2_M_X0, ADP2_M_Y0, ADP2_M_SLOPE = 0.70, 0.12, 0.30
ADP2_M_LO, ADP2_M_HI = 0.08, 0.12
ADP2_C_X0, ADP2_C_Y0, ADP2_C_SLOPE = 0.77, 1500.0, 2000.0
ADP2_C_LO, ADP2_C_HI = 700.0, 2500.0
ADP2_R_X0, ADP2_R_Y0, ADP2_R_SLOPE = 0.84, 0.02, 0.03
ADP2_R_LO, ADP2_R_HI = 0.016, 0.02
LATE_REFINE = 1000        # candidates refined when the walk ran out of time
RERANK_MARGIN = 0.02      # error we allow for a refined score
RERANK_MARGIN_NARROW = 0.010
SQ8_MARGIN = 0.005        # error we allow for an int8 score
FINE_SLACK = 1e-6         # float rounding on top of the residual bound

# Staged code reads: once L vectors are scored, a new neighbour's code is read
# most-varying bytes first. After each test we drop it if
#   (sum so far) + mean(rest) + z * std(rest) < L-th best score.
WIDE_STAGE_WIDTH = 640    # bottom4 variant: wide mode from 640 (was 1024)
WIDE_FROM = WIDE_STAGE_WIDTH
FINE_STAGE_MAX = 4096     # from here bytes are read in groups of STAGE_GROUP
STAGE_GROUP = 4
STAGE_BYTES = (4, 8, 12)
STAGE_Z_WIDE = (4.0, 3.25, 2.75)
# Parent-conditioned staged reads: a neighbour u of the expanded node v is
# close to v, so the bytes of u's code we have not read yet are predicted from
# v's code at those bytes. After k bytes (most varying for this query first):
#   rest(u) <= sd_k * (A + B * vrest_k / sd_k + C * mu_k / sd_k + z * S)
# mu_k / sd_k: mean / spread of the unread bytes over all 256 values of each
# byte, vrest_k: what v's code scores on the unread bytes. Fitted (least
# squares) on walks over a 2M sample (dev queries only).
PARENT_FIT = (
    (-0.684, 0.772, 0.74, 0.736), (-0.642, 0.759, 0.798, 0.764), (-0.514, 0.727, 0.838, 0.773),
    (-0.392, 0.698, 0.822, 0.774), (-0.296, 0.68, 0.82, 0.767), (-0.228, 0.667, 0.792, 0.76),
    (-0.152, 0.644, 0.79, 0.757), (-0.11, 0.633, 0.718, 0.761), (-0.06, 0.613, 0.754, 0.754),
    (-0.024, 0.603, 0.688, 0.754), (0.001, 0.591, 0.716, 0.754), (0.022, 0.578, 0.636, 0.746),
    (0.038, 0.562, 0.602, 0.743), (0.034, 0.546, 0.605, 0.738), (0.017, 0.569, 0.463, 0.738))
PARENT_STAGES = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)
PARENT_Z = 2.0
USE_PARENT = True
BAR_FRAC = 1.0            # staged reads drop what can't reach the top BAR_FRAC * L
STAGE_BYTES_NARROW = (4, 5, 6, 7, 8, 9, 10, 11, 12)
STAGE_Z = (4.7, 4.425, 4.15, 3.875, 3.6, 3.325, 3.05, 2.775, 2.5)
STAGE_BYTES_FINE_WIDE = (4, 5, 6, 7, 8, 9, 10, 11, 12)
STAGE_Z_FINE_WIDE = (4.0, 3.8125, 3.625, 3.4375, 3.25, 3.125, 3.0, 2.875, 2.75)

# Learned stop (boosted trees, see read_stop_model). Every STOP_EVERY pops the
# model says how sure it is that stopping now loses nothing.
STOP_MODEL_WIDTH = 1024   # merge: wide stop model (stop_model.bin) from this width
STOP_EVERY = 32
STOP_MISS = 0.08          # allowed miss at L = 1024, shrinks as 1/L
STOP_MISS_EXP = 1.0
NARROW_STOP_MISS = 0.05
NARROW_STOP_EVERY = 16
STOP_TUNE_MAX_WIDTH = 400
NARROW_STOP_EVERY_LOW = 8  # more frequent stop checks at L<=400 only; miss formula unchanged
# Confirm-tail stop, same rule as stop20M / stop20Mw640. Only at L >= 4500.
EARLY_STOP_MIN = 4500
EARLY_PATIENCE_FRAC = 0.20
SKIP_STOP = False
NEW_LAYOUT = True
STOP_MIN_WIDTH = 64       # narrow searches below this width never stop early
SMALL_STOP_MISS = 0.15
SMALL_STOP_REF = 200      # above this width the allowed miss shrinks
SMALL_STOP_EXP = 0.6
ROOT_ONLY = False
# time budget of one query (the limit is 3 s): walk, cheap finish, hard stop
WALK_SECONDS = 2.0
FINISH_SECONDS = 2.3
HARD_SECONDS = 2.8
# the walk ends once the query's cost reaches this (0 = no cap). Query time
# follows its cost, so this bounds the time the same way on any CPU and the
# clock deadline above is only a safety net
WALK_COST_CAP = 1_000_000
N_LEAD_NARROW = 4
N_ENTRIES_USED = 0
SKIP_REF = False
SKIP_RESID = False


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

        # time budget is local to this call: 2.0 s for the walk, a little
        # more to finish a cheap rerank, hard stop well before the 3 s limit
        # (the margin is for disks slower than the one we measured on)
        started = time.perf_counter()
        deadline = started + WALK_SECONDS
        finish_by = started + FINISH_SECONDS
        hard_stop = started + HARD_SECONDS
        if stopped is not None:
            stopped[0] = False

        # new reader for every query -> nothing survives between calls
        reader = DiskReader()
        try:
            result, dist_bytes = self._search(
                reader, q, int(search_width), int(top_k),
                deadline, finish_by, hard_stop, stopped)
        finally:
            reader.close()
        return result, int(reader.bytes_read), int(dist_bytes)

    def _search(self, reader, q, search_width, top_k, deadline, finish_by, hard_stop, stopped):
        index_dir = self._index_dir()
        width = max(search_width, top_k, 1)
        if NEW_LAYOUT:
            hdr, meta_dist = read_meta(reader, index_dir)
        else:
            hdr, meta_dist = read_header(reader, index_dir), 0

        # steps 1+2: entry points and the graph walk (navigation codes)
        ids, scores, dist_bytes = graph_walk(
            reader, index_dir, q, width, top_k, hdr, deadline, stopped)
        dist_bytes += meta_dist

        # 10th nav score, shared by refine_set and the rerank-margin clip
        if scores.size > top_k:
            nav_s10 = float(np.partition(scores, scores.size - top_k)[scores.size - top_k])
        else:
            nav_s10 = float(scores.min()) if scores.size else 0.0

        # step 3: re-score the best candidates with the refinement code
        keep = refine_set(scores, width, top_k)
        late = time.perf_counter() >= deadline
        if late:
            if stopped is not None:
                stopped[0] = True
            # already used the walk budget; refine a smaller set (on a cold
            # disk the true neighbours the walk found often rank 100-500 on
            # the nav code, so this can't be too small either)
            keep = top_indices(scores, min(int(keep.size), max(top_k * 8, LATE_REFINE)))
        ids = ids[keep]
        scores = scores[keep]
        order = np.argsort(ids)
        ids = ids[order]
        scores = scores[order]

        do_ref = time.perf_counter() < finish_by and not SKIP_REF
        if do_ref and NEW_LAYOUT:
            raw = reader.read_at(os.path.join(index_dir, REF2_FILE), 16, ids.tolist(), 16)
            ref_codes = np.frombuffer(raw, dtype=np.uint8).reshape(ids.size, 16)
            scores = scores + adc_scores(sq2_lut(q, hdr["ref_scale"]), ref_codes, 4)
            dist_bytes += ids.size * 16
        elif do_ref:
            ref_m, ref_bits = hdr["ref_m"], hdr["ref_bits"]
            ref_codebook, codebook_bytes = read_codebook(reader, os.path.join(index_dir, REF_CODEBOOK_FILE),
                                                         ref_m, ref_bits)
            ref_lut = lookup_table(ref_codebook, q[hdr["perm_ref"]])
            dist_bytes += codebook_bytes
            ref_bytes = ref_m * ref_bits // 8
            raw = reader.read_at(os.path.join(index_dir, REF_CODES_FILE), ref_bytes, ids.tolist(), ref_bytes)
            ref_codes = np.frombuffer(raw, dtype=np.uint8).reshape(ids.size, ref_bytes)
            scores = scores + adc_scores(ref_lut, ref_codes, ref_bits)
            dist_bytes += ids.size * ref_bytes
        elif stopped is not None:
            stopped[0] = True

        # step 4: settle the top-k boundary with int8 / residual / exact rows
        result, rerank_bytes = self._rerank(
            reader, index_dir, q, ids, scores, width, top_k, hdr["dim"],
            finish_by, hard_stop, stopped, hdr.get("sq8_scale"), nav_s10)
        return result, dist_bytes + rerank_bytes

    def _rerank(self, reader, index_dir, q, ids, scores, width, top_k, dim,
                finish_by=None, hard_stop=None, stopped=None, sq8_scale=None,
                nav_s10=None):
        # Candidates clearly inside the top-k are taken as they are. The ones
        # near the boundary are scored again with something more exact:
        # int8 copy -> int8 + residual (has an error bound) -> float32 row.
        # From here on we use database rows (they also break ties).
        def out_of_time(limit):
            return limit is not None and time.perf_counter() >= limit

        def mark_stopped():
            if stopped is not None:
                stopped[0] = True

        dist_bytes = 0
        margin = (adaptive_rerank_margin(nav_s10, width)
                  if nav_s10 is not None else final_margins(width)[1])

        # if the finish budget is already gone, just map the current top-k
        if out_of_time(finish_by):
            mark_stopped()
            keep = top_indices(scores, top_k)
            keep = keep[np.argsort(ids[keep], kind="stable")]
            rows = database_rows(reader, os.path.join(index_dir, ID_MAP_FILE), ids[keep])
            order = np.lexsort((rows, -scores[keep]))[:top_k]
            return [int(i) for i in rows[order]], dist_bytes

        inside, unsure = boundary_split(scores, top_k, margin)
        rows = database_rows(reader, os.path.join(index_dir, ID_MAP_FILE),
                             ids[np.concatenate([inside, unsure])])
        unsure_rows = rows[inside.size:]
        result_ids = [rows[:inside.size]]
        result_scores = [scores[inside]]
        need = top_k - inside.size

        if need > 0 and unsure.size:
            order = np.argsort(unsure_rows, kind="stable")
            cand = ids[unsure][order]
            cand_rows = unsure_rows[order]

            if out_of_time(finish_by) or out_of_time(hard_stop):
                mark_stopped()
                best = np.lexsort((cand_rows, -scores[unsure][order]))[:need]
                result_ids.append(cand_rows[best])
                result_scores.append(scores[unsure][order][best])
                need = 0
            else:
                # int8 copies
                if sq8_scale is not None:
                    # scale came with the meta file (already counted there)
                    scale = sq8_scale
                    raw = reader.read_at(os.path.join(index_dir, SQ8H_FILE), dim, cand.tolist(), dim)
                    dist_bytes -= scale.nbytes
                else:
                    scale = np.frombuffer(reader.read_file(os.path.join(index_dir, SQ8_SCALE_FILE)),
                                          dtype=np.float32)
                    raw = reader.read_at(os.path.join(index_dir, SQ8_FILE), dim, cand.tolist(), dim)
                sq = np.frombuffer(raw, dtype=np.int8).reshape(cand.size, dim)
                sq_scores = int8_scores(sq, q, scale)
                dist_bytes += scale.nbytes + cand.size * dim
                inside2, unsure2 = boundary_split(sq_scores, need, SQ8_MARGIN)
                result_ids.append(cand_rows[inside2])
                result_scores.append(sq_scores[inside2])
                need -= inside2.size
                rest = cand[unsure2]
                rest_rows = cand_rows[unsure2]

                if need > 0 and rest.size and SKIP_RESID:
                    exact_rows = np.sort(rest_rows)
                    raw = reader.read_at(self.db_path, ROW_BYTES, exact_rows.tolist(), ROW_BYTES)
                    vectors = np.frombuffer(raw, dtype=np.float32).reshape(exact_rows.size, dim)
                    exact = exact_scores(vectors, q)
                    dist_bytes += exact_rows.size * ROW_BYTES
                    best = np.lexsort((exact_rows, -exact))[:max(need, 0)]
                    result_ids.append(exact_rows[best])
                    result_scores.append(exact[best])
                elif need > 0 and rest.size:
                    if out_of_time(finish_by) or out_of_time(hard_stop):
                        mark_stopped()
                        best = np.lexsort((rest_rows, -sq_scores[unsure2]))[:need]
                        result_ids.append(rest_rows[best])
                        result_scores.append(sq_scores[unsure2][best])
                        need = 0
                    else:
                        # residual layer
                        if sq8_scale is not None:
                            # same rounding as the build: no read needed
                            fine_scale = (sq8_scale / 254.0).astype(np.float32)
                            raw = reader.read_at(os.path.join(index_dir, SQ8RH_FILE), dim, rest.tolist(), dim)
                            dist_bytes += rest.size * dim
                        else:
                            fine_scale = np.frombuffer(reader.read_file(os.path.join(index_dir, SQ8R_SCALE_FILE)),
                                                       dtype=np.float32)
                            raw = reader.read_at(os.path.join(index_dir, SQ8R_FILE), dim, rest.tolist(), dim)
                            dist_bytes += fine_scale.nbytes + rest.size * dim
                        residual = np.frombuffer(raw, dtype=np.int8).reshape(rest.size, dim)
                        fine, bound = fine_scores(sq_scores[unsure2], residual, q, fine_scale)
                        if (residual[:, 0] == -128).any():
                            # some row has no error bound, so nothing is sure
                            inside3 = np.empty(0, dtype=np.int64)
                            unsure3 = np.arange(rest.size)
                        else:
                            inside3, unsure3 = boundary_split(fine, need, bound + FINE_SLACK)
                        result_ids.append(rest_rows[inside3])
                        result_scores.append(fine[inside3])
                        need -= inside3.size

                        # exact float32 rows for whatever is left
                        if need > 0 and unsure3.size:
                            if out_of_time(finish_by) or out_of_time(hard_stop):
                                mark_stopped()
                                leftover_rows = rest_rows[unsure3]
                                leftover_scores = fine[unsure3]
                                best = np.lexsort((leftover_rows, -leftover_scores))[:need]
                                result_ids.append(leftover_rows[best])
                                result_scores.append(leftover_scores[best])
                            else:
                                exact_rows = np.sort(rest_rows[unsure3])
                                raw = reader.read_at(self.db_path, ROW_BYTES, exact_rows.tolist(), ROW_BYTES)
                                vectors = np.frombuffer(raw, dtype=np.float32).reshape(exact_rows.size, dim)
                                exact = exact_scores(vectors, q)
                                dist_bytes += exact_rows.size * ROW_BYTES
                                best = np.lexsort((exact_rows, -exact))[:max(need, 0)]
                                result_ids.append(exact_rows[best])
                                result_scores.append(exact[best])

        result_ids = np.concatenate(result_ids)
        result_scores = np.concatenate(result_scores)
        order = np.lexsort((result_ids, -result_scores))[:top_k]
        return [int(i) for i in result_ids[order]], dist_bytes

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
# Reading the index
# ----------------------------------------------------------------------
def read_header(reader, index_dir):
    raw = reader.read_file(os.path.join(index_dir, HEADER_FILE))
    fields = np.frombuffer(raw, dtype=np.int32, count=HEADER_FIELDS)
    if fields[0] != INDEX_MAGIC:
        raise ValueError(f"{index_dir} is not a graph index")
    dim = int(fields[2])
    hdr = {
        "rows": int(fields[1]),
        "dim": dim,
        "degree": int(fields[3]),
        "nav_m": int(fields[4]),
        "nav_bits": int(fields[5]),
        "ref_m": int(fields[6]),
        "ref_bits": int(fields[7]),
        "entries": int(fields[8]),
        "id_bits": int(fields[9]),
        "leaves": int(fields[10]),
    }
    pos = HEADER_FIELDS * 4
    perms = np.frombuffer(raw, dtype=np.uint8, offset=pos, count=2 * dim).astype(np.int64)
    hdr["perm_nav"] = perms[:dim]
    hdr["perm_ref"] = perms[dim:]
    pos += 2 * dim
    lengths = np.frombuffer(raw, dtype=np.uint8, offset=pos, count=GAP_CLASSES)
    hdr["gap_lengths"] = [int(x) for x in lengths]
    hdr["gap_decoder"] = gap_decoder(hdr["gap_lengths"])
    return hdr


def read_codebook(reader, path, m, bits):
    # returns the codebook and its size in bytes (that's what building the
    # lookup table compares against, so it goes into dist_bytes)
    raw = reader.read_file(path)
    return decode_codebook(raw, m, bits), len(raw)


def decode_codebook(raw, m, bits):
    size = len(raw) - 2 * m
    entries = np.frombuffer(raw, dtype=np.int8, count=size).reshape(m, 1 << bits, -1)
    scales = np.frombuffer(raw, dtype=np.float16, offset=size, count=m).astype(np.float32)
    return entries.astype(np.float32) * scales[:, None, None]


def lookup_table(codebook, q_permuted):
    # lut[j, c] = dot(query part j, centroid c of subspace j)
    m, _, dsub = codebook.shape
    return np.einsum("mkd,md->mk", codebook, q_permuted.reshape(m, dsub))


def adc_table(lut, bits):
    # per code byte: the lut values of the subspaces in that byte for each of
    # the 256 byte values (4-bit codes: low nibble = even subspace)
    if bits == 8:
        return lut[:, :, None]
    x = np.arange(256)
    low = lut[0::2][:, x & 0x0F]
    high = lut[1::2][:, x >> 4]
    return np.stack([low, high], axis=-1)


def adc_scores(lut, codes, bits):
    # dot product of the query with PQ coded vectors
    scores = np.zeros(codes.shape[0], dtype=np.float32)
    for j in range(lut.shape[0]):
        if bits == 8:
            sub = codes[:, j]
        elif j % 2 == 0:
            sub = codes[:, j // 2] & 0x0F
        else:
            sub = codes[:, j // 2] >> 4
        scores += lut[j, sub]
    return scores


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


# ----------------------------------------------------------------------
# Learned stop
# ----------------------------------------------------------------------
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


def read_stop_model(reader, path):
    """Boosted trees (heap order, node i -> children 2i+1, 2i+2).
    Plain layout: uint16 trees, uint8 depth, uint8 inputs, split inputs (uint8),
    thresholds (f16), leaf values (f16), bias (f16).
    Packed layout (depth byte + 128): per input a f16 start and step of a
    threshold grid, split inputs as 4 bits, thresholds as grid index (255 =
    always left), f16 scale + int8 leaf values, bias.
    Returns (split, threshold, value, bias) as python lists."""
    raw = reader.read_file(path)
    n_trees = int.from_bytes(raw[:2], "little")
    depth = raw[2] & 31
    n_inputs = raw[3]
    inner = (1 << depth) - 1
    leaves = 1 << depth
    n = n_trees * inner
    if raw[2] & 64:
        # bottom4 compact layout: 4-bit split inputs, f16 thresholds, leaf values
        # f16 (flag 32 clear) or int8 with one f16 scale per tree (flag 32 set), bias
        o = 4
        nib = np.frombuffer(raw, dtype=np.uint8, count=(n + 1) // 2, offset=o)
        split = np.stack([nib >> 4, nib & 15], axis=1).ravel()[:n].astype(np.intp).reshape(n_trees, inner)
        o += (n + 1) // 2
        threshold = np.frombuffer(raw, dtype="<f2", count=n, offset=o).reshape(n_trees, inner)
        o += 2 * n
        if raw[2] & 32:
            tscale = np.frombuffer(raw, dtype="<f2", count=n_trees, offset=o).astype(np.float64)
            o += 2 * n_trees
            value = np.frombuffer(raw, dtype=np.int8, count=n_trees * leaves, offset=o).reshape(n_trees, leaves) * tscale[:, None]
            o += n_trees * leaves
        else:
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
        o = 4
        split = np.frombuffer(raw, dtype=np.uint8, count=n, offset=o).reshape(n_trees, inner)
        o += n
        threshold = np.frombuffer(raw, dtype="<f2", count=n, offset=o).reshape(n_trees, inner)
        o += 2 * n
        value = np.frombuffer(raw, dtype="<f2", count=n_trees * leaves, offset=o).reshape(n_trees, leaves)
        bias = float(np.frombuffer(raw, dtype="<f2", count=1, offset=o + 2 * n_trees * leaves)[0])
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


def stop_threshold(width):
    if width >= WIDE_FROM:
        miss = STOP_MISS * (width / STOP_MODEL_WIDTH) ** -STOP_MISS_EXP
    else:
        miss = NARROW_STOP_MISS
    return math.log((1 - miss) / miss)


# ----------------------------------------------------------------------
# Staged code reads
# ----------------------------------------------------------------------
def byte_runs(cols):
    # sorted byte positions -> list of (start, length) runs
    runs = []
    for c in cols.tolist():
        if runs and runs[-1][0] + runs[-1][1] == c:
            runs[-1][1] += 1
        else:
            runs.append([c, 1])
    return [tuple(r) for r in runs]


def staged_read_plan(tab, width):
    # contrib[b, x] = what byte b adds to the score when it is x.
    # Bytes whose contribution varies most for this query are read first.
    contrib = tab.sum(axis=2, dtype=np.float64)
    mean = contrib.mean(axis=1)
    var = contrib.var(axis=1)
    g = STAGE_GROUP if width >= FINE_STAGE_MAX else 1
    groups = np.argsort(-var.reshape(-1, g).sum(axis=1), kind="stable")
    rank = (groups[:, None] * g + np.arange(g)).ravel()
    if width < WIDE_STAGE_WIDTH:
        stage_bytes, stage_z = STAGE_BYTES_NARROW, STAGE_Z
    elif width < FINE_STAGE_MAX:
        stage_bytes, stage_z = STAGE_BYTES_FINE_WIDE, STAGE_Z_FINE_WIDE
    else:
        stage_bytes, stage_z = STAGE_BYTES, STAGE_Z_WIDE
    tests = []
    start = 0
    for k, z in zip(stage_bytes, stage_z):
        cols = np.sort(rank[start:k])
        rest = rank[k:]
        lift = float(mean[rest].sum() + z * math.sqrt(var[rest].sum()))
        tests.append((byte_runs(cols), cols, lift))
        start = k
    cols = np.sort(rank[start:])
    return contrib, tests, (byte_runs(cols), cols)


# ----------------------------------------------------------------------
# Entry points
# ----------------------------------------------------------------------
def parent_read_plan(contrib, width):
    # same byte order as staged_read_plan; per stage: runs, cols, k, mu, sd
    mean = contrib.mean(axis=1)
    var = contrib.var(axis=1)
    g = STAGE_GROUP if width >= FINE_STAGE_MAX else 1
    groups = np.argsort(-var.reshape(-1, g).sum(axis=1), kind="stable")
    rank = (groups[:, None] * g + np.arange(g)).ravel()
    n = rank.size
    tests = []
    start = 0
    for k in PARENT_STAGES:
        if k <= start or k >= n:
            continue
        cols = np.sort(rank[start:k])
        rest = rank[k:]
        mu = float(mean[rest].sum())
        sd = math.sqrt(float(var[rest].sum()))
        a, b, c, sres = PARENT_FIT[k - 1]
        tests.append((byte_runs(cols), cols, rank[k:], a * sd + c * mu + PARENT_Z * sres * sd, b))
        start = k
    cols = np.sort(rank[start:])
    return tests, (byte_runs(cols), cols)


def block_order(contrib, g=STAGE_GROUP):
    # g-byte blocks of the code, most varying (for this query) first
    var = contrib.var(axis=1)
    return np.argsort(-var.reshape(-1, g).sum(axis=1), kind="stable").tolist()


def rank_table(reader, table, count, lo, hi, contrib, blocks, keep, always=None, g=STAGE_GROUP,
               n_lead=RANK_QUARTERS):
    """Rows lo..hi of a block table (count ids, then the codes cut in g-byte
    blocks). Rank them by the first n_lead blocks, then score the `keep` best
    (+ row `always`) with the whole code. Returns ids, scores, row numbers
    and dist_bytes."""
    lead, rest = blocks[:n_lead], blocks[n_lead:]
    n = hi - lo
    guess = np.zeros(n)
    for k in lead:
        raw = reader.read(table, n * g, count * ID_BYTES + (k * count + lo) * g)
        part = np.frombuffer(raw, dtype=np.uint8).reshape(n, g)
        guess += contrib[k * g + np.arange(g), part].sum(axis=1)
    rows = np.argsort(-guess, kind="stable")[:keep]
    if always is not None:
        rows = np.union1d(rows, [always - lo])
    rows = np.sort(rows)
    scores = guess[rows]
    for k in rest:
        offsets = [count * ID_BYTES + (k * count + lo + int(r)) * g for r in rows]
        raw = b"".join(reader.read(table, g, off) for off in offsets)
        part = np.frombuffer(raw, dtype=np.uint8).reshape(rows.size, g)
        scores = scores + contrib[k * g + np.arange(g), part].sum(axis=1)
    raw = b"".join(reader.read(table, ID_BYTES, (lo + int(r)) * ID_BYTES) for r in rows)
    ids = np.frombuffer(raw, dtype="<u4").astype(np.int64)
    spent = (n * len(lead) + rows.size * len(rest)) * g
    return ids, scores, lo + rows, spent


def pick_seeds(reader, index_dir, contrib, width, hdr):
    """Score the entry points, and the leaf medoids under the best entries.
    Returns the scores we got ({id: score}), the seeds and the dist_bytes."""
    n_entries, n_leaves = hdr["entries"], hdr["leaves"]
    wide = width >= DEEP_WIDTH
    if wide:
        keep, take = WIDE_RESCORE
        entries_file, leaves_file = ENTRIES_Q_FILE, ENTRY_LEAVES_Q_FILE
        g, n_lead = STAGE_GROUP, RANK_QUARTERS
        blocks = block_order(contrib)
        groups = DEEP_GROUPS
    else:
        # narrow searches rank by the 4 most varying single bytes
        keep, take = ENTRY_RESCORE, LEAF_RESCORE
        entries_file, leaves_file = ENTRIES_B_FILE, ENTRY_LEAVES_B_FILE
        g, n_lead = 1, N_LEAD_NARROW
        blocks = block_order(contrib, 1)
        groups = NARROW_GROUPS
    if not n_leaves:
        groups = 0
    dist_bytes = 0

    if not wide and "e_ids" in hdr:
        # small entry table from the meta file: whole codes, already read
        e_ids = hdr["e_ids"]
        nb = contrib.shape[0]
        e_scores = contrib[np.arange(nb)[None, :], hdr["e_codes"]].sum(axis=1)
        scored = dict(zip(e_ids.tolist(), e_scores.tolist()))
        by_score = np.argsort(-e_scores, kind="stable")
        seeds = [int(e_ids[i]) for i in by_score[:SEED_ENTRIES]] + [int(e_ids[0])]
        return scored, seeds, 0
    if ROOT_ONLY:
        raw = reader.read(os.path.join(index_dir, entries_file), ID_BYTES, 0)
        root = int(np.frombuffer(raw, dtype="<u4")[0])
        nb = contrib.shape[0]
        code = np.frombuffer(reader.read(os.path.join(index_dir, NAV_CODES_FILE), nb, root * nb), dtype=np.uint8)
        return {root: float(contrib[np.arange(nb), code].sum())}, [root], nb
    hi_e = N_ENTRIES_USED or n_entries
    entry_ids, entry_scores, rows, spent = rank_table(
        reader, os.path.join(index_dir, entries_file), n_entries, 0, hi_e,
        contrib, blocks, keep, always=0, g=g, n_lead=n_lead)
    dist_bytes += spent
    root = int(entry_ids[0])     # row 0 is the root, always included
    by_score = np.argsort(-entry_scores)
    seeds = [int(entry_ids[i]) for i in by_score[:SEED_ENTRIES]] + [root]
    scored = dict(zip(entry_ids.tolist(), entry_scores.tolist()))

    # leaf medoids grouped under the best entries
    best_rows = rows[by_score[:groups]]
    leaf_ids, leaf_scores = [], []
    for e in sorted(best_rows.tolist()):
        raw = reader.read(os.path.join(index_dir, ENTRY_GROUPS_FILE), 8, 4 * e)
        lo, hi = np.frombuffer(raw, dtype="<u4").tolist()
        if hi <= lo:
            continue
        ids, scores, _, spent = rank_table(reader, os.path.join(index_dir, leaves_file), n_leaves, lo, hi,
                                           contrib, blocks, take, g=g, n_lead=n_lead)
        leaf_ids.append(ids)
        leaf_scores.append(scores)
        dist_bytes += spent
    if leaf_ids:
        leaf_ids = np.concatenate(leaf_ids)
        leaf_scores = np.concatenate(leaf_scores)
        for u, s in zip(leaf_ids.tolist(), leaf_scores.tolist()):
            scored.setdefault(u, s)
        for i in np.argsort(-leaf_scores)[:DEEP_SEEDS]:
            seeds.append(int(leaf_ids[i]))
    return scored, seeds, dist_bytes


# ----------------------------------------------------------------------
# Graph walk
# ----------------------------------------------------------------------
_pread = pread
_add_reduce = np.add.reduce
_compress = itertools.compress


def graph_walk(reader, index_dir, q, width, top_k, hdr, deadline=None, stopped=None):
    """Best-first search keeping the `width` best candidates. Returns the ids
    and navigation scores of every vector we scored (in the order they were
    scored) and the dist_bytes."""
    nav_m, nav_bits, decoder = hdr["nav_m"], hdr["nav_bits"], hdr["gap_decoder"]
    nav_bytes = nav_m * nav_bits // 8
    slots_path = os.path.join(index_dir, ADJ_SLOTS_FILE)
    codes_path = os.path.join(index_dir, NAV_CODES_FILE)

    if "nav_cb" in hdr:
        nav_codebook, codebook_bytes = hdr["nav_cb"], 0     # counted with the meta file
    else:
        nav_codebook, codebook_bytes = read_codebook(reader, os.path.join(index_dir, NAV_CODEBOOK_FILE),
                                                     nav_m, nav_bits)
    lut = lookup_table(nav_codebook, q[hdr["perm_nav"]])
    dist_bytes = codebook_bytes
    tab = adc_table(lut, nav_bits)
    all_bytes = np.arange(nav_bytes)
    contrib, tests, (last_runs, last_cols) = staged_read_plan(tab, width)
    if USE_PARENT:
        ptests, (plast_runs, plast_cols) = parent_read_plan(contrib, width)
        # every parent stage reads one byte per candidate: take a leaner loop for it
        lean = [(runs[0][0], contrib[runs[0][0]], rest_cols, base, b)
                for runs, cols, rest_cols, base, b in ptests
                if len(runs) == 1 and runs[0][1] == 1 and cols.size == 1]
        lean = lean if len(lean) == len(ptests) else None
        lean_l = None if lean is None else [(c, crow.tolist(), rest_cols, base, b) for c, crow, rest_cols, base, b in lean]
        lean_cols = None if lean is None else np.array([t[0] for t in lean])
    else:
        lean = None
    cfd = None           # fd of the codes file, taken the first time the lean loop needs it
    full_codes = {}      # nav codes we read whole this query (parents for the rule above)
    # one slot per vector; if every part of a split file holds whole slots, no
    # slot crosses two parts and it can be read from its part directly
    s_starts, s_fds, _ = reader.open(slots_path)
    slot_first = [s // ADJ_SLOT_BYTES for s in s_starts]
    direct = all(s % ADJ_SLOT_BYTES == 0 for s in s_starts)

    scored, seeds, spent = pick_seeds(reader, index_dir, contrib, width, hdr)
    dist_bytes += spent

    # stop model (wide or narrow one)
    stop_at = stop_threshold(width)
    if SKIP_STOP or ("nav_cb" in hdr and width < STOP_MIN_WIDTH):
        model = None
        every = 1 << 60
    elif width >= WIDE_FROM:
        model = read_stop_model(reader, os.path.join(index_dir, STOP_MODEL_FILE))
        every = STOP_EVERY
    elif "nav_cb" in hdr:
        model = read_stop_model(reader, os.path.join(index_dir, STOP_SMALL_FILE))
        every = NARROW_STOP_EVERY_LOW if width <= STOP_TUNE_MAX_WIDTH else NARROW_STOP_EVERY
        miss = SMALL_STOP_MISS * min(1.0, SMALL_STOP_REF / width) ** SMALL_STOP_EXP
        stop_at = math.log((1 - miss) / miss)
    else:
        model = read_stop_model(reader, os.path.join(index_dir, NARROW_STOP_FILE))
        every = NARROW_STOP_EVERY
    state = StopState(scored.values())
    h100 = state.heaps[100]

    # best = min-heap of the `width` best (score, id) in the candidate list
    # frontier = max-heap of candidates not expanded yet
    # bar = the `width` best scores seen so far (also the ones we did not push)
    best, frontier = [], []
    considered, expanded = set(), set()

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
    bar_w = max(top_k, int(math.ceil(width * BAR_FRAC)))
    bar = sorted(scored.values(), reverse=True)[:bar_w]
    heapq.heapify(bar)

    step = -1
    skipped = 0          # neighbours dropped by the staged reads
    cost_cap = WALK_COST_CAP or math.inf
    dist_weight = C / FLOAT32_VECTOR_BYTES
    while frontier:
        if deadline is not None and time.perf_counter() >= deadline:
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

        if direct:
            i = bisect_right(slot_first, v) - 1
            fd, off = s_fds[i], (v - slot_first[i]) * ADJ_SLOT_BYTES
            head = _pread(fd, 1, off)
            if len(head) != 1:
                raise IOError(f"short read from {slots_path} at slot {v}")
            length = head[0]
            packed = _pread(fd, length, off + 1) if length else b""
            if len(packed) != length:
                raise IOError(f"short read from {slots_path} at slot {v}")
            reader.bytes_read += 1 + length
        else:
            length = reader.read(slots_path, 1, v * ADJ_SLOT_BYTES)[0]
            packed = reader.read(slots_path, length, v * ADJ_SLOT_BYTES + 1) if length else b""
        if not length:
            continue
        new, known = [], []
        for u in decode_list(packed, v, decoder):
            if u not in considered:
                if u in scored:
                    known.append(u)      # scored up front, no read needed
                else:
                    new.append(u)
        considered.update(new)

        scores = None
        pcode = full_codes.get(v) if USE_PARENT else None
        if new and len(bar) >= bar_w and pcode is not None:
            # staged reads, unread bytes predicted from the parent's code
            pc = contrib[all_bytes, pcode]
            if lean is not None and cfd is None:
                cfd = reader.fd(codes_path)
                cfd = -1 if cfd is None else cfd
            if lean is not None and cfd >= 0:
                bar0 = bar[0]
                stg = [(c, crl, base + b * float(_add_reduce(pc[rest_cols]))) for c, crl, rest_cols, base, b in lean_l]
                nread = 0
                surv, svals = [], []
                try:
                    for u in new:
                        o = u * nav_bytes
                        part = 0.0
                        vals = []
                        for c, crl, th in stg:
                            x = _pread(cfd, 1, o + c)[0]
                            vals.append(x)
                            part = part + crl[x]
                            if not (part + th >= bar0):
                                break
                        else:
                            surv.append(u)
                            svals.append(vals)
                        nread += len(vals)
                except IndexError:
                    raise IOError(f"short read from {codes_path}") from None
                reader.bytes_read += nread
                dist_bytes += nread
                skipped += len(new) - len(surv)
                new = surv
                if new:
                    codes = np.empty((len(new), nav_bytes), dtype=np.uint8)
                    codes[:, lean_cols] = np.array(svals, dtype=np.uint8)
                    rows = np.arange(len(new))
            else:
                codes = np.empty((len(new), nav_bytes), dtype=np.uint8)
                rows = np.arange(len(new))
                part = 0.0
                for runs, cols, rest_cols, base, b in ptests:
                    m = len(new)
                    raw = reader.read_runs(codes_path, runs, new, nav_bytes)
                    chunk = np.frombuffer(raw, dtype=np.uint8).reshape(m, cols.size)
                    dist_bytes += m * cols.size
                    codes[rows[:, None], cols] = chunk
                    part = part + contrib[cols, chunk].sum(axis=1)
                    go = part + (base + b * float(pc[rest_cols].sum())) >= bar[0]
                    new = [u for u, ok in zip(new, go.tolist()) if ok]
                    skipped += m - len(new)
                    if not new:
                        break
                    rows = rows[go]
                    part = part[go]
            if new:
                m = len(new)
                raw = reader.read_runs(codes_path, plast_runs, new, nav_bytes)
                codes[rows[:, None], plast_cols] = np.frombuffer(raw, dtype=np.uint8).reshape(m, plast_cols.size)
                dist_bytes += m * plast_cols.size
                codes = codes[rows]
                scores = tab[all_bytes, codes].reshape(m, -1).cumsum(axis=1)[:, -1]
        elif new and len(bar) >= bar_w:
            # staged reads, drop neighbours that can't make it into the list
            codes = np.empty((len(new), nav_bytes), dtype=np.uint8)
            rows = np.arange(len(new))
            part = 0.0
            for runs, cols, lift in tests:
                m = len(new)
                raw = reader.read_runs(codes_path, runs, new, nav_bytes)
                chunk = np.frombuffer(raw, dtype=np.uint8).reshape(m, cols.size)
                dist_bytes += m * cols.size
                codes[rows[:, None], cols] = chunk
                part = part + contrib[cols, chunk].sum(axis=1)
                go = part + lift >= bar[0]
                new = [u for u, ok in zip(new, go.tolist()) if ok]
                skipped += m - len(new)
                if not new:
                    break
                rows = rows[go]
                part = part[go]
            if new:
                m = len(new)
                raw = reader.read_runs(codes_path, last_runs, new, nav_bytes)
                codes[rows[:, None], last_cols] = np.frombuffer(raw, dtype=np.uint8).reshape(m, last_cols.size)
                dist_bytes += m * last_cols.size
                # add up in byte order, same as reading the whole code
                codes = codes[rows]
                scores = tab[all_bytes, codes].reshape(m, -1).cumsum(axis=1)[:, -1]
        elif new:
            raw = reader.read_at(codes_path, nav_bytes, new, nav_bytes)
            codes = np.frombuffer(raw, dtype=np.uint8).reshape(len(new), nav_bytes)
            dist_bytes += len(new) * nav_bytes
            scores = tab[all_bytes, codes].reshape(len(new), -1).cumsum(axis=1)[:, -1]

        if new:
            if USE_PARENT:
                for u, c in zip(new, codes):
                    full_codes[u] = c
            for u, s in zip(new, scores.tolist()):
                scored[u] = s
                if len(bar) < bar_w:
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



# ----------------------------------------------------------------------
# bottom2 layout: one small meta file read up front
# ----------------------------------------------------------------------
META_FIXED = 4 + 2 + 2 + 2 + GAP_CLASSES + DIMENSION     # magic, counts, gap lengths, perm
NAV_CB_BYTES = 32 * 16 * 2 + 2 * 32                       # int8 centroids + f16 scales
NAV_CB4_BYTES = 32 * 16 * 2 // 2 + 2 * 32                 # int4 centroids + f16 scales


def encode_codebook4(codebook):
    # int4 (-7..7, stored +8 in a nibble) times a float16 scale per subspace
    scales = (np.abs(codebook).max(axis=(1, 2)) / 7.0).astype(np.float16)
    scales[scales == 0] = 1.0
    v = np.clip(np.rint(codebook / scales.astype(np.float32)[:, None, None]), -7, 7).astype(np.int64) + 8
    flat = v.reshape(-1)
    return (flat[0::2] | (flat[1::2] << 4)).astype(np.uint8).tobytes() + scales.tobytes()


def decode_codebook4(raw, m=32, ksub=16, dsub=2):
    n = m * ksub * dsub
    b = np.frombuffer(raw, dtype=np.uint8, count=n // 2)
    v = np.empty(n, dtype=np.int64)
    v[0::2] = b & 15
    v[1::2] = b >> 4
    scales = np.frombuffer(raw, dtype=np.float16, offset=n // 2, count=m).astype(np.float32)
    return (v - 8).reshape(m, ksub, dsub).astype(np.float32) * scales[:, None, None]


def read_meta(reader, index_dir):
    """Reads meta.bin (one read). Returns hdr dict and the dist_bytes of what
    the query compares against right away (codebook, entry codes) plus the
    two scale vectors (they get multiplied with the query)."""
    path = os.path.join(index_dir, META_FILE)
    raw = reader.read_file(path)
    magic = int.from_bytes(raw[0:4], "little")
    n_small = int.from_bytes(raw[4:6], "little")
    n_entries = int.from_bytes(raw[6:8], "little")
    n_leaves = int.from_bytes(raw[8:10], "little")
    if magic not in (META_MAGIC, META_MAGIC4):
        raise ValueError(f"{index_dir} has no bottom2 meta file")
    pos = 10
    lengths = [int(x) for x in raw[pos:pos + GAP_CLASSES]]
    pos += GAP_CLASSES
    perm = np.frombuffer(raw, dtype=np.uint8, count=DIMENSION, offset=pos).astype(np.int64)
    pos += DIMENSION
    cb_bytes = NAV_CB4_BYTES if magic == META_MAGIC4 else NAV_CB_BYTES
    if magic == META_MAGIC4:
        nav_cb = decode_codebook4(raw[pos:pos + cb_bytes])
    else:
        nav_cb = decode_codebook(raw[pos:pos + cb_bytes], 32, 4)
    pos += cb_bytes
    ref_scale = np.frombuffer(raw, dtype="<f2", count=DIMENSION, offset=pos).astype(np.float32)
    pos += 2 * DIMENSION
    sq8_scale = np.frombuffer(raw, dtype="<f2", count=DIMENSION, offset=pos).astype(np.float32)
    pos += 2 * DIMENSION
    e_ids = np.frombuffer(raw, dtype="<u4", count=n_small, offset=pos).astype(np.int64)
    pos += 4 * n_small
    e_codes = np.frombuffer(raw, dtype=np.uint8, count=n_small * 16, offset=pos).reshape(n_small, 16)
    hdr = {"dim": DIMENSION, "nav_m": 32, "nav_bits": 4, "ref_m": 32, "ref_bits": 4,
           "entries": n_entries, "leaves": n_leaves, "perm_nav": perm, "gap_lengths": lengths,
           "gap_decoder": gap_decoder(lengths), "nav_cb": nav_cb, "ref_scale": ref_scale,
           "sq8_scale": sq8_scale, "e_ids": e_ids, "e_codes": e_codes}
    dist = cb_bytes + 2 * DIMENSION + 2 * DIMENSION + n_small * 16
    return hdr, dist


def sq2_lut(q, ref_scale):
    # lut[j, c] for the 2-bit-per-dimension residual code (low 2 bits = even dim)
    a = (q * ref_scale)[:, None] * GAUSS_LEVELS[None, :]          # 64 x 4
    c = np.arange(16)
    return (a[0::2][:, c & 3] + a[1::2][:, c >> 2]).astype(np.float64)


def ref_codebook_sq2(ref_scale):
    cb = np.empty((32, 16, 2))
    c = np.arange(16)
    cb[:, :, 0] = ref_scale[0::2, None] * GAUSS_LEVELS[c & 3][None, :]
    cb[:, :, 1] = ref_scale[1::2, None] * GAUSS_LEVELS[c >> 2][None, :]
    return cb


def f16_up(x):
    # float16 values >= x (so int8 copies never clip more than with x)
    h = np.asarray(x, dtype=np.float32).astype(np.float16)
    low = h.astype(np.float32) < x
    h[low] = np.nextafter(h[low], np.float16(np.inf))
    return h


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


def _fresh(path):
    # never write through a symlink (experiment folders link to shared files)
    if os.path.islink(path):
        os.remove(path)
    return path


def repack_index(Xs, src, out, n_entries=32, seed=2026, log=print, nav4=False, int8=True):
    """Writes the bottom2 files into `out` from a stock index in `src` and the
    vectors in internal order Xs. Big unchanged files (adjacency, nav codes,
    id map, wide-search tables) are expected in out already (or copied)."""
    os.makedirs(out, exist_ok=True)
    n = Xs.shape[0]
    hraw = open(os.path.join(src, HEADER_FILE), "rb").read()
    fields = np.frombuffer(hraw, dtype=np.int32, count=HEADER_FIELDS)
    n_stock_entries, n_leaves = int(fields[8]), int(fields[10])
    perm = np.frombuffer(hraw, dtype=np.uint8, offset=HEADER_FIELDS * 4, count=DIMENSION).astype(np.int64)
    lengths = np.frombuffer(hraw, dtype=np.uint8, offset=HEADER_FIELDS * 4 + 2 * DIMENSION, count=GAP_CLASSES)
    cb_raw = open(os.path.join(src, NAV_CODEBOOK_FILE), "rb").read()
    assert len(cb_raw) == NAV_CB_BYTES
    nav_cb = decode_codebook(cb_raw, 32, 4)
    eta = ANISO_ETA
    if nav4:
        cb_raw = encode_codebook4(nav_cb)
        nav_cb = decode_codebook4(cb_raw)
        codes = np.memmap(_fresh(os.path.join(out, NAV_CODES_FILE)), dtype=np.uint8, mode="w+", shape=(n, 16))
        for s in range(0, n, 1 << 17):
            x = normalize_rows(np.asarray(Xs[s:s + (1 << 17)]))
            codes[s:s + x.shape[0]] = aniso_encode(x[:, perm], x[:, perm], nav_cb, 4, eta)
        codes.flush()
        del codes
        log("int4-codebook navigation codes written")
        nav_codes = np.memmap(os.path.join(out, NAV_CODES_FILE), dtype=np.uint8, mode="r", shape=(n, 16))
    else:
        nav_codes = np.memmap(os.path.join(src, NAV_CODES_FILE), dtype=np.uint8, mode="r", shape=(n, 16))
    # residual scale per dimension from a sample
    rng = np.random.default_rng(seed + 11)
    rows = np.sort(rng.choice(n, min(n, 200_000), replace=False))
    x = normalize_rows(np.asarray(Xs[rows]))
    r = x - pq_reconstruct(nav_cb, 4, perm, np.asarray(nav_codes[rows]))
    ref_scale = f16_up(r.std(axis=0)).astype(np.float32)
    cb = ref_codebook_sq2(ref_scale)
    ident = np.arange(DIMENSION)
    ref = np.memmap(_fresh(os.path.join(out, REF2_FILE)), dtype=np.uint8, mode="w+", shape=(n, 16))
    chunk = 1 << 17
    for s in range(0, n, chunk):
        x = normalize_rows(np.asarray(Xs[s:s + chunk]))
        r = x - pq_reconstruct(nav_cb, 4, perm, np.asarray(nav_codes[s:s + chunk]))
        ref[s:s + x.shape[0]] = aniso_encode(r, x, cb, 4, eta)
    ref.flush()
    del ref
    log("residual codes written")
    # int8 copies with float16 scales
    if not int8:
        log("int8 copies: kept")
    srows = np.sort(np.random.default_rng(seed + 4).choice(n, min(n, 1_000_000), replace=False))
    scale = (np.abs(np.asarray(Xs[srows])).max(axis=0) / 127.0).astype(np.float32)
    scale[scale == 0] = 1.0
    scale = f16_up(scale).astype(np.float32)
    fine_scale = (scale / 254.0).astype(np.float32)
    o8 = np.memmap(_fresh(os.path.join(out, SQ8H_FILE)), dtype=np.int8, mode="w+", shape=(n, DIMENSION)) if int8 else None
    o8r = np.memmap(_fresh(os.path.join(out, SQ8RH_FILE)), dtype=np.int8, mode="w+", shape=(n, DIMENSION)) if int8 else None
    for s in (range(0, n, 1 << 20) if int8 else []):
        x = np.asarray(Xs[s:s + (1 << 20)])
        q8 = sq8(x, scale)
        o8[s:s + x.shape[0]] = q8
        o8r[s:s + x.shape[0]] = sq8_residual(x, q8, scale, fine_scale)
    if int8:
        o8.flush()
        o8r.flush()
    del o8, o8r
    log("int8 copies written")
    # small entry table
    root = int(np.frombuffer(open(os.path.join(src, ENTRIES_FILE), "rb").read(4), dtype="<u4")[0])
    e_ids, e_codes = small_entries(Xs, nav_codes, root, n_entries, seed + 12)
    with open(_fresh(os.path.join(out, META_FILE)), "wb") as f:
        f.write((META_MAGIC4 if nav4 else META_MAGIC).to_bytes(4, "little"))
        f.write(int(e_ids.size).to_bytes(2, "little"))
        f.write(n_stock_entries.to_bytes(2, "little"))
        f.write(n_leaves.to_bytes(2, "little"))
        f.write(lengths.astype(np.uint8).tobytes())
        f.write(perm.astype(np.uint8).tobytes())
        f.write(cb_raw)
        f.write(ref_scale.astype("<f2").tobytes())
        f.write(scale.astype("<f2").tobytes())
        f.write(e_ids.astype("<u4").tobytes())
        f.write(np.ascontiguousarray(e_codes, dtype=np.uint8).tobytes())
    here = os.path.dirname(os.path.abspath(__file__))
    truncate_stop_model(os.path.join(here, NARROW_STOP_FILE), _fresh(os.path.join(out, STOP_SMALL_FILE)), 16)
    log(f"meta {os.path.getsize(os.path.join(out, META_FILE))} bytes, {e_ids.size} entries")

# ----------------------------------------------------------------------
# Refinement / re-rank helpers
# ----------------------------------------------------------------------
def database_rows(reader, path, ids):
    # internal ids -> database rows (4 bytes each, read in id order)
    order = np.argsort(ids, kind="stable")
    raw = reader.read_at(path, 4, ids[order].tolist(), 4)
    rows = np.empty(ids.size, dtype=np.int64)
    rows[order] = np.frombuffer(raw, dtype="<u4")
    return rows


def final_margins(width):
    # (refine margin, rerank margin). narrow searches are limited by the walk
    # more than by the final order, so they gate harder
    if width < DEEP_WIDTH:
        return REFINE_MARGIN_NARROW, RERANK_MARGIN_NARROW
    return REFINE_MARGIN, RERANK_MARGIN


def top_indices(scores, k):
    # indices of the k largest scores (any order)
    if k >= scores.size:
        return np.arange(scores.size)
    return np.argpartition(-scores, k - 1)[:k]


def _clip_lin(x, x0, y0, slope, lo, hi):
    return float(min(hi, max(lo, y0 - slope * (x - x0))))


def adaptive_refine_margin(s10, width):
    if width < ADP2_WIDTH:
        return final_margins(width)[0]
    return _clip_lin(s10, ADP2_M_X0, ADP2_M_Y0, ADP2_M_SLOPE, ADP2_M_LO, ADP2_M_HI)


def adaptive_refine_cap(s10, width):
    # None below L=1000 (the 1.5L + margin filter is left as-is).
    if width < ADP2_WIDTH:
        return None
    return int(round(_clip_lin(s10, ADP2_C_X0, ADP2_C_Y0, ADP2_C_SLOPE, ADP2_C_LO, ADP2_C_HI)))


def adaptive_rerank_margin(s10, width):
    if width < ADP2_WIDTH:
        return final_margins(width)[1]
    return _clip_lin(s10, ADP2_R_X0, ADP2_R_Y0, ADP2_R_SLOPE, ADP2_R_LO, ADP2_R_HI)


def refine_set(scores, width, top_k):
    # the 1.5 * L best navigation scores, only those near the k-th best
    factor = REFINE_FACTOR_NARROW if width < RF_NARROW_WIDTH else REFINE_FACTOR
    keep = top_indices(scores, max(top_k, math.ceil(factor * width)))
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
def default_build_params(num_records):
    # ~600 vectors per partition leaf (32768 leaves at 20M)
    n_leaves = 2 ** int(round(math.log2(max(num_records / 600.0, 16))))
    here = os.path.dirname(os.path.abspath(__file__))
    return {
        "degree": 48,             # max neighbours per vector (R)
        "knn": 96,                # candidates per vector before pruning
        "near_leaves": 64,        # leaves searched for each vector's candidates
        "knn_chunk": 131072,      # vectors per chunk in the candidate search
        "descent_iters": 0,       # NN-descent passes (off by default)
        "descent_fanout": 16,
        "sparsify_alpha": 1.05,   # bottom1: second prune of the merged lists (None = off)
        "alpha": 1.2,             # robust prune alpha
        "keep_nearest": 0,        # always keep this many nearest candidates
        "reverse_cap": 48,        # max incoming edges looked at per vector
        "nav_m": 32,              # navigation code 32 x 4 bits = 16 bytes
        "nav_bits": 4,
        "ref_m": 32,              # refinement code, same shape
        "ref_bits": 4,
        "aniso_eta": ANISO_ETA,
        "entries": 256,           # entry points
        "partition_leaves": n_leaves,
        "partition_sample": int(min(num_records, 64 * n_leaves)),
        "partition_iters": 10,
        "partition_cache": None,  # folder with leaves_<K>.f32 + assign_<K>.i32 to reuse
        "pq_sample": int(min(num_records, 200_000)),
        "pq_iters": 25,
        "threads": 4,
        "chunk_rows": 4096,
        "seed": 2026,
        "stop_model": os.path.join(here, STOP_MODEL_FILE),
        "stop_model_narrow": os.path.join(here, NARROW_STOP_FILE),
    }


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
    ref_bytes = int(fields[6]) * int(fields[7]) // 8

    def size(name):
        return file_size(os.path.join(index_dir, name))

    try:
        checks = [
            size(ADJ_SLOTS_FILE) == num_records * ADJ_SLOT_BYTES,
            size(ID_MAP_FILE) == num_records * 4,
            size(SQ8H_FILE) == num_records * dim,
            size(SQ8RH_FILE) == num_records * dim,
            size(NAV_CODES_FILE) == num_records * nav_bytes,
            size(REF2_FILE) == num_records * 16,
            size(META_FILE) > 1000,
            size(STOP_SMALL_FILE) > 4,
        ]
    except FileNotFoundError:
        return False
    return all(checks)


def build_index(db_path, index_dir, params=None, log=print):
    """Builds the index for db_path into index_dir. Every stage leaves its
    output in <index_dir>.work with a .done file, so a crashed build picks up
    where it stopped. index_dir is only replaced at the very end."""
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
         f"alpha {p['alpha']}; codes {p['nav_m']}x{p['nav_bits']}b + {p['ref_m']}x{p['ref_bits']}b")

    run_stage("partition", stage_partition, X, p, w, note)
    run_stage("reorder", stage_reorder, X, p, w, note)
    # from here on we work on the reordered copy (internal ids)
    Xs = np.memmap(w("sorted.f32"), dtype=np.float32, mode="r", shape=(num_records, DIMENSION))
    run_stage("knn", stage_knn, Xs, p, w, note, assign_file="sorted_assign.i32",
              centroids_file="sorted_centroids.f32")
    run_stage("descent", stage_descent, Xs, p, w, note)
    run_stage("prune", stage_prune, Xs, p, w, note)
    run_stage("reverse", stage_reverse, num_records, p, w, note)
    run_stage("merge", stage_merge, Xs, p, w, note)
    run_stage("codes", stage_codes, Xs, p, w, note)
    run_stage("entries", stage_entries, Xs, p, w, note)
    run_stage("connect", stage_connect, Xs, p, w, note)
    run_stage("deep_entries", stage_deep_entries, Xs, p, w, note)

    # pack everything into <index_dir>.building, then rename it.
    # stage outputs are copied (not moved) so a crash here can still resume
    tmp = index_dir.rstrip(os.sep) + ".building"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    adj = np.memmap(w(ADJ_FILE), dtype=np.int32, mode="r", shape=(num_records, R))
    degrees, gap_lengths = write_adjacency(adj, tmp)
    del adj
    perms = np.load(w("perms.npy"))
    n_entries = int(np.load(w("entries.npy")).size)
    n_leaves = int(np.load(w("leaves.npy")))
    write_header(os.path.join(tmp, HEADER_FILE), num_records, R, p, n_entries, id_bits(num_records),
                 perms[0], perms[1], n_leaves, gap_lengths)
    for name in (NAV_CODES_FILE, REF_CODES_FILE, ENTRIES_FILE, ENTRY_GROUPS_FILE, ENTRY_LEAVES_FILE):
        if os.path.exists(w(name)):
            shutil.copyfile(w(name), os.path.join(tmp, name))
    order = np.fromfile(w("order.i32"), dtype=np.int32)
    order.astype("<u4").tofile(os.path.join(tmp, ID_MAP_FILE))
    del Xs     # int8 copies are written by repack_index (float16 scales)
    for name in (NAV_CODEBOOK_FILE, REF_CODEBOOK_FILE):
        shutil.copyfile(w(name), os.path.join(tmp, name))
    # the same entry / leaf tables cut in 4-byte and 1-byte blocks
    for g, entries_name, leaves_name in ((STAGE_GROUP, ENTRIES_Q_FILE, ENTRY_LEAVES_Q_FILE),
                                         (1, ENTRIES_B_FILE, ENTRY_LEAVES_B_FILE)):
        write_block_table(os.path.join(tmp, ENTRIES_FILE), os.path.join(tmp, entries_name), g)
        if os.path.exists(os.path.join(tmp, ENTRY_LEAVES_FILE)):
            write_block_table(os.path.join(tmp, ENTRY_LEAVES_FILE), os.path.join(tmp, leaves_name), g)
    shutil.copyfile(p["stop_model"], os.path.join(tmp, STOP_MODEL_FILE))
    shutil.copyfile(p["stop_model_narrow"], os.path.join(tmp, NARROW_STOP_FILE))
    # bottom2 layout: meta file, small entry table, 2-bit residual code,
    # int8 copies with float16 scales; then drop what queries no longer read
    Xs = np.memmap(w("sorted.f32"), dtype=np.float32, mode="r", shape=(num_records, DIMENSION))
    repack_index(Xs, tmp, tmp, n_entries=p.get("small_entries", 32), seed=p["seed"],
                 log=note, nav4=p.get("nav4", False))
    del Xs
    for name in (REF_CODES_FILE, REF_CODEBOOK_FILE, SQ8_FILE, SQ8R_FILE, SQ8_SCALE_FILE, SQ8R_SCALE_FILE,
                 ENTRIES_FILE, ENTRIES_Q_FILE, ENTRIES_B_FILE, ENTRY_GROUPS_FILE, ENTRY_LEAVES_FILE,
                 ENTRY_LEAVES_Q_FILE, ENTRY_LEAVES_B_FILE, NARROW_STOP_FILE, NAV_CODEBOOK_FILE):
        if os.path.exists(os.path.join(tmp, name)):
            os.remove(os.path.join(tmp, name))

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


def write_sq8(X, out_dir, seed, sample=1_000_000, chunk=1 << 20):
    # int8 copy: scale per dimension = max |x| over a sample / 127 (rare
    # bigger values get clipped). The residual layer uses scale / 254.
    n = X.shape[0]
    rows = np.sort(np.random.default_rng(seed).choice(n, min(n, sample), replace=False))
    scale = (np.abs(np.asarray(X[rows])).max(axis=0) / 127.0).astype(np.float32)
    scale[scale == 0] = 1.0
    fine_scale = (scale / 254.0).astype(np.float32)
    out = np.memmap(os.path.join(out_dir, SQ8_FILE), dtype=np.int8, mode="w+", shape=X.shape)
    res = np.memmap(os.path.join(out_dir, SQ8R_FILE), dtype=np.int8, mode="w+", shape=X.shape)
    for s in range(0, n, chunk):
        x = np.asarray(X[s:s + chunk])
        q8 = sq8(x, scale)
        out[s:s + chunk] = q8
        res[s:s + chunk] = sq8_residual(x, q8, scale, fine_scale)
    out.flush()
    res.flush()
    scale.tofile(os.path.join(out_dir, SQ8_SCALE_FILE))
    fine_scale.tofile(os.path.join(out_dir, SQ8R_SCALE_FILE))


def sq8(x, scale):
    return np.clip(np.rint(x / scale), -127, 127).astype(np.int8)


def sq8_residual(x, q8, scale, fine_scale):
    # what the int8 copy misses, in steps of fine_scale. If some coordinate
    # doesn't fit (the int8 copy clipped it) the row is marked with -128
    e = (x.astype(np.float64) - q8.astype(np.float64) * scale) / fine_scale
    r = np.clip(np.rint(e), -127, 127).astype(np.int8)
    r[(np.abs(e) > 127.5).any(axis=1), 0] = -128
    return r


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


# ---- build stages. each one is (X, p, w, note): data, params, work path, log ----
def stage_partition(X, p, w, note):
    # flat spherical k-means; the leaves are only used to find candidates
    n, k = X.shape[0], p["partition_leaves"]
    cache = p["partition_cache"]
    if cache and os.path.exists(os.path.join(cache, f"leaves_{k}.f32")):
        centroids = np.fromfile(os.path.join(cache, f"leaves_{k}.f32"), dtype=np.float32).reshape(k, DIMENSION)
        assign = np.fromfile(os.path.join(cache, f"assign_{k}.i32"), dtype=np.int32)
        if assign.size != n:
            raise ValueError("partition cache does not match the database")
        note(f"partition: reusing {k} leaves from {cache}")
    else:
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


def stage_descent(X, p, w, note):
    # NN-descent: merge every candidate list with the lists of its
    # descent_fanout best candidates (0 passes by default)
    n, K, f = X.shape[0], p["knn"], p["descent_fanout"]
    step = 1024
    for it in range(p["descent_iters"]):
        src = np.load(w("knn.npy"), mmap_mode="r")
        src_sim = np.load(w("knn_sim.npy"), mmap_mode="r")
        dst = np.lib.format.open_memmap(w("knn_next.npy"), mode="w+", dtype=np.int32, shape=(n, K))
        dst_sim = np.lib.format.open_memmap(w("knn_next_sim.npy"), mode="w+", dtype=np.float16, shape=(n, K))
        is_new = np.concatenate([np.zeros(K, dtype=bool), np.ones(f * f, dtype=bool)])
        t0 = time.time()

        def work(s):
            e = min(s + step, n)
            cur = np.asarray(src[s:e])
            cur_sim = np.where(cur >= 0, np.asarray(src_sim[s:e]).astype(np.float32), -np.inf)
            hop = cur[:, :f].ravel()
            cand = np.full((hop.size, f), -1, dtype=np.int32)
            ok = hop >= 0
            cand[ok] = np.asarray(src[hop[ok], :f])
            cand = cand.reshape(e - s, f * f)
            valid = (cand >= 0) & (cand != np.arange(s, e)[:, None])
            vecs = np.asarray(X[np.where(valid, cand, 0)])
            sims = np.matmul(vecs, np.asarray(X[s:e])[:, :, None])[:, :, 0]
            sims[~valid] = -np.inf
            ids = np.concatenate([cur, cand], axis=1)
            sim = np.concatenate([cur_sim, sims], axis=1)
            # sort by id to kill duplicates
            o = np.argsort(ids, axis=1, kind="stable")
            ids = np.take_along_axis(ids, o, axis=1)
            sim = np.take_along_axis(sim, o, axis=1)
            new = is_new[o]
            sim[:, 1:][ids[:, 1:] == ids[:, :-1]] = -np.inf
            top = np.argpartition(-sim, K - 1, axis=1)[:, :K]
            by_sim = np.argsort(-np.take_along_axis(sim, top, axis=1), axis=1, kind="stable")
            top = np.take_along_axis(top, by_sim, axis=1)
            out_sim = np.take_along_axis(sim, top, axis=1)
            out = np.take_along_axis(ids, top, axis=1)
            found = np.isfinite(out_sim)
            out[~found] = -1
            out_sim[~found] = -1
            dst[s:e] = out
            dst_sim[s:e] = out_sim
            return int((np.take_along_axis(new, top, axis=1) & found).sum())

        replaced = 0
        with ThreadPoolExecutor(p["threads"]) as ex:
            for i, r in enumerate(ex.map(work, range(0, n, step))):
                replaced += r
                if i % 2000 == 0:
                    note(f"descent {it + 1}: {min((i + 1) * step, n):,}/{n:,} ({time.time() - t0:.0f}s)")
        dst.flush()
        dst_sim.flush()
        del src, src_sim, dst, dst_sim
        os.replace(w("knn_next.npy"), w("knn.npy"))
        os.replace(w("knn_next_sim.npy"), w("knn_sim.npy"))
        note(f"descent {it + 1}: {replaced / (n * K):.1%} of candidate slots improved ({time.time() - t0:.0f}s)")


def robust_prune(X, nodes, cand, cand_sim, R, alpha, keep_nearest=0):
    """DiskANN robust prune for a batch of nodes. cand rows are sorted best
    first, -1 = padding. A candidate is kept only if no kept neighbour is
    closer to it by the factor alpha (the keep_nearest best are always kept)."""
    valid = (cand >= 0) & (cand != nodes[:, None])
    Vc = np.asarray(X[np.where(valid, cand, 0)])
    d_pc = np.sqrt(np.maximum(2.0 - 2.0 * cand_sim.astype(np.float32), 0.0))     # node -> candidate
    d_cc = np.sqrt(np.maximum(2.0 - 2.0 * np.matmul(Vc, Vc.transpose(0, 2, 1)), 0.0))  # candidate pairs
    alive = valid.copy()
    forced = valid & (np.cumsum(valid, axis=1) <= keep_nearest)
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
        pick_from = np.where(forced[sel].any(axis=1)[:, None], forced[sel], alive[sel])
        j = np.argmax(pick_from, axis=1)          # best candidate still alive
        kept[sel, nk[sel]] = cand[sel, j]
        kept_sim[sel, nk[sel]] = cand_sim[sel, j]
        nk[sel] += 1
        other = cand[sel] != cand[sel, j][:, None]
        alive[sel] &= other
        forced[sel] &= other
        # the 1e-3: float16 sims put near duplicates at distance 0
        alive[sel] &= ~(alpha * d_cc[sel, j, :] <= d_pc[sel, :] + 1e-3) | forced[sel]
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
                                              np.asarray(knn_sim[s:e]), R, p["alpha"], p["keep_nearest"])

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
    kept, kept_sim = robust_prune(X, nodes, cand, sim.astype(np.float16), p["degree"], p["alpha"],
                                  p["keep_nearest"])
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
    # PQ codebooks for the navigation code and for the residual (refinement)
    # code, trained on a sample. Returns them already rounded the way they
    # are stored, so the codes are picked against what queries will see.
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
    ref_cb = train_pq(residual[:, perm_ref], p["ref_m"], 1 << p["ref_bits"], p["pq_iters"], rng)
    ref_cb = quantize_codebook(ref_cb)
    return perm_nav, nav_cb, perm_ref, ref_cb


def encode_block(x, perm_nav, nav_cb, perm_ref, ref_cb, p):
    # navigation + refinement codes of normalized rows x
    eta = p["aniso_eta"]
    nav = aniso_encode(x[:, perm_nav], x[:, perm_nav], nav_cb, p["nav_bits"], eta)
    r = x - pq_reconstruct(nav_cb, p["nav_bits"], perm_nav, nav)
    ref = aniso_encode(r[:, perm_ref], x[:, perm_ref], ref_cb, p["ref_bits"], eta)
    return nav, ref


def save_codebooks(w, perm_nav, nav_cb, perm_ref, ref_cb):
    with open(w(NAV_CODEBOOK_FILE), "wb") as f:
        f.write(encode_codebook(nav_cb))
    with open(w(REF_CODEBOOK_FILE), "wb") as f:
        f.write(encode_codebook(ref_cb))
    np.save(w("perms.npy"), np.stack([perm_nav, perm_ref]).astype(np.int64))


def stage_codes(X, p, w, note):
    n = X.shape[0]
    perm_nav, nav_cb, perm_ref, ref_cb = train_codebooks(X, p)
    nav_bytes = p["nav_m"] * p["nav_bits"] // 8
    ref_bytes = p["ref_m"] * p["ref_bits"] // 8
    nav = np.memmap(w(NAV_CODES_FILE), dtype=np.uint8, mode="w+", shape=(n, nav_bytes))
    ref = np.memmap(w(REF_CODES_FILE), dtype=np.uint8, mode="w+", shape=(n, ref_bytes))
    for s in range(0, n, 262144):
        x = normalize_rows(np.asarray(X[s:s + 262144]))
        nav[s:s + x.shape[0]], ref[s:s + x.shape[0]] = encode_block(x, perm_nav, nav_cb, perm_ref, ref_cb, p)
    nav.flush()
    ref.flush()
    save_codebooks(w, perm_nav, nav_cb, perm_ref, ref_cb)


def stage_entries(X, p, w, note):
    # entry points from the partition (see hierarchical_entries)
    n = X.shape[0]
    centroids = np.fromfile(w("sorted_centroids.f32"), dtype=np.float32).reshape(-1, DIMENSION)
    assign = np.fromfile(w("sorted_assign.i32"), dtype=np.int32)
    medoids = leaf_medoids(X, centroids, assign)
    sizes = np.bincount(assign, minlength=centroids.shape[0])
    entries, group = hierarchical_entries(X, centroids, sizes, medoids, p["entries"], p["seed"] + 2)
    np.save(w("medoids.npy"), medoids)
    np.save(w("leaf_group.npy"), group)
    np.save(w("entries.npy"), entries)
    nav_bytes = p["nav_m"] * p["nav_bits"] // 8
    nav = np.memmap(w(NAV_CODES_FILE), dtype=np.uint8, mode="r", shape=(n, nav_bytes))
    write_entries(entries, nav, w(ENTRIES_FILE))
    note(f"entries: {entries.size} super-cluster medoids over {int((medoids >= 0).sum()):,} leaves")


def stage_deep_entries(Xs, p, w, note):
    # the leaf medoid table under the entries
    n = Xs.shape[0]
    entries = np.load(w("entries.npy"))
    nav_bytes = p["nav_m"] * p["nav_bits"] // 8
    nav = np.memmap(w(NAV_CODES_FILE), dtype=np.uint8, mode="r", shape=(n, nav_bytes))
    count = write_leaf_table(np.load(w("medoids.npy")), np.load(w("leaf_group.npy")), entries.size, nav,
                             w(ENTRY_GROUPS_FILE), w(ENTRY_LEAVES_FILE))
    np.save(w("leaves.npy"), np.int64(count))
    note(f"deep entries: {count:,} leaf medoids under {entries.size} entries")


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
    closest to the mean direction. Returns the entries and for every leaf
    the index of its entry (-1 for empty leaves)."""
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
    first = by_label[np.r_[True, label[by_label][1:] != label[by_label][:-1]]]
    present = label[first]                 # super-clusters that have members
    entries = ids[first].astype(np.int64)
    mean = (unit * weight[:, None]).sum(axis=0, keepdims=True).astype(np.float32)
    mean = normalize_rows(mean)[0]
    c_root = int(np.argmax(vec[first] @ mean))
    # root first, the others keep their order
    perm = np.r_[c_root, np.delete(np.arange(present.size), c_root)]
    entries = entries[perm]
    slot = np.full(centres.shape[0], -1, dtype=np.int64)
    slot[present[perm]] = np.arange(present.size)
    group = np.full(medoids.size, -1, dtype=np.int64)
    group[leaves] = slot[label]
    return entries.astype(np.int32), group


def write_code_table(path, ids, codes):
    # ids, then the first halves of the codes, then the second halves
    half = codes.shape[1] // 2
    with open(path, "wb") as f:
        f.write(np.asarray(ids, dtype="<u4").tobytes())
        f.write(np.ascontiguousarray(codes[:, :half]).tobytes())
        f.write(np.ascontiguousarray(codes[:, half:]).tobytes())


def write_entries(entries, nav_codes, path):
    codes = np.asarray(nav_codes[np.asarray(entries, dtype=np.int64)])
    write_code_table(path, entries, codes)


def write_leaf_table(medoids, group, n_entries, nav_codes, groups_path, leaves_path):
    # leaf medoids grouped by entry, plus where each group starts
    leaves = np.flatnonzero(medoids >= 0)
    g = group[leaves]
    order = np.argsort(g, kind="stable")
    ids = medoids[leaves][order]
    starts = np.zeros(n_entries + 1, dtype="<u4")
    starts[1:] = np.cumsum(np.bincount(g, minlength=n_entries))
    starts.tofile(groups_path)
    write_code_table(leaves_path, ids, np.asarray(nav_codes[ids]))
    return int(ids.size)


def write_block_table(src, dst, g):
    # same table but the codes cut in blocks of g bytes (block k = bytes
    # g*k .. g*k+g-1 of every code), so a query can read one block of all rows
    raw = np.fromfile(src, dtype=np.uint8)
    count = raw.size // (ID_BYTES + 16)
    first = raw[count * ID_BYTES:count * (ID_BYTES + 8)].reshape(count, 8)
    second = raw[count * (ID_BYTES + 8):].reshape(count, 8)
    codes = np.concatenate([first, second], axis=1)
    with open(dst, "wb") as f:
        f.write(raw[:count * ID_BYTES].tobytes())
        for k in range(16 // g):
            f.write(np.ascontiguousarray(codes[:, g * k:g * k + g]).tobytes())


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
C = 100                     # exchange rate between computation and bytes
FLOAT32_VECTOR_BYTES = 256  # 64 * 4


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
