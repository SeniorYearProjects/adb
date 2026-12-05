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

The code is split into the vecsearch package (next to this file):

    vecsearch/config.py        constants: file names, layouts, tuned settings
    vecsearch/storage.py       finding the index, DiskReader (counts bytes read)
    vecsearch/codes.py         codebook, scoring tables, neighbour list decoding
    vecsearch/search.py        steps 1-4 of a query (meta, walk, refine, rerank)
    vecsearch/build.py         build_index and its stages
    vecsearch/index_files.py   writing the index files
    vecsearch/quantization.py  k-means / PQ helpers for the build

Every name of those modules is also available as vec_db.<name>, so
`import vec_db as V; V.build_index(...)` keeps working.
"""

import os
import time
from typing import Annotated, List, Tuple

import numpy as np

from vecsearch.config import (C, DIMENSION, FINE_SLACK, FINISH_SECONDS, FLOAT32_VECTOR_BYTES, HEADER_FILE,
                              ID_MAP_FILE, INT8_FILE, INT8_MARGIN, INT8_RESIDUAL_FILE, LATE_REFINE, RESIDUAL_BYTES,
                              RESIDUAL_FILE, ROW_BYTES, WALK_SECONDS)
from vecsearch.storage import DiskReader, index_candidates, index_is_complete
from vecsearch.codes import adc_scores
from vecsearch.search import (adaptive_rerank_margin, boundary_split, database_rows, exact_scores, fine_scores,
                              graph_walk, int8_scores, read_meta, refine_set, residual_lut, top_indices)
from vecsearch.build import build_index

# Re-export every module-level name of the package, so tools that use
# vec_db.<name> (build_index, knn_for_rows, PART_SUFFIX, ...) keep working.
from vecsearch.config import *        # noqa: E402,F401,F403
from vecsearch.storage import *       # noqa: E402,F401,F403
from vecsearch.codes import *         # noqa: E402,F401,F403
from vecsearch.search import *        # noqa: E402,F401,F403
from vecsearch.quantization import *  # noqa: E402,F401,F403
from vecsearch.index_files import *   # noqa: E402,F401,F403
from vecsearch.build import *         # noqa: E402,F401,F403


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
# Cost and recall helpers (use them to check your own numbers)
# ----------------------------------------------------------------------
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
