# ADB project - semantic search

Top-10 cosine search over 20M vectors (64-d float32). The index is a graph
stored on disk. The knob is the search width `L`.

## 1. Setup

```bash
git lfs install            # once per machine, before cloning
git clone <repo link>
cd adb
python3 -m venv .venv
source .venv/bin/activate
pip install numpy scipy threadpoolctl
```

Searching needs only numpy (Linux, macOS or Windows).

## 2. The index

The index (5.84 GB) is **in this repo**, in `index/`, stored with Git LFS.
Nothing has to be downloaded, moved or joined: the code finds `index/` next
to `vec_db.py` by itself, wherever the database file is.

`adj_slots.bin` (2.56 GB) is over the 2 GB Git LFS file limit, so it is stored as
`adj_slots.bin.part000` and `adj_slots.bin.part001` (1.28 GB each). The code reads the two
parts as one file (same bytes, same counters). Every other file is at most 1.28 GB
and is stored whole. Files: `header.bin`, `meta.bin`, `id_map.u32`, `nav_codes.u8`,
`ref_sq2.u8`, `sq8h.i8`, `sq8rh.i8`, `stop_model.bin`, `stop_narrow_small.bin`.

If the clone was made without Git LFS, `index/` only holds small pointer
files. Fix it with:

```bash
git lfs install
git lfs pull
```

Check: `cd index && sha256sum -c SHA256SUMS`.

The database we used is the course generator output:
`sha256 0112f0ac8292ae7bea224ea7a46c928fcdc59beecb0056eb96d1c8d8e372e3df`.

The Google Drive copy of the previous submission's index is NOT this index; use the
one in this repo.

## 3. Run

```python
import numpy as np
from vec_db import VecDB

db = VecDB(database_file_path="data/OpenSubtitles_en_20M_emb_64.dat", new_db=False)
results, bytes_read, dist_bytes = db.retrieve(queries, width, top_k=10)
```

`new_db=True` (the default) also works: it finds the index in `index/` and
does not build it again. The index is only built when no complete index for
this database is found.

**The 7 knob values (L):**
`136, 216, 360, 1000, 2400, 9000, 22000`

They are not one width per target: for each target (0.75 to 0.99) the evaluator takes the
cheapest of the 7 runs that reaches it. `136` covers 0.75 and 0.80. `9000` covers 0.98 when
`2400` falls short and 0.99 on most query sets; `22000` is there for the sets where `9000`
misses 0.99.

They are not hard-coded in the search: `retrieve(queries, width)` uses whatever width
the evaluator passes. `tools/evaluate.py` and `tools/check_split.py` use the list above
(`WIDTHS`).

Keep `stop_model.bin` and `stop_model_narrow.bin` next to `vec_db.py` (they are
in the repo; the build copies them into the index, queries read the copies in `index/`).

## 4. Our results

500 queries per set, 60 query sets: q1234, q5, q777, seven random seeds and 50 more sets
(seeds 1001 to 1030 and 2001 to 2020) made the same way as the course's query generator,
with exact top-10 ground truth. AWS c7i.48xlarge, warm OS cache, one process per query set
(60 at a time, one core each) running the 7 widths in a row (`tools/evaluate.py`). Recall is
per query set; the cost column is for q1234.

| L | recall@10 (q1234) | min recall (60 sets) | mean recall (60 sets) | cost / query (q1234) | slowest query (60 sets) | peak memory (60 sets) |
|---:|---:|---:|---:|---:|---:|---:|
| 136 | 0.8196 | 0.7868 | 0.8155 | 33,483 | 0.04 s | 38 MB |
| 216 | 0.8812 | 0.8394 | 0.8678 | 42,028 | 0.05 s | 40 MB |
| 360 | 0.9208 | 0.8824 | 0.9109 | 58,023 | 0.08 s | 40 MB |
| 1000 | 0.9610 | 0.9484 | 0.9605 | 97,040 | 0.15 s | 43 MB |
| 2400 | 0.9854 | 0.9778 | 0.9840 | 166,449 | 0.35 s | 47 MB |
| 9000 | 0.9960 | 0.9878 | 0.9930 | 311,477 | 0.68 s | 60 MB |
| 22000 | 0.9976 | 0.9952 | 0.9971 | 560,079 | 0.67 s | 69 MB |

**Score on q1234: 48.77.** Over the 60 query sets the score is 48.61 to 50.42 (mean 48.95).
Every recall target (0.75 to 0.99) is reached on every one of the 60 sets by one of the 7 widths.

- **Widths are picked for other query sets too:** the 6 lower widths give the lowest mean score over the 40 sets used for tuning (all but seeds 2001 to 2020), counting a set that misses a target at one width at the next width that reaches it (as the evaluator does). The last width is picked for safety: at `22000` the lowest recall over the 60 sets is 0.9952 and the mean is 7.7 standard deviations above 0.99. From `22000` the search also refines more candidates (3 times the cap, 1.5 times the margin), so a neighbour the walk has scored is rarely dropped before the rerank.
- **479 more query sets:** made with the course's generator, 299 with other seeds and 180 from other parts of the text file. Every target is reached on all of them: score 47.04 to 50.61 (mean 48.97), lowest recall at `22000` 0.9908. With the earlier settings (cost limit 1,000,000, no wider refinement at `22000`) 5 of them stopped at 0.9886 to 0.9898 and missed 0.99.
- **Time limit:** a query's graph walk stops when its cost (bytes read + distance work, the evaluator's formula) reaches 1,500,000 (`WALK_COST_CAP`). Time follows cost closely, so this caps the time of the hardest queries on any CPU. The slowest query we saw at the final widths was 0.70 s (0.68 s on the 60 sets). As a safety net the walk also stops at 2.0 s and the query returns its best answer. Simulating a CPU 5x slower than c7i (time limits divided by 5), some `9000` and `22000` queries reach that stop: mean score 48.96 over the 60 sets, slowest query about 2.1 s, no target missed.
- **No caching:** every query reads what it needs from disk. Nothing is kept on `self` besides the paths.
- **Built from scratch:** this index was built from the database by the code in this repo (`tools/build_index.py`, which runs the build stages of `vec_db.py` in parallel on up to 64 cores) on AWS c7i.48xlarge in 33 minutes. Builds on two separate c7i.48xlarge machines gave byte-identical files.

## Files

- `vec_db.py` - the `VecDB` class (the project interface), cost and recall helpers
- `vecsearch/` - the index code used by `VecDB`:
  - `config.py` - constants: file names, file layouts, tuned settings
  - `storage.py` - finding the index, `DiskReader` (counts every byte read)
  - `codes.py` - navigation codebook, scoring tables, neighbour list decoding
  - `search.py` - the query steps: meta file, graph walk, learned stop, refine, rerank helpers
  - `build.py` - `build_index` and its stages
  - `index_files.py` - writing the index files
  - `quantization.py` - k-means / PQ helpers for the build
- `stop_model.bin`, `stop_model_narrow.bin` - learned stop rules used by the search
- `index/` - the built index for the 20M database (Git LFS)
- `tools/` - faster build scripts, `split_index.py`, `check_split.py`, `evaluate.py` (optional)
- `experiments/` - `stopping.py` and `calibrate.py`, the scripts that trained the stop models (scikit-learn boosted trees fitted on traced walks). Kept as a record: they were written for an earlier `vec_db.py` and do not run against this one.
- `adb_project_generate_dataset.py`, `Project Document.*` - from the course
