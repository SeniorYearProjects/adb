"""
Constants of the index: file names, file layouts and the tuned query and
build settings. Nothing here reads a file.
"""

import os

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
# The widest searches refine more candidates: from L = WIDE_REFINE_FROM the
# cap and the margin above are multiplied by these. A true neighbour the
# walk has scored is then rarely left out of the refinement.
WIDE_REFINE_FROM = 22000
WIDE_REFINE_CAP = 3.0
WIDE_REFINE_MARGIN = 1.5

# Time budget of one query (the limit is 3 s): the walk stops at 2.0 s, the
# refinement and rerank are cut short after 2.3 s.
WALK_SECONDS = 2.0
FINISH_SECONDS = 2.3
# The walk also ends once the query's cost reaches this. Query time follows
# its cost, so this bounds the time the same way on any CPU and the clock
# deadline above is only a safety net.
WALK_COST_CAP = 1_500_000

# ---- build only (work folder files and the navigation code fit) ----
ADJ_FILE = "adj.i32"                      # plain padded neighbour lists (work folder only)
NAV_CODEBOOK_FILE = "nav_codebook.i8"     # stored navigation codebook (work folder only)
ANISO_ETA = 8.0                           # extra weight of PQ error along the vector direction

# The repo folder: where vec_db.py, the stop models and index/ (Git LFS) are.
REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
