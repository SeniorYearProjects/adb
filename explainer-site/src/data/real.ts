// Every number on the page that describes the real system comes from here.
// Sources: code-video/repo/README.md, adb-measurements.md, vecsearch/config.py,
// and the stop models exported from the repo (stopModel.json).

import stopModelJson from "./stopModel.json";

export const DB = {
  vectors: 20_000_000,
  dim: 64,
  bytesPerVector: 256,
  dbBytes: 5_120_000_000,
  source: "OpenSubtitles_en_20M_emb_64.dat",
};

export const COST = {
  C: 100,
  fullVectorBytes: 256,
  formula: "bytes_read + 100 × dist_bytes / 256",
};

export const BRUTE_FORCE = {
  bytesRead: 5_120_000_000,
  distBytes: 5_120_000_000,
  cost: 7_120_000_000,
  score: 98.52,
};

export const TARGETS = [0.75, 0.8, 0.85, 0.9, 0.95, 0.98, 0.99];

// Final version, README "Our results" (q1234 recall + cost, 60 query sets for the rest).
export const RESULTS = [
  { L: 136, recall: 0.8196, minRecall: 0.7868, meanRecall: 0.8155, cost: 33_483, peakMB: 38 },
  { L: 216, recall: 0.8812, minRecall: 0.8394, meanRecall: 0.8678, cost: 42_028, peakMB: 40 },
  { L: 360, recall: 0.9208, minRecall: 0.8824, meanRecall: 0.9109, cost: 58_023, peakMB: 40 },
  { L: 1000, recall: 0.961, minRecall: 0.9484, meanRecall: 0.9605, cost: 97_040, peakMB: 43 },
  { L: 2400, recall: 0.9854, minRecall: 0.9778, meanRecall: 0.984, cost: 166_449, peakMB: 47 },
  { L: 9000, recall: 0.996, minRecall: 0.9878, meanRecall: 0.993, cost: 311_477, peakMB: 60 },
  { L: 22000, recall: 0.9976, minRecall: 0.9952, meanRecall: 0.9971, cost: 560_079, peakMB: 69 },
];

export const SCORE = { q1234: 48.77, min60: 48.61, max60: 50.42, mean60: 48.95, sets: 60, queriesPerSet: 500 };

export const LIMITS = {
  memoryMB: 200,
  seconds: 3,
  walkCostCap: 1_500_000,
};

export const BUILD = {
  indexBytes: 5_840_005_679,
  leaves: 32_768,
  perLeaf: 600,
  partitionSample: 2_097_152,
  partitionIters: 10,
  candidates: 96,
  nearLeaves: 64,
  degree: 48,
  avgDegree: 17,
  alpha: 1.2,
  sparsifyAlpha: 1.05,
  reverseCap: 48,
  pqSample: 200_000,
  pqIters: 25,
  entries: 256,
  smallEntries: 32,
  seedEntries: 8,
  unreachableBefore: 3203,
};

export const STAGES = [
  { id: "partition", n: 1, title: "Partition", short: "k-means into 32,768 leaves" },
  { id: "reorder", n: 2, title: "Reorder", short: "renumber so neighbours get close IDs" },
  { id: "knn", n: 3, title: "Candidates", short: "96 candidates from 64 nearest leaves" },
  { id: "prune", n: 4, title: "Prune", short: "robust prune, α = 1.2, ≤ 48 links" },
  { id: "reverse", n: 5, title: "Reverse", short: "every link also in the other direction" },
  { id: "merge", n: 6, title: "Merge", short: "forward + reverse, pruned again, then α = 1.05" },
  { id: "codes", n: 7, title: "Codes", short: "16-byte navigation code per vector" },
  { id: "entries", n: 8, title: "Entry points", short: "256 super-cluster medoids, root first" },
  { id: "connect", n: 9, title: "Connect", short: "make every vector reachable from the root" },
];

// What the index stores per vector: 292 bytes.
export const PER_VECTOR = [
  { file: "adj_slots.bin", bytes: 128, label: "neighbour list", color: "blue" },
  { file: "nav_codes.u8", bytes: 16, label: "navigation code", color: "teal" },
  { file: "ref_sq2.u8", bytes: 16, label: "residual code", color: "violet" },
  { file: "sq8h.i8", bytes: 64, label: "int8 copy", color: "ochre" },
  { file: "sq8rh.i8", bytes: 64, label: "int8 residual", color: "amber" },
  { file: "id_map.u32", bytes: 4, label: "row number", color: "green" },
] as const;

export type IndexFile = {
  name: string;
  bytes: number;
  what: string;
  writer: string;
  why: string;
  when: string;
};

export const FILES: IndexFile[] = [
  {
    name: "adj_slots.bin",
    bytes: 2_560_000_000,
    what: "Every vector's neighbour list, packed as gaps with prefix labels. One 128-byte slot per vector; byte 0 says how many bytes the list uses.",
    writer: "write_adjacency",
    why: "A plain list of 48 IDs is 192 bytes. Packed, every list fits in 128 and the average uses 36.",
    when: "Step 2, the graph walk: every vector the search expands.",
  },
  {
    name: "sq8h.i8",
    bytes: 1_280_000_000,
    what: "Every vector again with one byte per dimension: round(value / scale).",
    writer: "write_query_files",
    why: "Four times smaller than float32 and good enough to settle most close calls.",
    when: "Step 4, rerank: candidates near the top-10 cutoff.",
  },
  {
    name: "sq8rh.i8",
    bytes: 1_280_000_000,
    what: "What the int8 copy missed, in steps of scale / 254. A −128 in byte 0 means no error guarantee.",
    writer: "write_query_files",
    why: "Int8 plus this layer pins every value inside a known tiny error, so more candidates are decided for sure.",
    when: "Step 4, rerank: candidates still unclear after the int8 copy.",
  },
  {
    name: "nav_codes.u8",
    bytes: 320_000_000,
    what: "The navigation code of every vector: 32 pairs of dimensions × 4 bits = 16 bytes.",
    writer: "stage_codes (copied in by build_index)",
    why: "A 16-byte rough copy is enough to steer the walk; a float32 row would be 256 bytes.",
    when: "Step 2, the graph walk: every neighbour it scores.",
  },
  {
    name: "ref_sq2.u8",
    bytes: 320_000_000,
    what: "The residual code: what the navigation code got wrong, 2 bits per dimension.",
    writer: "write_query_files",
    why: "A much sharper score for 16 more bytes per candidate.",
    when: "Step 3, refine: the best candidates after the walk.",
  },
  {
    name: "id_map.u32",
    bytes: 80_000_000,
    what: "id_map[i] = the database row of index ID i.",
    writer: "build_index (from order.i32)",
    why: "The build renumbered every vector so neighbours get close IDs; answers must use the original rows.",
    when: "Step 4: the final candidates' IDs are turned back into rows.",
  },
  {
    name: "stop_model.bin",
    bytes: 2_150,
    what: "64 small decision trees (3 questions each) that decide when a wide search can stop.",
    writer: "trained ahead of time; build_index copies it",
    why: "Stops the walk once more steps will not change the answer.",
    when: "Step 2, searches with L ≥ 640.",
  },
  {
    name: "meta.bin",
    bytes: 2_084,
    what: "Everything a query needs up front: gap code lengths, dimension order, codebook, scales, 32 entry points with their codes.",
    writer: "write_query_files",
    why: "One small read instead of many.",
    when: "Step 1 of every query.",
  },
  {
    name: "stop_narrow_small.bin",
    bytes: 368,
    what: "The first 16 trees of the narrow stop model (the full one is 64 trees, 1,256 bytes).",
    writer: "truncate_stop_model",
    why: "Every byte a query reads is paid for; narrow searches are short, so the model is cut down.",
    when: "Step 2, searches with 64 ≤ L < 640.",
  },
  {
    name: "header.bin",
    bytes: 198,
    what: "11 numbers (magic, vector count, dimension, degree, code sizes …), two dimension orders and the 26 gap code lengths.",
    writer: "write_header",
    why: "Lets the program check that a folder holds a complete index for this database.",
    when: "When the index is located (index_is_complete). Queries never read it.",
  },
];

export const META_LAYOUT = [
  { label: "magic", bytes: 4, note: "0x32424D54, checks it is the right file" },
  { label: "entry count", bytes: 2, note: "32 entry points" },
  { label: "build counts", bytes: 4, note: "256 entries, 32,768 leaves (not used by queries)" },
  { label: "gap code lengths", bytes: 26, note: "one byte per gap class: label length in bits" },
  { label: "dimension order", bytes: 64, note: "perm_nav: which two dimensions form each pair" },
  { label: "navigation codebook", bytes: 1088, note: "32 pairs × 16 centroids × 2 int8 + 32 float16 scales" },
  { label: "residual scale", bytes: 128, note: "64 float16: typical error of the navigation code per dimension" },
  { label: "int8 scale", bytes: 128, note: "64 float16: step size of the int8 copy per dimension" },
  { label: "entry IDs", bytes: 128, note: "32 × uint32" },
  { label: "entry codes", bytes: 512, note: "32 × 16-byte navigation codes" },
];

export const WIDTHS = [136, 216, 360, 1000, 2400, 9000, 22000];

// Bytes read per file per query, mean over 60 sets × 500 queries (adb-measurements.md).
// 9000 and 22000 were measured before the final widening of the refine step
// (README: cost 311,477 and 560,079 on q1234 with the final settings).
export const BYTES_PER_FILE: Record<number, Record<string, number>> = {
  136: { "nav_codes.u8": 13644, "adj_slots.bin": 4090, "ref_sq2.u8": 2546, "sq8h.i8": 1675, "sq8rh.i8": 797, "meta.bin": 2084, "stop model": 368, "id_map.u32": 117, "database .dat": 68 },
  216: { "nav_codes.u8": 17938, "adj_slots.bin": 5393, "ref_sq2.u8": 3468, "sq8h.i8": 1760, "sq8rh.i8": 816, "meta.bin": 2084, "stop model": 368, "id_map.u32": 123, "database .dat": 68 },
  360: { "nav_codes.u8": 26071, "adj_slots.bin": 8198, "ref_sq2.u8": 4891, "sq8h.i8": 1835, "sq8rh.i8": 832, "meta.bin": 2084, "stop model": 368, "id_map.u32": 128, "database .dat": 71 },
  1000: { "nav_codes.u8": 45520, "adj_slots.bin": 13972, "ref_sq2.u8": 7082, "sq8h.i8": 4578, "sq8rh.i8": 913, "meta.bin": 2084, "stop model": 2150, "id_map.u32": 292, "database .dat": 71 },
  2400: { "nav_codes.u8": 87115, "adj_slots.bin": 27637, "ref_sq2.u8": 8432, "sq8h.i8": 4728, "sq8rh.i8": 913, "meta.bin": 2084, "stop model": 2150, "id_map.u32": 301, "database .dat": 72 },
  9000: { "nav_codes.u8": 179945, "adj_slots.bin": 43051, "ref_sq2.u8": 9341, "sq8h.i8": 4799, "sq8rh.i8": 912, "meta.bin": 2084, "stop model": 2150, "id_map.u32": 306, "database .dat": 72 },
  22000: { "nav_codes.u8": 271675, "adj_slots.bin": 62134, "ref_sq2.u8": 9692, "sq8h.i8": 4799, "sq8rh.i8": 912, "meta.bin": 2084, "stop model": 2150, "id_map.u32": 306, "database .dat": 72 },
};

// Distance bytes per step per query (same run).
export const DIST_PER_STEP: Record<number, Record<string, number>> = {
  136: { "entry points + tables": 1856, "walk: navigation codes": 13644, "refine: residual codes": 2546, "rerank: int8": 1675, "rerank: int8 residual": 797, "rerank: float32 rows": 68 },
  216: { "entry points + tables": 1856, "walk: navigation codes": 17938, "refine: residual codes": 3468, "rerank: int8": 1760, "rerank: int8 residual": 816, "rerank: float32 rows": 68 },
  360: { "entry points + tables": 1856, "walk: navigation codes": 26071, "refine: residual codes": 4891, "rerank: int8": 1835, "rerank: int8 residual": 832, "rerank: float32 rows": 71 },
  1000: { "entry points + tables": 1856, "walk: navigation codes": 45520, "refine: residual codes": 7082, "rerank: int8": 4578, "rerank: int8 residual": 913, "rerank: float32 rows": 71 },
  2400: { "entry points + tables": 1856, "walk: navigation codes": 87115, "refine: residual codes": 8432, "rerank: int8": 4728, "rerank: int8 residual": 913, "rerank: float32 rows": 72 },
  9000: { "entry points + tables": 1856, "walk: navigation codes": 179945, "refine: residual codes": 9341, "rerank: int8": 4799, "rerank: int8 residual": 912, "rerank: float32 rows": 72 },
  22000: { "entry points + tables": 1856, "walk: navigation codes": 271675, "refine: residual codes": 9692, "rerank: int8": 4799, "rerank: int8 residual": 912, "rerank: float32 rows": 72 },
};

export const PER_QUERY: Record<number, { bytesRead: number; distBytes: number; cost: number }> = {
  136: { bytesRead: 25389, distBytes: 20586, cost: 33431 },
  216: { bytesRead: 32019, distBytes: 25907, cost: 42139 },
  360: { bytesRead: 44478, distBytes: 35556, cost: 58367 },
  1000: { bytesRead: 76662, distBytes: 60020, cost: 100107 },
  2400: { bytesRead: 133433, distBytes: 103116, cost: 173712 },
  9000: { bytesRead: 242660, distBytes: 196926, cost: 319584 },
  22000: { bytesRead: 353824, distBytes: 289007, cost: 466718 },
};

// The graph walk per query (separate run, same 30,000 queries).
export const WALK_STATS: Record<number, { expanded: number; scored: number; whole: number; codeBytesPerScored: number; bytesPerList: number }> = {
  136: { expanded: 112.7, scored: 1439.6, whole: 558.7, codeBytesPerScored: 9.48, bytesPerList: 36.3 },
  216: { expanded: 149.3, scored: 1850.8, whole: 741.2, codeBytesPerScored: 9.69, bytesPerList: 36.1 },
  360: { expanded: 228.6, scored: 2706.1, whole: 1063.7, codeBytesPerScored: 9.63, bytesPerList: 35.9 },
  1000: { expanded: 375.1, scored: 4451.8, whole: 1900.7, codeBytesPerScored: 10.23, bytesPerList: 37.2 },
  2400: { expanded: 722.9, scored: 8371.7, whole: 3592.7, codeBytesPerScored: 10.41, bytesPerList: 38.2 },
  9000: { expanded: 1132.5, scored: 12574.0, whole: 9336.5, codeBytesPerScored: 14.31, bytesPerList: 38.0 },
  22000: { expanded: 1654.6, scored: 17362.3, whole: 16136.3, codeBytesPerScored: 15.65, bytesPerList: 37.6 },
};

// Vectors re-scored after the walk, per query.
export const RERANK_STATS: Record<number, { refine: number; int8: number; residual: number; float32: number }> = {
  136: { refine: 159.1, int8: 26.2, residual: 12.5, float32: 0.27 },
  216: { refine: 216.8, int8: 27.5, residual: 12.8, float32: 0.27 },
  360: { refine: 305.7, int8: 28.7, residual: 13.0, float32: 0.28 },
  1000: { refine: 442.6, int8: 71.5, residual: 14.3, float32: 0.28 },
  2400: { refine: 527.0, int8: 73.9, residual: 14.3, float32: 0.28 },
  9000: { refine: 583.8, int8: 75.0, residual: 14.3, float32: 0.28 },
  22000: { refine: 605.8, int8: 75.0, residual: 14.2, float32: 0.28 },
};

export const ADJ = { avgListBytes: 36.28, usedMB: 725.6, longest: 117, slotBytes: 128 };

// Seed list for the gap-coding figure: a real 48-neighbour list we encoded with the real code.
export const GAP_EXAMPLE = {
  node: 1_000_000,
  gapsUp: [1, 1, 2, 1, 3, 2, 5, 4, 8, 6, 12, 20, 9, 35, 60, 15, 110, 250, 40, 700, 1500, 3000, 9000, 40000, 300000, 2000000],
  gapsDown: [1, 2, 1, 4, 3, 7, 2, 10, 16, 5, 30, 25, 70, 120, 45, 200, 400, 650, 1800, 7000, 60000, 400000],
  // label lengths returned by gap_code_lengths for the example counts below
  lengths: [0, 2, 2, 2, 3, 4, 5, 6, 8, 8, 9, 10, 12, 12, 12, 12, 12, 12, 12, 12, 11, 11, 11, 11, 11, 11],
  exampleCounts: [0, 50000, 40000, 30000, 20000, 10000, 5000, 2000, 1000, 500, 200, 100, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  totalBits: 541,
  bytes: 68,
};

export const STOP_INPUTS = [
  { key: "logStep", label: "steps taken", tf: "log(1 + step)" },
  { key: "logScored", label: "vectors scored", tf: "log(1 + scored)" },
  { key: "s1", label: "best score so far", tf: "s1" },
  { key: "s10", label: "10th best score", tf: "s10" },
  { key: "s1_s10", label: "best minus 10th", tf: "s1 − s10" },
  { key: "s10_s100", label: "10th minus 100th", tf: "s10 − s100" },
  { key: "pop_s10", label: "frontier minus 10th", tf: "popped − s10" },
  { key: "pop_s100", label: "frontier minus 100th", tf: "popped − s100" },
  { key: "logSince10", label: "steps since top 10 changed", tf: "log(1 + since10)" },
  { key: "logSince30", label: "steps since top 30 changed", tf: "log(1 + since30)" },
  { key: "frac10", label: "share of walk since top 10 changed", tf: "since10 / (step + 1)" },
  { key: "frac30", label: "share of walk since top 30 changed", tf: "since30 / (step + 1)" },
  { key: "d2", label: "rise of s10 over 2 checks", tf: "s10 − s10 two checks ago" },
  { key: "d8", label: "rise of s10 over 8 checks", tf: "s10 − s10 eight checks ago" },
  { key: "d32", label: "rise of s10 over 32 checks", tf: "s10 − s10 32 checks ago" },
  { key: "near", label: "share of top 100 near the 10th", tf: "count(s ≥ s10 − 0.02) / 100" },
];

export type StopModel = { split: number[][]; threshold: (number | null)[][]; value: number[][]; bias: number; bytes: number };
export const STOP_MODELS = stopModelJson as unknown as {
  narrow: StopModel;
  wide: StopModel;
  widths: Record<string, { model: "narrow" | "wide"; every: number; miss: number; stopAt: number } | null>;
};

export const DEAD_ENDS = [
  { title: "Denser or sparser graph", text: "Built with α = 1.02, 1.05 and 1.08. Both sides scored worse; 1.05 is the bottom of a U." },
  { title: "Extra links", text: "Edges borrowed from the denser graph, bridge edges, a minimum degree, extra long-range edges. All within noise, or worse." },
  { title: "More starting points", text: "32 seeds instead of 8 changed nothing. A finer routing table found better starts but cost 655 KB to read, far more than it saved." },
  { title: "Chasing the last misses", text: "A second, diversified walk and expanding around the results recovered none of the missed neighbours and added 50,000–100,000 cost." },
  { title: "A tighter codebook", text: "Squeezing the codebook to 4 bits per entry lost a full point of recall." },
  { title: "Smarter renumbering", text: "Shrank the neighbour lists by only 2.4%." },
  { title: "Skipping the float32 check", text: "It is under half a percent of the cost, so there is nothing to save. Capping the int8 stage instead dropped true neighbours." },
  { title: "Predicting the width per query", text: "A learned model worked on the sets it was trained on and failed on a held-out set. A hand-written adaptive rule did the same." },
];
