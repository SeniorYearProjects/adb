import { adcExample } from "../lib/pq";
import { gauss, rng, shuffle } from "../lib/rng";

// Toy per-dimension statistics shared by the code figures (PQ, meta.bin):
// plausible variances that decrease with rank, given to the 64 dimensions in
// a fixed shuffled order. They sum to 1, like the squares of a unit vector.

const raw = Array.from({ length: 64 }, (_, k) => Math.exp(-k / 30));
const total = raw.reduce((s, v) => s + v, 0);

// BY_VARIANCE[k] = the dimension with the k-th largest variance.
export const BY_VARIANCE: number[] = shuffle(
  Array.from({ length: 64 }, (_, d) => d),
  rng(64017),
);

export const VARIANCE: number[] = new Array(64).fill(0);
export const RANK: number[] = new Array(64).fill(0);
BY_VARIANCE.forEach((d, k) => {
  VARIANCE[d] = raw[k] / total;
  RANK[d] = k;
});

export type Pair = [number, number];

// Pair j = dimensions 2j and 2j + 1.
export const PLAIN_PAIRS: Pair[] = Array.from({ length: 32 }, (_, j) => [2 * j, 2 * j + 1] as Pair);

// Snake order: the 64 dimensions, highest variance first, dealt to pairs
// 0..31 and then back 31..0, so pair j gets ranks j and 63 - j.
export const SNAKE_PAIRS: Pair[] = Array.from({ length: 32 }, (_, j) => [BY_VARIANCE[j], BY_VARIANCE[63 - j]] as Pair);

// The 64-number dimension order stored in meta.bin (perm_nav).
export const PERM_NAV: number[] = SNAKE_PAIRS.flat();

// A unit vector whose coordinates follow those variances.
export function exampleVector(seed: number): number[] {
  const r = rng(seed);
  const v = VARIANCE.map((s) => gauss(r) * Math.sqrt(s));
  const n = Math.hypot(...v);
  return v.map((x) => x / n);
}

// One toy codebook (32 pairs x 16 centroids x 2) and query shared by the
// lookup-table, meta.bin and PQ figures.
export const BOOK_SEED = 5;
let cached: ReturnType<typeof adcExample> | null = null;
export function toyAdc() {
  if (!cached) cached = adcExample(BOOK_SEED);
  return cached;
}
