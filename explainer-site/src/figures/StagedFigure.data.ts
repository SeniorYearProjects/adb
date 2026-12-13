import { adcExample } from "../lib/pq";
import { rng } from "../lib/rng";

// Staged code reads (search.py: staged_read_plan / score_staged and
// parent_read_plan / score_with_parent) on a toy query table.

export const STAGE_BYTES_NARROW = [4, 5, 6, 7, 8, 9, 10, 11, 12];
export const STAGE_Z_NARROW = [4.7, 4.425, 4.15, 3.875, 3.6, 3.325, 3.05, 2.775, 2.5];
export const PARENT_Z = 2.0;
// toy model of the parent bound: the unread bytes of a child score like the
// parent's, give or take this share of their spread
export const RESIDUAL_SHARE = 0.35;

export type Mode = "plain" | "parent";

const SEED = 7;
const { lut } = adcExample(SEED);

// contrib[b][x]: what code byte b adds to the score when it holds x
// (adc_table summed over the byte's two pairs, low nibble = even pair)
export const contrib: number[][] = Array.from({ length: 16 }, (_, b) =>
  Array.from({ length: 256 }, (_, x) => lut[2 * b][x & 15] + lut[2 * b + 1][x >> 4]),
);
export const mean = contrib.map((row) => row.reduce((s, v) => s + v, 0) / 256);
export const variance = contrib.map((row, b) => row.reduce((s, v) => s + (v - mean[b]) ** 2, 0) / 256);
export const spread = variance.map(Math.sqrt);

// byte_rank: most varying for this query first (stable on ties)
export const rank = Array.from({ length: 16 }, (_, b) => b).sort((a, b) => variance[b] - variance[a] || a - b);

const sum = (xs: number[]) => xs.reduce((s, v) => s + v, 0);
const sorted = contrib.map((row) => Array.from({ length: 256 }, (_, x) => x).sort((a, b) => row[a] - row[b] || a - b));
const atQuantile = (b: number, q: number) => sorted[b][Math.max(0, Math.min(255, Math.round(q * 255)))];

// the vector being opened: high on the decisive bytes, fairly high on the rest
const r = rng(SEED * 101 + 9);
export const parent: number[] = new Array(16).fill(0);
rank.forEach((b, i) => {
  parent[b] = atQuantile(b, Math.min(0.99, 0.96 - 0.018 * i + 0.03 * (r() - 0.5)));
});

// its 10 new neighbours: the parent's code with a few bytes changed
// (position in the rank order, quantile of the new value)
const CHANGES: [number, number][][] = [
  [[2, 0.12], [5, 0.2], [9, 0.3]],
  [[0, 0.06], [3, 0.2], [6, 0.35]],
  [[13, 0.99]],
  [[1, 0.08], [2, 0.25], [10, 0.4]],
  [[6, 0.2], [9, 0.15]],
  [[0, 0.2], [1, 0.25], [7, 0.3]],
  [[11, 0.45]],
  [[0, 0.12], [4, 0.2], [12, 0.3]],
  [[1, 0.05], [2, 0.3], [5, 0.3]],
  [[3, 0.05], [0, 0.3], [6, 0.2], [14, 0.4]],
];

export type Kid = {
  code: number[];
  // partial[k] = score of the first k bytes in rank order (k = 0..16)
  partial: number[];
  score: number;
};

function partials(code: number[]) {
  const out = [0];
  for (let k = 0; k < 16; k++) out.push(out[k] + contrib[rank[k]][code[rank[k]]]);
  return out;
}

export const parentPartial = partials(parent);
export const parentScore = parentPartial[16];

export const kids: Kid[] = CHANGES.map((changes) => {
  const code = parent.slice();
  for (const [pos, q] of changes) code[rank[pos]] = atQuantile(rank[pos], q);
  const partial = partials(code);
  return { code, partial, score: partial[16] };
});

// what the bytes not read yet (after k bytes) add on average, their spread,
// and what the parent's code scores on them
export const restMean = Array.from({ length: 17 }, (_, k) => sum(rank.slice(k).map((b) => mean[b])));
export const restSd = Array.from({ length: 17 }, (_, k) => Math.sqrt(sum(rank.slice(k).map((b) => variance[b]))));
export const parentRest = Array.from({ length: 17 }, (_, k) => parentScore - parentPartial[k]);

export const STEPS: Record<Mode, number> = { plain: STAGE_BYTES_NARROW.length + 1, parent: 16 };

export type Test = {
  k: number; // bytes read after this step
  lift: number; // most the unread bytes can plausibly add
  z: number;
};

// the test after step t (1-based); null for the last step (read the rest)
export function testAt(mode: Mode, t: number): Test | null {
  if (t < 1 || t >= STEPS[mode]) return null;
  if (mode === "plain") {
    const k = STAGE_BYTES_NARROW[t - 1];
    const z = STAGE_Z_NARROW[t - 1];
    return { k, z, lift: restMean[k] + z * restSd[k] };
  }
  const k = t;
  return { k, z: PARENT_Z, lift: parentRest[k] + PARENT_Z * RESIDUAL_SHARE * restSd[k] };
}

// bytes a neighbour that is still alive has read after step t
export function bytesAfter(mode: Mode, t: number) {
  if (t <= 0) return 0;
  if (t >= STEPS[mode]) return 16;
  return testAt(mode, t)!.k;
}

export type RowState = {
  read: number;
  part: number;
  test: Test | null;
  opt: number | null;
  status: "idle" | "alive" | "dropped" | "whole";
};

export function rowState(kid: Kid, mode: Mode, bar: number, t: number): RowState {
  if (t <= 0) return { read: 0, part: 0, test: null, opt: null, status: "idle" };
  const last = STEPS[mode];
  for (let s = 1; s <= Math.min(t, last - 1); s++) {
    const test = testAt(mode, s)!;
    const part = kid.partial[test.k];
    const opt = part + test.lift;
    if (opt < bar) return { read: test.k, part, test, opt, status: "dropped" };
    if (s === t) return { read: test.k, part, test, opt, status: "alive" };
  }
  return { read: 16, part: kid.score, test: null, opt: null, status: "whole" };
}

// the drawing's score axis: every partial, bound and score that can appear
function axisRange() {
  let lo = Math.min(0, parentScore);
  let hi = parentScore;
  for (const mode of ["plain", "parent"] as Mode[]) {
    for (let t = 1; t < STEPS[mode]; t++) {
      const test = testAt(mode, t)!;
      for (const kid of kids) {
        lo = Math.min(lo, kid.partial[test.k]);
        hi = Math.max(hi, kid.partial[test.k] + test.lift);
      }
    }
  }
  for (const kid of kids) hi = Math.max(hi, kid.score);
  return [Math.floor((lo - 0.02) * 20) / 20, Math.ceil((hi + 0.02) * 20) / 20] as const;
}
export const AXIS = axisRange();

export const BAR_MIN = 0.3;
// a parent being opened is still in the candidate list, so the bar is at most its score
export const BAR_MAX = Math.floor(parentScore * 200) / 200;
export const BAR_DEFAULT = 0.44;
