import { kmeansHistory } from "./kmeans";
import type { P } from "./points";
import { gauss, rng } from "./rng";

// A cloud of values for one pair of dimensions (two coordinates of unit
// 64-d vectors are roughly gaussian around 0 with std ~ 1/8).
export function pairCloud(n: number, seed: number): P[] {
  const r = rng(seed);
  const out: P[] = [];
  const comps = [
    { x: 0.03, y: -0.02, sx: 0.11, sy: 0.07, rot: 0.6, w: 0.5 },
    { x: -0.12, y: 0.1, sx: 0.06, sy: 0.05, rot: -0.3, w: 0.25 },
    { x: 0.14, y: 0.12, sx: 0.05, sy: 0.07, rot: 0.2, w: 0.25 },
  ];
  for (let i = 0; i < n; i++) {
    let u = r();
    let c = comps[0];
    for (const cc of comps) {
      u -= cc.w;
      if (u <= 0) {
        c = cc;
        break;
      }
    }
    const a = gauss(r) * c.sx;
    const b = gauss(r) * c.sy;
    out.push({ x: c.x + a * Math.cos(c.rot) - b * Math.sin(c.rot), y: c.y + a * Math.sin(c.rot) + b * Math.cos(c.rot) });
  }
  return out;
}

// 16 centroids for a pair, trained with k-means like train_pq does.
export function pairCodebook(cloud: P[], seed: number): P[] {
  const frames = kmeansHistory(cloud, 16, seed, 25);
  return frames[frames.length - 1].centroids;
}

export function encodePlain(t: P, book: P[]): number {
  let best = 0;
  let bd = Infinity;
  book.forEach((c, i) => {
    const d = (t.x - c.x) ** 2 + (t.y - c.y) ** 2;
    if (d < bd) {
      bd = d;
      best = i;
    }
  });
  return best;
}

// Score-aware choice (aniso_encode with one pair): minimise
// |t - c|² + eta * ((t - c) · u)², u = the vector's own direction.
export function anisoCost(t: P, c: P, u: P, eta: number): number {
  const ex = t.x - c.x;
  const ey = t.y - c.y;
  const par = ex * u.x + ey * u.y;
  return ex * ex + ey * ey + eta * par * par;
}

export function encodeAniso(t: P, book: P[], u: P, eta: number): number {
  let best = 0;
  let bd = Infinity;
  book.forEach((c, i) => {
    const d = anisoCost(t, c, u, eta);
    if (d < bd) {
      bd = d;
      best = i;
    }
  });
  return best;
}

// A made-up but realistic query/codebook pair for the lookup-table figure:
// 32 pairs x 16 centroids x 2 values, and a 64-d unit query.
export function adcExample(seed: number) {
  const r = rng(seed);
  const q = Array.from({ length: 64 }, () => gauss(r));
  const norm = Math.hypot(...q);
  for (let i = 0; i < 64; i++) q[i] /= norm;
  const book = Array.from({ length: 32 }, () =>
    Array.from({ length: 16 }, () => [gauss(r) * 0.13, gauss(r) * 0.13] as [number, number]),
  );
  const lut = book.map((cents, j) => cents.map(([a, b]) => a * q[2 * j] + b * q[2 * j + 1]));
  return { q, book, lut };
}

// The 32 sub-codes (0..15) of a 16-byte code, low nibble = even pair.
export function nibbles(code: Uint8Array | number[]): number[] {
  const out: number[] = [];
  for (const b of code) {
    out.push(b & 15, b >> 4);
  }
  return out;
}
