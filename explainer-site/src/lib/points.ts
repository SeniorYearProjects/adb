import { gauss, rng } from "./rng";

export type P = { x: number; y: number };

export const d2 = (a: P, b: P) => (a.x - b.x) ** 2 + (a.y - b.y) ** 2;
export const dist = (a: P, b: P) => Math.sqrt(d2(a, b));

// Clustered 2D points in the box [pad, w - pad] x [pad, 1 - pad]. Clusters are
// stretched gaussians of different sizes plus a little uniform background,
// which is roughly how embeddings look when squashed to two dimensions.
export function blobs(
  n: number,
  seed: number,
  opts: { clusters?: number; spread?: number; noise?: number; pad?: number; w?: number } = {},
): P[] {
  const { clusters = 9, spread = 0.055, noise = 0.08, pad = 0.04, w = 1 } = opts;
  const r = rng(seed);
  const centres: { x: number; y: number; sx: number; sy: number; rot: number; wt: number }[] = [];
  const minGap = (0.62 * Math.sqrt(w)) / Math.sqrt(clusters);
  let guard = 0;
  while (centres.length < clusters && guard++ < 20000) {
    const c = { x: pad + 0.08 + r() * (w - 2 * pad - 0.16), y: pad + 0.08 + r() * (1 - 2 * pad - 0.16) };
    const gap = guard > 10000 ? minGap * 0.6 : minGap;
    if (centres.every((o) => Math.hypot(o.x - c.x, o.y - c.y) > gap)) {
      centres.push({
        ...c,
        sx: spread * (0.6 + r() * 0.9),
        sy: spread * (0.4 + r() * 0.7),
        rot: r() * Math.PI,
        wt: 0.4 + r(),
      });
    }
  }
  const wsum = centres.reduce((s, c) => s + c.wt, 0);
  const pts: P[] = [];
  const nNoise = Math.round(n * noise);
  let tries = 0;
  while (pts.length < n - nNoise && tries++ < n * 50) {
    let u = r() * wsum;
    let c = centres[0];
    for (const cc of centres) {
      u -= cc.wt;
      if (u <= 0) {
        c = cc;
        break;
      }
    }
    const a = gauss(r) * c.sx;
    const b = gauss(r) * c.sy;
    const x = c.x + a * Math.cos(c.rot) - b * Math.sin(c.rot);
    const y = c.y + a * Math.sin(c.rot) + b * Math.cos(c.rot);
    if (x < pad || x > w - pad || y < pad || y > 1 - pad) continue;
    pts.push({ x, y });
  }
  for (let i = 0; i < nNoise; i++) pts.push({ x: pad + r() * (w - 2 * pad), y: pad + r() * (1 - 2 * pad) });
  return pts;
}

// Index of the point closest to p.
export function nearest(points: P[], p: P): number {
  let best = 0;
  let bd = Infinity;
  for (let i = 0; i < points.length; i++) {
    const d = d2(points[i], p);
    if (d < bd) {
      bd = d;
      best = i;
    }
  }
  return best;
}

// Indices of the k points closest to p (sorted, closest first).
export function kNearest(points: P[], p: P, k: number, exclude = -1): number[] {
  const idx: number[] = [];
  const ds: number[] = [];
  for (let i = 0; i < points.length; i++) {
    if (i === exclude) continue;
    const d = d2(points[i], p);
    if (idx.length < k || d < ds[idx.length - 1]) {
      if (idx.length === k) {
        idx.pop();
        ds.pop();
      }
      let j = idx.length;
      idx.push(i);
      ds.push(d);
      while (j > 0 && ds[j - 1] > d) {
        idx[j] = idx[j - 1];
        ds[j] = ds[j - 1];
        j--;
      }
      idx[j] = i;
      ds[j] = d;
    }
  }
  return idx;
}

export function mean(points: P[]): P {
  let x = 0;
  let y = 0;
  for (const p of points) {
    x += p.x;
    y += p.y;
  }
  return { x: x / Math.max(1, points.length), y: y / Math.max(1, points.length) };
}
