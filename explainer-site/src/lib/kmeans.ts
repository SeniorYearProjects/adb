import { d2, type P } from "./points";
import { rng } from "./rng";

export type KmeansFrame = { centroids: P[]; labels: Int32Array; moved: number };

// Lloyd's k-means with k-means++ starts. Returns every iteration so a figure
// can replay it: frame 0 = starting centres and their assignment.
export function kmeansHistory(points: P[], k: number, seed: number, iters = 12): KmeansFrame[] {
  const r = rng(seed);
  const n = points.length;
  const centroids: P[] = [];
  centroids.push({ ...points[Math.floor(r() * n)] });
  const dmin = new Float64Array(n).fill(Infinity);
  while (centroids.length < k) {
    const last = centroids[centroids.length - 1];
    let sum = 0;
    for (let i = 0; i < n; i++) {
      dmin[i] = Math.min(dmin[i], d2(points[i], last));
      sum += dmin[i];
    }
    let u = r() * sum;
    let pick = n - 1;
    for (let i = 0; i < n; i++) {
      u -= dmin[i];
      if (u <= 0) {
        pick = i;
        break;
      }
    }
    centroids.push({ ...points[pick] });
  }

  const assign = (cs: P[]) => {
    const labels = new Int32Array(n);
    for (let i = 0; i < n; i++) {
      let best = 0;
      let bd = Infinity;
      for (let c = 0; c < cs.length; c++) {
        const d = d2(points[i], cs[c]);
        if (d < bd) {
          bd = d;
          best = c;
        }
      }
      labels[i] = best;
    }
    return labels;
  };

  const frames: KmeansFrame[] = [];
  let cs = centroids;
  let labels = assign(cs);
  frames.push({ centroids: cs, labels, moved: n });
  for (let it = 0; it < iters; it++) {
    const sx = new Float64Array(k);
    const sy = new Float64Array(k);
    const cnt = new Int32Array(k);
    for (let i = 0; i < n; i++) {
      sx[labels[i]] += points[i].x;
      sy[labels[i]] += points[i].y;
      cnt[labels[i]]++;
    }
    cs = cs.map((c, j) => (cnt[j] ? { x: sx[j] / cnt[j], y: sy[j] / cnt[j] } : c));
    const next = assign(cs);
    let moved = 0;
    for (let i = 0; i < n; i++) if (next[i] !== labels[i]) moved++;
    labels = next;
    frames.push({ centroids: cs, labels, moved });
    if (moved === 0) break;
  }
  return frames;
}

// Members of each group.
export function groups(labels: Int32Array, k: number): number[][] {
  const out: number[][] = Array.from({ length: k }, () => []);
  labels.forEach((l, i) => out[l].push(i));
  return out;
}
