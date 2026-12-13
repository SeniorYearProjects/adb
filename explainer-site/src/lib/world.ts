import { buildGraph, connect, type Adj, type BuiltGraph, type Repair } from "./graph";
import { kmeansHistory } from "./kmeans";
import { blobs, d2, dist, mean, type P } from "./points";
import { score } from "./walk";

// A toy database in 2D, built with the same stages as the real index, shared
// by the figures so the same picture shows up from chapter to chapter.
export type World = {
  pts: P[];
  w: number;
  built: BuiltGraph;
  adj: Adj;
  leafOf: Int32Array;
  leafCentres: P[];
  medoids: number[];
  entries: number[];
  root: number;
  repairs: Repair[];
  unreachableBefore: number;
};

type Spec = { n: number; seed: number; w: number; clusters: number; leaves: number; entries: number; spread: number; R: number };

const SPECS: Record<string, Spec> = {
  main: { n: 640, seed: 11, w: 1.6, clusters: 9, leaves: 28, entries: 7, spread: 0.06, R: 12 },
  hero: { n: 1500, seed: 5, w: 2.0, clusters: 14, leaves: 48, entries: 10, spread: 0.06, R: 12 },
  small: { n: 160, seed: 3, w: 1.6, clusters: 5, leaves: 10, entries: 4, spread: 0.07, R: 10 },
};

const cache = new Map<string, World>();

export function world(name: keyof typeof SPECS | string): World {
  const hit = cache.get(name);
  if (hit) return hit;
  const s = SPECS[name] ?? SPECS.main;
  const pts = blobs(s.n, s.seed, { clusters: s.clusters, spread: s.spread, w: s.w, noise: 0.07 });
  const built = buildGraph(pts, { K: 24, R: s.R, alpha: 1.2, alpha2: 1.05, reverseCap: s.R });

  const frames = kmeansHistory(pts, s.leaves, s.seed + 1, 15);
  const { labels: leafOf, centroids: leafCentres } = frames[frames.length - 1];
  const medoids = leafCentres.map((c, l) => {
    let best = -1;
    let bd = Infinity;
    for (let i = 0; i < pts.length; i++) {
      if (leafOf[i] !== l) continue;
      const d = d2(pts[i], c);
      if (d < bd) {
        bd = d;
        best = i;
      }
    }
    return best;
  });

  // super-clusters of the leaf centres; entry = the leaf medoid closest to the super-cluster centre
  const live = medoids.map((m, l) => (m >= 0 ? l : -1)).filter((l) => l >= 0);
  const sf = kmeansHistory(
    live.map((l) => leafCentres[l]),
    Math.min(s.entries, live.length),
    s.seed + 2,
    25,
  );
  const sup = sf[sf.length - 1];
  const entries: number[] = [];
  sup.centroids.forEach((c, k) => {
    let best = -1;
    let bd = Infinity;
    live.forEach((l, j) => {
      if (sup.labels[j] !== k) return;
      const d = d2(pts[medoids[l]], c);
      if (d < bd) {
        bd = d;
        best = medoids[l];
      }
    });
    if (best >= 0) entries.push(best);
  });
  const centre = mean(pts);
  let rootIdx = 0;
  entries.forEach((e, i) => {
    if (dist(pts[e], centre) < dist(pts[entries[rootIdx]], centre)) rootIdx = i;
  });
  const root = entries[rootIdx];
  const ordered = [root, ...entries.filter((e) => e !== root)];

  const c = connect(built.final, root, built.cand, s.R, pts);
  const out: World = {
    pts,
    w: s.w,
    built,
    adj: c.adj,
    leafOf,
    leafCentres,
    medoids,
    entries: ordered,
    root,
    repairs: c.repairs,
    unreachableBefore: c.before,
  };
  cache.set(name, out);
  return out;
}

// Seeds for a query: the best `k` entry points by score, plus the root.
export function seedsFor(wd: World, q: P, k = 3): number[] {
  const ranked = wd.entries.slice().sort((a, b) => score(wd.pts, q, b) - score(wd.pts, q, a));
  return Array.from(new Set([...ranked.slice(0, k), wd.root]));
}
