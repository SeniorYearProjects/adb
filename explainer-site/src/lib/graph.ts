import { dist, kNearest, type P } from "./points";

export type Adj = number[][];

export type PruneTrace = {
  kept: number[];
  // candidate id -> the kept neighbour that removed it
  removedBy: Map<number, number>;
  // the order things happened: ["keep", id] or ["drop", id, by]
  events: ([kind: "keep", id: number] | [kind: "drop", id: number, by: number])[];
};

// DiskANN robust prune, the same rule as build.py: walk the candidates closest
// first; keep the best one still alive, then drop every candidate c with
// alpha * d(kept, c) <= d(p, c). Stop at R kept.
export function robustPrune(p: number, cands: number[], pts: P[], R: number, alpha: number): PruneTrace {
  const alive = cands.map((c) => c !== p && c >= 0);
  const dpc = cands.map((c) => (c >= 0 ? dist(pts[p], pts[c]) : Infinity));
  const kept: number[] = [];
  const removedBy = new Map<number, number>();
  const events: PruneTrace["events"] = [];
  while (kept.length < R) {
    const j = alive.indexOf(true);
    if (j < 0) break;
    const k = cands[j];
    kept.push(k);
    events.push(["keep", k]);
    for (let i = 0; i < cands.length; i++) {
      if (!alive[i]) continue;
      if (cands[i] === k) {
        alive[i] = false;
        continue;
      }
      if (alpha * dist(pts[k], pts[cands[i]]) <= dpc[i] + 1e-9) {
        alive[i] = false;
        removedBy.set(cands[i], k);
        events.push(["drop", cands[i], k]);
      }
    }
  }
  return { kept, removedBy, events };
}

export type BuildOpts = { K?: number; R?: number; alpha?: number; alpha2?: number | null; reverseCap?: number };

export type BuiltGraph = {
  cand: number[][];
  fwd: Adj;
  rev: Adj;
  merged: Adj;
  final: Adj;
};

const byDistance = (pts: P[], p: number) => (a: number, b: number) => dist(pts[p], pts[a]) - dist(pts[p], pts[b]);

// The build in miniature: candidates -> prune -> reverse -> merge (+ sparsify).
export function buildGraph(pts: P[], opts: BuildOpts = {}): BuiltGraph {
  const { K = 24, R = 12, alpha = 1.2, alpha2 = 1.05, reverseCap = 12 } = opts;
  const n = pts.length;
  const cand = pts.map((p, i) => kNearest(pts, p, K, i));
  const fwd = cand.map((c, i) => robustPrune(i, c, pts, R, alpha).kept);

  const incoming: number[][] = Array.from({ length: n }, () => []);
  fwd.forEach((list, p) => list.forEach((q) => incoming[q].push(p)));
  const rev = incoming.map((list, q) => list.sort(byDistance(pts, q)).slice(0, reverseCap));

  const merged = fwd.map((f, p) => {
    const c = Array.from(new Set([...f, ...rev[p]])).sort(byDistance(pts, p));
    return robustPrune(p, c, pts, R, alpha).kept;
  });
  const final = alpha2 ? merged.map((m, p) => robustPrune(p, m, pts, R, alpha2).kept) : merged.map((m) => m.slice());
  return { cand, fwd, rev, merged, final };
}

// Everything reachable from `start` by following links.
export function reachable(adj: Adj, start: number): Uint8Array {
  const seen = new Uint8Array(adj.length);
  const queue = [start];
  seen[start] = 1;
  for (let h = 0; h < queue.length; h++) {
    for (const u of adj[queue[h]]) {
      if (!seen[u]) {
        seen[u] = 1;
        queue.push(u);
      }
    }
  }
  return seen;
}

// BFS layers from `start`: layers[d] = vectors first reached after d hops.
export function bfsLayers(adj: Adj, start: number): number[][] {
  const seen = new Uint8Array(adj.length);
  seen[start] = 1;
  const layers = [[start]];
  for (;;) {
    const next: number[] = [];
    for (const v of layers[layers.length - 1]) {
      for (const u of adj[v]) {
        if (!seen[u]) {
          seen[u] = 1;
          next.push(u);
        }
      }
    }
    if (!next.length) break;
    layers.push(next);
  }
  return layers;
}

export type Repair = { round: number; parent: number; child: number; replaced: number | null };

// The connect stage in miniature: a vector nobody reachable links to gets an
// edge from its best reachable candidate (free slot first, else the parent's
// most linked-to neighbour is replaced). Repeats until all are reachable.
export function connect(
  adj: Adj,
  root: number,
  cand: number[][],
  R: number,
  pts: P[],
): { adj: Adj; repairs: Repair[]; before: number } {
  const g = adj.map((l) => l.slice());
  const n = g.length;
  const indeg = new Int32Array(n);
  g.forEach((l) => l.forEach((u) => indeg[u]++));
  let seen = reachable(g, root);
  const before = n - seen.reduce((s, v) => s + v, 0);
  const repairs: Repair[] = [];
  for (let round = 1; round < 60; round++) {
    const lost = [];
    for (let i = 0; i < n; i++) if (!seen[i]) lost.push(i);
    if (!lost.length) break;
    const perParent = new Map<number, number>();
    for (const child of lost) {
      const ok = cand[child].filter((c) => seen[c]);
      let parent = ok.find((c) => g[c].length < R) ?? ok[0];
      if (parent === undefined) {
        // whole group cut off: link it from the closest reachable vector
        let best = -1;
        let bd = Infinity;
        for (let i = 0; i < n; i++) {
          if (!seen[i]) continue;
          const d = dist(pts[i], pts[child]);
          if (d < bd) {
            bd = d;
            best = i;
          }
        }
        parent = best;
      }
      if (parent < 0) continue;
      const used = perParent.get(parent) ?? 0;
      if (used >= Math.max(1, R >> 1)) continue;
      perParent.set(parent, used + 1);
      let replaced: number | null = null;
      if (g[parent].length < R) g[parent].push(child);
      else {
        let slot = 0;
        for (let s = 1; s < g[parent].length; s++) if (indeg[g[parent][s]] > indeg[g[parent][slot]]) slot = s;
        replaced = g[parent][slot];
        indeg[replaced]--;
        g[parent][slot] = child;
      }
      indeg[child]++;
      repairs.push({ round, parent, child, replaced });
    }
    seen = reachable(g, root);
  }
  return { adj: g, repairs, before };
}

export function averageDegree(adj: Adj): number {
  return adj.reduce((s, l) => s + l.length, 0) / Math.max(1, adj.length);
}

// Undirected edge list (each pair once) for drawing.
export function edgePairs(adj: Adj): [number, number][] {
  const out: [number, number][] = [];
  const seen = new Set<number>();
  const n = adj.length;
  adj.forEach((list, a) =>
    list.forEach((b) => {
      const key = a < b ? a * n + b : b * n + a;
      if (!seen.has(key)) {
        seen.add(key);
        out.push([a, b]);
      }
    }),
  );
  return out;
}
