import type { Adj } from "./graph";
import { dist, kNearest, type P } from "./points";

export type Scored = { id: number; s: number };

export type WalkFrame = {
  step: number;
  v: number;
  vScore: number;
  nbrs: { u: number; s: number; fate: "in" | "out" }[];
  list: Scored[];
  bar: number;
  scored: number;
};

export type WalkResult = {
  frames: WalkFrame[];
  final: Scored[];
  seeds: number[];
  stop: "list" | "empty" | "cap";
  scoredOrder: Scored[];
  expanded: number[];
};

// Higher is better, like a similarity. In these 2D pictures it is minus the distance.
export const score = (pts: P[], q: P, i: number) => -dist(pts[i], q);

// Best-first search with a candidate list of `L` (the same loop as graph_walk,
// without the byte-level tricks): open the best unopened candidate, score its
// neighbours, keep the L best; stop when the best unopened candidate is worse
// than everything in a full list.
export function walk(adj: Adj, pts: P[], q: P, L: number, seeds: number[], maxSteps = 4000): WalkResult {
  const list: Scored[] = [];
  const frontier: Scored[] = [];
  const considered = new Set<number>();
  const expanded = new Set<number>();
  const scoredOrder: Scored[] = [];
  const frames: WalkFrame[] = [];

  const pushFrontier = (x: Scored) => {
    frontier.push(x);
    let i = frontier.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (frontier[p].s >= frontier[i].s) break;
      [frontier[p], frontier[i]] = [frontier[i], frontier[p]];
      i = p;
    }
  };
  const popFrontier = (): Scored => {
    const top = frontier[0];
    const last = frontier.pop()!;
    if (frontier.length) {
      frontier[0] = last;
      let i = 0;
      for (;;) {
        const l = 2 * i + 1;
        const r = l + 1;
        let m = i;
        if (l < frontier.length && frontier[l].s > frontier[m].s) m = l;
        if (r < frontier.length && frontier[r].s > frontier[m].s) m = r;
        if (m === i) break;
        [frontier[m], frontier[i]] = [frontier[i], frontier[m]];
        i = m;
      }
    }
    return top;
  };
  const worst = () => (list.length >= L ? list[list.length - 1].s : -Infinity);
  const consider = (u: number, s: number): boolean => {
    if (list.length < L || s > list[list.length - 1].s) {
      let j = list.length;
      list.push({ id: u, s });
      while (j > 0 && list[j - 1].s < s) {
        list[j] = list[j - 1];
        j--;
      }
      list[j] = { id: u, s };
      if (list.length > L) list.pop();
      pushFrontier({ id: u, s });
      return true;
    }
    return false;
  };

  const uniqueSeeds = Array.from(new Set(seeds));
  for (const u of uniqueSeeds) {
    considered.add(u);
    const s = score(pts, q, u);
    scoredOrder.push({ id: u, s });
    consider(u, s);
  }
  frames.push({ step: -1, v: -1, vScore: 0, nbrs: [], list: list.slice(), bar: worst(), scored: scoredOrder.length });

  let stop: WalkResult["stop"] = "empty";
  let step = -1;
  while (frontier.length) {
    if (step >= maxSteps) {
      stop = "cap";
      break;
    }
    const top = popFrontier();
    step++;
    if (list.length >= L && top.s < list[list.length - 1].s) {
      stop = "list";
      break;
    }
    if (expanded.has(top.id)) continue;
    expanded.add(top.id);
    const nbrs: WalkFrame["nbrs"] = [];
    for (const u of adj[top.id]) {
      if (considered.has(u)) continue;
      considered.add(u);
      const s = score(pts, q, u);
      scoredOrder.push({ id: u, s });
      nbrs.push({ u, s, fate: consider(u, s) ? "in" : "out" });
    }
    frames.push({ step, v: top.id, vScore: top.s, nbrs, list: list.slice(), bar: worst(), scored: scoredOrder.length });
  }
  return { frames, final: list.slice(), seeds: uniqueSeeds, stop, scoredOrder, expanded: Array.from(expanded) };
}

export function trueTopK(pts: P[], q: P, k: number): number[] {
  return kNearest(pts, q, k);
}

export function recallAt(found: number[], truth: number[]): number {
  const t = new Set(truth);
  return found.filter((x) => t.has(x)).length / Math.max(1, truth.length);
}
