import { STOP_INPUTS, STOP_MODELS, type StopModel } from "../data/real";
import { gauss, rng } from "../lib/rng";

// The learned stop (search.py: StopState, stop_score, load_stop_model) on a
// toy walk. The trees and thresholds are the real exported ones; the walk is
// a small simulated graph, so its scores are only illustrative.

export const MODEL: StopModel = STOP_MODELS.narrow;
export const WIDE: StopModel = STOP_MODELS.wide;
export const WIDTHS = [136, 216, 360] as const;
export type Width = (typeof WIDTHS)[number];
export const EVERY = 8;
export const INNER = MODEL.split[0].length; // 7 questions per tree
export const DEPTH = Math.round(Math.log2(INNER + 1)); // 3

const cfg = (L: Width) => STOP_MODELS.widths[String(L)]!;
export const stopAt = (L: Width) => cfg(L).stopAt;
export const missAt = (L: Width) => cfg(L).miss;

// ---- stop_score, exactly: heap order, node i -> 2i+1 (no) / 2i+2 (yes) ----
export function treePath(t: number, x: number[], model: StopModel = MODEL): number[] {
  const inner = model.split[t].length;
  const path = [0];
  let node = 0;
  while (node < inner) {
    const th = model.threshold[t][node];
    node = x[model.split[t][node]] > (th === null ? Infinity : th) ? 2 * node + 2 : 2 * node + 1;
    path.push(node);
  }
  return path;
}

export type Eval = { paths: number[][]; leaves: number[]; values: number[]; total: number };

export function evaluate(x: number[], model: StopModel = MODEL): Eval {
  const paths = model.split.map((_, t) => treePath(t, x, model));
  const leaves = paths.map((p, t) => p[p.length - 1] - model.split[t].length);
  const values = leaves.map((leaf, t) => model.value[t][leaf]);
  let sum = 0;
  for (const v of values) sum += v;
  return { paths, leaves, values, total: model.bias + sum };
}

// ---- StopState ----
function insertAsc(a: number[], v: number) {
  let lo = 0;
  let hi = a.length;
  while (lo < hi) {
    const m = (lo + hi) >> 1;
    if (a[m] < v) lo = m + 1;
    else hi = m;
  }
  a.splice(lo, 0, v);
}

const KS = [10, 30, 100] as const;

export class StopState {
  // ascending: heaps[k][0] is the k-th best once full
  heaps: Record<number, number[]> = {};
  last: Record<number, number> = { 10: 0, 30: 0 };
  history: number[] = [];

  constructor(scores: number[]) {
    const ordered = scores.slice().sort((a, b) => b - a);
    for (const k of KS) this.heaps[k] = ordered.slice(0, k).reverse();
  }

  add(s: number, step: number) {
    for (const k of KS) {
      const h = this.heaps[k];
      if (h.length < k) insertAsc(h, s);
      else if (s > h[0]) {
        h.shift();
        insertAsc(h, s);
      } else continue;
      if (k !== 100) this.last[k] = step + 1;
    }
  }

  // s1, s10, s100 without touching history (for drawing)
  peek() {
    const h10 = this.heaps[10];
    const h100 = this.heaps[100];
    return {
      s1: h10.length ? h10[h10.length - 1] : -1,
      s10: h10.length === 10 ? h10[0] : -1,
      s100: h100.length === 100 ? h100[0] : -1,
    };
  }

  inputs(step: number, nScored: number, popped: number): number[] {
    const { s1, s10, s100 } = this.peek();
    this.history.push(s10);
    const past = this.history;
    const since10 = step - this.last[10];
    const since30 = step - this.last[30];
    let near = 0;
    if (s10 > -1) for (const s of this.heaps[100]) if (s >= s10 - 0.02) near++;
    const back = (n: number) => past[Math.max(0, past.length - n)];
    return [
      Math.log1p(step),
      Math.log1p(nScored),
      s1,
      s10,
      s1 - s10,
      s10 - s100,
      popped - s10,
      popped - s100,
      Math.log1p(since10),
      Math.log1p(since30),
      since10 / (step + 1),
      since30 / (step + 1),
      s10 - back(3),
      s10 - back(9),
      s10 - back(33),
      near / 100,
    ];
  }
}

// ---- a toy graph: K vectors in a 5-d ball, score falls with distance ----
const SEED = 27;
const D = 5;
const K = 3000;
const DEG = 12;
const LONG = 2;
const NOISE = 0.02;

const scoreRank = (rk: number) => 0.862 - 0.062 * Math.log10(1 + rk);
const norm = (v: number[]) => Math.hypot(...v);
const d2 = (a: number[], b: number[]) => {
  let s = 0;
  for (let j = 0; j < D; j++) s += (a[j] - b[j]) ** 2;
  return s;
};

type Graph = { pos: (id: number) => number[]; score: (id: number) => number; neighbours: (id: number) => number[]; entries: number[] };

function makeGraph(seed: number): Graph {
  const r = rng(seed);
  const unit = (rr: () => number) => {
    const v = Array.from({ length: D }, () => gauss(rr));
    const n = norm(v);
    return v.map((c) => c / n);
  };
  const pts: number[][] = [];
  for (let i = 0; i < K; i++) {
    const u = unit(r);
    const rad = Math.pow(r(), 1 / D);
    pts.push(u.map((c) => c * rad));
  }
  const radius = pts.map(norm);
  const order = pts.map((_, i) => i).sort((a, b) => radius[a] - radius[b]);
  const rankOf = new Array<number>(K);
  order.forEach((i, rk) => (rankOf[i] = rk));
  const noise = pts.map(() => gauss(r) * NOISE);
  const rk = Math.pow(DEG / K, 1 / D);

  // vectors outside the dense ball: id >= K, made on demand (the walks run in a
  // fixed order, so the ids and the graph are the same on every visit)
  const outPos = new Map<number, number[]>();
  const outScore = new Map<number, number>();
  let nextId = K;
  const makeOutside = (x: number[], rr: () => number) => {
    const id = nextId++;
    outPos.set(id, x);
    outScore.set(id, scoreRank(K * Math.pow(norm(x), D)) + gauss(rr) * NOISE);
    return id;
  };
  const pos = (id: number) => (id < K ? pts[id] : outPos.get(id)!);
  const score = (id: number) => (id < K ? scoreRank(rankOf[id]) + noise[id] : outScore.get(id)!);

  const nearestPool = (x: number[], n: number, skip: number) => {
    const best: [number, number][] = [];
    for (let i = 0; i < K; i++) {
      if (i === skip) continue;
      const dd = d2(x, pts[i]);
      if (best.length < n || dd < best[best.length - 1][0]) {
        let j = best.length < n ? best.length : best.length - 1;
        if (best.length < n) best.push([dd, i]);
        else best[j] = [dd, i];
        while (j > 0 && best[j - 1][0] > best[j][0]) {
          [best[j - 1], best[j]] = [best[j], best[j - 1]];
          j--;
        }
      }
    }
    return best.map((b) => b[1]);
  };

  const cache = new Map<number, number[]>();
  const neighbours = (id: number) => {
    const hit = cache.get(id);
    if (hit) return hit;
    const rr = rng((seed * 7919 + id * 2654435761) >>> 0);
    const x = pos(id);
    const out: number[] = [];
    if (norm(x) < 1 + rk * 0.5) {
      out.push(...nearestPool(x, DEG, id));
    } else {
      for (let j = 0; j < DEG; j++) {
        const dir = unit(rr);
        const step = rk * (0.6 + 0.6 * rr());
        const y = x.map((c, t) => c + dir[t] * step);
        if (norm(y) < 1) out.push(nearestPool(y, 1, -1)[0]);
        else out.push(makeOutside(y, rr));
      }
    }
    for (let j = 0; j < LONG; j++) {
      const dir = unit(rr);
      const rad = 1.2 + 1.5 * rr();
      out.push(makeOutside(dir.map((c) => c * rad), rr));
    }
    const uniq = [...new Set(out)];
    cache.set(id, uniq);
    return uniq;
  };

  // 32 entry points far out (like meta.bin's 32 entries), root first
  const entries: number[] = [];
  for (let e = 0; e < 32; e++) {
    const dir = unit(r);
    const rad = 1.25 + 1.4 * r();
    entries.push(makeOutside(dir.map((c) => c * rad), r));
  }
  return { pos, score, neighbours, entries };
}

// ---- graph_walk, step for step (no staged reads: every new neighbour is scored) ----
export type StepRec = { popped: number; s1: number; s10: number; s100: number; nScored: number; since10: number; worst: number };
export type Check = { step: number; x: number[]; ev: Eval };
export type Walk = { width: Width; steps: StepRec[]; checks: Check[]; textbook: number; learned: number | null };

// sorted descending by score: [score, id]
function insertDesc(a: [number, number][], item: [number, number]) {
  let lo = 0;
  let hi = a.length;
  while (lo < hi) {
    const m = (lo + hi) >> 1;
    if (a[m][0] > item[0] || (a[m][0] === item[0] && a[m][1] < item[1])) lo = m + 1;
    else hi = m;
  }
  a.splice(lo, 0, item);
}

function simulate(g: Graph, width: Width): Walk {
  const scored = new Map<number, number>();
  for (const e of g.entries) scored.set(e, g.score(e));
  const state = new StopState([...scored.values()]);

  // seeds: best 8 entries + the root
  const byScore = g.entries.slice().sort((a, b) => scored.get(b)! - scored.get(a)!);
  const seeds = [...new Set([...byScore.slice(0, 8), g.entries[0]])];

  const best: number[] = []; // ascending scores of the candidate list
  const frontier: [number, number][] = []; // descending
  const considered = new Set<number>();
  const expanded = new Set<number>();
  const consider = (u: number, s: number) => {
    considered.add(u);
    if (best.length < width) {
      insertAsc(best, s);
      insertDesc(frontier, [s, u]);
    } else if (s > best[0]) {
      best.shift();
      insertAsc(best, s);
      insertDesc(frontier, [s, u]);
    }
  };
  for (const u of seeds) consider(u, scored.get(u)!);

  const steps: StepRec[] = [];
  const checks: Check[] = [];
  let step = -1;
  let textbook = -1;
  while (frontier.length && step < 2000) {
    const [popped, v] = frontier.shift()!;
    step++;
    const full = best.length >= width;
    const peek = state.peek();
    steps.push({
      popped,
      ...peek,
      nScored: scored.size,
      since10: step - state.last[10],
      worst: full ? best[0] : -1,
    });
    if (full && popped < best[0]) {
      textbook = step;
      break;
    }
    if (step % EVERY === 0) {
      const x = state.inputs(step, scored.size, popped);
      checks.push({ step, x, ev: evaluate(x) });
    }
    if (expanded.has(v)) continue;
    expanded.add(v);
    const fresh: number[] = [];
    const known: number[] = [];
    for (const u of g.neighbours(v)) {
      if (considered.has(u)) continue;
      if (scored.has(u)) known.push(u);
      else fresh.push(u);
    }
    for (const u of fresh) considered.add(u);
    for (const u of fresh) {
      const s = g.score(u);
      scored.set(u, s);
      const h100 = state.heaps[100];
      if (h100.length < 100 || s > h100[0]) state.add(s, step);
      if (best.length < width) {
        insertAsc(best, s);
        insertDesc(frontier, [s, u]);
      } else if (s > best[0]) {
        best.shift();
        insertAsc(best, s);
        insertDesc(frontier, [s, u]);
      }
    }
    for (const u of known) consider(u, scored.get(u)!);
  }
  if (textbook < 0) textbook = step;
  const at = stopAt(width);
  const hit = checks.find((c) => c.ev.total >= at);
  return { width, steps, checks, textbook, learned: hit ? hit.step : null };
}

// one graph, the three widths walked in a fixed order
export function simulateWalks(seed: number): Record<Width, Walk> {
  const g = makeGraph(seed);
  return { 136: simulate(g, 136), 216: simulate(g, 216), 360: simulate(g, 360) };
}

let walks: Record<Width, Walk> | null = null;
export function walkFor(width: Width): Walk {
  if (!walks) walks = simulateWalks(SEED);
  return walks[width];
}

// the check the model last looked at, at or before `step`
export function checkAt(walk: Walk, step: number): Check {
  const i = Math.max(0, Math.min(walk.checks.length - 1, Math.floor(step / EVERY)));
  return walk.checks[i];
}

// ---- the questions in words ----
export type Question = { text: string; cut: string; now: (x: number[]) => string };

const f3 = (v: number) => (v < 0 ? "−" : "") + Math.abs(v).toFixed(3);
const f2 = (v: number) => (v < 0 ? "−" : "") + Math.abs(v).toFixed(2);
const count = (v: number) => (Math.abs(v - Math.round(v)) < 0.05 ? String(Math.round(v)) : v.toFixed(1));
const fromLog = (v: number) => Math.expm1(v);

const WORDS: { text: string; cut: (th: number) => string; now: (x: number) => string }[] = [
  { text: "steps taken", cut: (th) => count(fromLog(th)), now: (x) => count(fromLog(x)) },
  { text: "vectors scored", cut: (th) => count(fromLog(th)), now: (x) => count(fromLog(x)) },
  { text: "best score", cut: f3, now: f3 },
  { text: "10th best score", cut: f3, now: f3 },
  { text: "best − 10th best", cut: f3, now: f3 },
  { text: "10th − 100th best", cut: f3, now: f3 },
  { text: "next candidate − 10th best", cut: f3, now: f3 },
  { text: "next candidate − 100th best", cut: f3, now: f3 },
  { text: "steps since the top 10 changed", cut: (th) => count(fromLog(th)), now: (x) => count(fromLog(x)) },
  { text: "steps since the top 30 changed", cut: (th) => count(fromLog(th)), now: (x) => count(fromLog(x)) },
  { text: "share of the walk since the top 10 changed", cut: f2, now: f2 },
  { text: "share of the walk since the top 30 changed", cut: f2, now: f2 },
  { text: "rise of the 10th best over 2 checks", cut: f3, now: f3 },
  { text: "rise of the 10th best over 8 checks", cut: f3, now: f3 },
  { text: "rise of the 10th best over 32 checks", cut: f3, now: f3 },
  { text: "share of the top 100 within 0.02 of the 10th", cut: f2, now: f2 },
];

export function question(t: number, node: number, model: StopModel = MODEL): Question {
  const input = model.split[t][node];
  const th = model.threshold[t][node];
  const w = WORDS[input];
  return {
    text: w.text,
    cut: th === null ? "∞" : w.cut(th),
    now: (x: number[]) => w.now(x[input]),
  };
}

export const inputName = (i: number) => STOP_INPUTS[i].label;
