// Toy data for the refine-and-rerank figure: 36 candidates left by a walk,
// pushed down the same ladder as vec_db._rerank (refine_set, boundary_split,
// int8 -> int8 + residual -> float32 row, ties to the lower database row).
import { gauss, rng } from "../lib/rng";

export const TOP_K = 10;
export const REFINE_MARGIN = 0.1; // REFINE_MARGIN for L < 1000
export const RERANK_MARGIN = 0.01; // error allowed for a refined score
export const INT8_MARGIN = 0.005; // error allowed for an int8 score
export const FINE_SLACK = 1e-6;
export const FINE_BOUND = 0.0004; // this toy query's bound from fine_scores
export const NAV_HALF = REFINE_MARGIN / 2;

export const SIZE = { residual: 16, idmap: 4, int8: 64, int8res: 64, row: 256 };

// estimate levels: navigation code, + residual code, int8 copy, int8 + int8 residual, float32 row
export type Level = 0 | 1 | 2 | 3 | 4;
export const LEVEL_NAME = ["navigation code", "+ residual code", "int8 copy", "int8 + int8 residual", "float32 row"];
export const LEVEL_MARGIN = [NAV_HALF, RERANK_MARGIN, INT8_MARGIN, FINE_BOUND + FINE_SLACK, 0];

export type Cand = {
  i: number; // rank by true cosine
  s: number; // true cosine (what the float32 row gives)
  est: [number, number, number, number, number];
  id: number; // index ID
  row: number; // database row
};

// true cosine scores, best first; 9 and 10 are the same vector stored twice
const TRUE = [
  0.8612, 0.8534, 0.8468, 0.8379, 0.8318, 0.8274, 0.8247, 0.8231, 0.8214, 0.8193, 0.8193, 0.8172, 0.8151, 0.8122,
  0.8086, 0.8049, 0.8011, 0.7968, 0.7921, 0.7866, 0.7804, 0.7737, 0.7661, 0.758, 0.7497, 0.7413, 0.7336, 0.7262,
  0.7188, 0.7106, 0.7031, 0.6955, 0.6872, 0.6794, 0.6703, 0.6611,
];
export const DUP = [9, 10] as const;

const clip = (x: number, m: number) => Math.max(-m, Math.min(m, x));

export function makeCands(seed: number): Cand[] {
  const r = rng(seed);
  const cands = TRUE.map((s, i): Cand => {
    const nav = s + clip(gauss(r) * 0.02, 0.05);
    const ref = s + clip(gauss(r) * 0.006, 0.009);
    const i8 = s + clip(gauss(r) * 0.0015, 0.003);
    const fine = s + (r() * 2 - 1) * FINE_BOUND;
    return { i, s, est: [nav, ref, i8, fine, s], id: 0, row: 1_000_000 + Math.floor(r() * 18_900_000) };
  });
  // index IDs follow the leaf order, so near vectors get near IDs; a stored
  // duplicate sits right next to its twin
  const base = 4_810_000 + Math.floor(r() * 9000);
  const ids = cands.map((_, i) => base + Math.floor(r() * 60_000) + i * 17);
  cands.forEach((c, i) => (c.id = ids[i]));
  const [a, b] = DUP;
  cands[b].est = [...cands[a].est];
  cands[b].id = cands[a].id + 1;
  return cands;
}

// np.argsort(-scores, kind="stable")
function order(scores: number[]) {
  return scores.map((_, j) => j).sort((x, y) => scores[y] - scores[x] || x - y);
}

// vecsearch.search.boundary_split: positions (into `scores`) that are surely in
// the top k, and the ones we can't tell yet; the rest are out
export function boundarySplit(scores: number[], k: number, margin: number) {
  const n = scores.length;
  if (n <= k) return { inside: scores.map((_, j) => j), unsure: [] as number[], kth: NaN, next: NaN };
  const o = order(scores);
  const s = o.map((j) => scores[j]);
  const kth = s[k - 1];
  const next = s[k];
  const inside: number[] = [];
  const unsureTop: number[] = [];
  const unsureRest: number[] = [];
  o.forEach((j, r) => {
    if (r < k) (s[r] > next + 2 * margin ? inside : unsureTop).push(j);
    else if (s[r] >= kth - 2 * margin) unsureRest.push(j);
  });
  return { inside, unsure: [...unsureTop, ...unsureRest], kth, next };
}

export type Verdict = "in" | "out" | "unsure" | "far";
export type Split = { level: Level; read: number[]; k: number; margin: number; kth: number; next: number; inside: number[]; unsure: number[]; out: number[] };

export type Ladder = {
  cands: Cand[];
  navKth: number;
  refined: number[];
  far: number[];
  splits: Split[]; // levels 1, 2, 3
  mapped: number[]; // IDs looked up in id_map.u32
  exact: { read: number[]; need: number; taken: number[]; left: number[] };
  result: { c: number; score: number; level: Level }[];
};

export function runLadder(cands: Cand[], width = 136): Ladder {
  const all = cands.map((c) => c.i);
  const nav = (c: number) => cands[c].est[0];

  // refine_set: the 1.5 L best navigation scores, only those near the 10th
  const top = order(all.map(nav))
    .slice(0, Math.max(TOP_K, Math.ceil(1.5 * width)))
    .map((j) => all[j]);
  const navKth = top.map(nav).sort((x, y) => y - x)[TOP_K - 1];
  const refined = top.filter((c) => nav(c) >= navKth - REFINE_MARGIN);
  const far = all.filter((c) => !refined.includes(c));

  const splits: Split[] = [];
  const found: { c: number; score: number; level: Level }[] = [];
  const split = (level: Level, set: number[], k: number, margin: number) => {
    const scores = set.map((c) => cands[c].est[level]);
    const res = boundarySplit(scores, k, margin);
    const inside = res.inside.map((j) => set[j]);
    const unsure = res.unsure.map((j) => set[j]);
    const out = set.filter((c) => !inside.includes(c) && !unsure.includes(c));
    splits.push({ level, read: set.slice(), k, margin, kth: res.kth, next: res.next, inside, unsure, out });
    for (const c of inside) found.push({ c, score: cands[c].est[level], level });
    return unsure;
  };

  // refined scores in index ID order (vec_db sorts the kept IDs)
  const byId = refined.slice().sort((x, y) => cands[x].id - cands[y].id);
  let unsure = split(1, byId, TOP_K, RERANK_MARGIN);
  const mapped = [...splits[0].inside, ...unsure];
  let need = TOP_K - splits[0].inside.length;
  // int8 reads go in database row order
  unsure = unsure.slice().sort((x, y) => cands[x].row - cands[y].row);
  unsure = split(2, unsure, need, INT8_MARGIN);
  need -= splits[1].inside.length;
  unsure = split(3, unsure, need, FINE_BOUND + FINE_SLACK);
  need -= splits[2].inside.length;

  // float32 rows for what is left; best `need`, ties to the lower row
  const read = unsure.slice().sort((x, y) => cands[x].row - cands[y].row);
  const ranked = read.slice().sort((x, y) => cands[y].s - cands[x].s || cands[x].row - cands[y].row);
  const taken = ranked.slice(0, Math.max(0, need));
  const left = ranked.slice(Math.max(0, need));
  for (const c of taken) found.push({ c, score: cands[c].s, level: 4 });

  // the answer: by score, ties to the lower row
  const result = found
    .slice()
    .sort((x, y) => y.score - x.score || cands[x.c].row - cands[y.c].row)
    .slice(0, TOP_K);
  return { cands, navKth, refined, far, splits, mapped, exact: { read, need, taken, left }, result };
}

export const SEED = 22;
export const ladder = runLadder(makeCands(SEED));
export const cands = ladder.cands;
export const N = cands.length;

// ---------- what each stage of the figure shows ----------
export const STAGES = ["After the walk", "Refine", "Int8 copy", "Int8 residual", "float32 row", "Top 10"] as const;
export const LAST = STAGES.length - 1;

export type View = {
  level: Level[]; // estimate level reached, per candidate
  verdict: (Verdict | "answer" | "rest")[];
  active: boolean[]; // read something at this stage
  slot: number[]; // row position, by current estimate
  band: { lo: number; hi: number; kth: number; next: number; m: number; k: number } | null;
  dom: [number, number];
};

export const est = (c: number, v: View) => cands[c].est[v.level[c]];

function buildViews(): View[] {
  const L = ladder;
  const views: View[] = [];
  const [s1, s2, s3] = L.splits;
  const final = new Map(L.result.map((r) => [r.c, r]));
  for (let t = 0; t <= LAST; t++) {
    const level: Level[] = cands.map(() => 0);
    const verdict: View["verdict"] = cands.map(() => "unsure");
    const active = cands.map(() => false);
    const mark = (s: Split, at: number) => {
      if (t < at) return;
      for (const c of s.read) {
        level[c] = s.level;
        active[c] = t === at;
      }
      for (const c of s.inside) verdict[c] = "in";
      for (const c of s.out) verdict[c] = "out";
      for (const c of s.unsure) verdict[c] = "unsure";
    };
    for (const c of L.far) verdict[c] = t === 0 ? "out" : "far";
    mark(s1, 1);
    mark(s2, 2);
    mark(s3, 3);
    if (t >= 4) {
      for (const c of L.exact.read) {
        level[c] = 4;
        active[c] = t === 4;
      }
      for (const c of L.exact.taken) verdict[c] = "in";
      for (const c of L.exact.left) verdict[c] = "out";
    }
    if (t === LAST) cands.forEach((_, c) => (verdict[c] = final.has(c) ? "answer" : "rest"));

    const e = (c: number) => cands[c].est[level[c]];
    const rank = cands
      .map((_, c) => c)
      .sort((x, y) => {
        if (t === LAST) {
          const fx = final.get(x);
          const fy = final.get(y);
          if (fx && fy) return fy.score - fx.score || cands[x].row - cands[y].row;
          if (fx || fy) return fx ? -1 : 1;
        }
        return e(y) - e(x) || cands[x].row - cands[y].row;
      });
    const slot = cands.map(() => 0);
    rank.forEach((c, j) => (slot[c] = j));

    let band: View["band"] = null;
    if (t === 0) {
      const nav = cands.map((c) => c.est[0]).sort((x, y) => y - x);
      band = { lo: nav[TOP_K - 1] - NAV_HALF, hi: nav[TOP_K] + NAV_HALF, kth: nav[TOP_K - 1], next: nav[TOP_K], m: NAV_HALF, k: TOP_K };
    } else if (t <= 3) {
      const s = L.splits[t - 1];
      if (Number.isFinite(s.kth) && Number.isFinite(s.next))
        band = { lo: s.kth - s.margin, hi: s.next + s.margin, kth: s.kth, next: s.next, m: s.margin, k: s.k };
    } else if (t === 4) {
      const ex = L.exact.read.map((c) => cands[c].s).sort((x, y) => y - x);
      const need = L.exact.need;
      if (need >= 1 && ex.length > need)
        band = { lo: ex[need - 1], hi: ex[need], kth: ex[need - 1], next: ex[need], m: 0, k: need };
    }
    views.push({ level, verdict, active, slot, band, dom: [0, 1] });
  }

  // x range per stage: the whole list, then zoomed on the boundary
  const span = (cs: number[], lv: (c: number) => Level, pad: number, unit: number): [number, number] => {
    let lo = Infinity;
    let hi = -Infinity;
    for (const c of cs) {
      const l = lv(c);
      const m = LEVEL_MARGIN[l];
      lo = Math.min(lo, cands[c].est[l] - m);
      hi = Math.max(hi, cands[c].est[l] + m);
    }
    return [Math.floor((lo - pad) / unit) * unit, Math.ceil((hi + pad) / unit) * unit];
  };
  const everyone = cands.map((_, c) => c);
  const full = span(everyone, () => 0, 0.005, 0.02);
  views[0].dom = full;
  views[1].dom = full;
  views[2].dom = span(s2.read, () => 1, 0.002, 0.005);
  views[3].dom = span(s3.read, () => 2, 0.0005, 0.001);
  views[4].dom = views[3].dom;
  views[5].dom = span(
    L.result.map((r) => r.c),
    (c) => views[5].level[c],
    0.004,
    0.01,
  );
  return views;
}

export const VIEWS = buildViews();

// the stage at which each candidate's fate was settled (0 = too far to refine)
export const DECIDED: number[] = cands.map((_, c) => {
  if (ladder.far.includes(c)) return 0;
  for (let j = 0; j < 3; j++) {
    const s = ladder.splits[j];
    if (s.inside.includes(c) || s.out.includes(c)) return j + 1;
  }
  return 4;
});

export const ANSWER = ladder.result;

// reads per stage in this toy, as the table counts them
export const TOY_READS = {
  refine: ladder.refined.length,
  idmap: ladder.mapped.length,
  int8: ladder.splits[1].read.length,
  int8res: ladder.splits[2].read.length,
  row: ladder.exact.read.length,
};
