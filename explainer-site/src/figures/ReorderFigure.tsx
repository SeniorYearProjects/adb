import { useEffect, useMemo, useRef, useState, type MouseEvent } from "react";
import { Figure } from "../components/Figure";
import { Readout, Seg } from "../components/controls";
import { ADJ, BUILD } from "../data/real";
import { bin, clamp, easeInOut, fmt } from "../lib/format";
import { useCanvas, useInView, useWidth } from "../lib/hooks";
import { d2, mean, type P } from "../lib/points";
import { rng, shuffle } from "../lib/rng";
import { T, alpha } from "../lib/theme";
import { world, type World } from "../lib/world";
import { leafColor } from "./BuildFigures.palette";
import {
  GAP,
  PT_R,
  STACK_BELOW,
  Tip,
  bitLen,
  cellEdges,
  frameRect,
  localXY,
  makeGeo,
  pickPoint,
  traceCell,
  useDrawLoop,
  voronoi,
  type Cell,
} from "./BuildFigures.shared";

const COLS = 32;
const GUT = 30;
const SLIDE = 480;
const STAGGER = 120;
const DEFAULT_V = 5;

type Mode = "before" | "after";
const MODES = [
  { value: "before" as Mode, label: "Original rows" },
  { value: "after" as Mode, label: "After reordering" },
];

// Leaf order as in the build: split the leaf centres in two by 2-means
// (4 rounds, started from the two extremes along the main axis), recurse,
// and read the leaves off left to right.
function leafOrder(c: P[], ids: number[]): number[] {
  if (ids.length <= 1) return ids.slice();
  const mu = mean(ids.map((i) => c[i]));
  let sxx = 0;
  let sxy = 0;
  let syy = 0;
  for (const i of ids) {
    const dx = c[i].x - mu.x;
    const dy = c[i].y - mu.y;
    sxx += dx * dx;
    sxy += dx * dy;
    syy += dy * dy;
  }
  const th = 0.5 * Math.atan2(2 * sxy, sxx - syy);
  const proj = (i: number) => (c[i].x - mu.x) * Math.cos(th) + (c[i].y - mu.y) * Math.sin(th);
  let lo = ids[0];
  let hi = ids[0];
  for (const i of ids) {
    if (proj(i) < proj(lo)) lo = i;
    if (proj(i) > proj(hi)) hi = i;
  }
  let a = c[lo];
  let b = c[hi];
  let A: number[] = [];
  let B: number[] = [];
  for (let it = 0; it < 4; it++) {
    A = [];
    B = [];
    for (const i of ids) (d2(c[i], a) <= d2(c[i], b) ? A : B).push(i);
    if (!A.length || !B.length) break;
    a = mean(A.map((i) => c[i]));
    b = mean(B.map((i) => c[i]));
  }
  if (!A.length || !B.length) {
    const s = ids.slice().sort((i, j) => proj(i) - proj(j));
    A = s.slice(0, s.length >> 1);
    B = s.slice(s.length >> 1);
  }
  return [...leafOrder(c, A), ...leafOrder(c, B)];
}

type GapRow = { p: number; id: number; gap: number; up: boolean; bits: number };

// Neighbours above the node ascending, below descending, as gaps going outward.
function gapRows(v: number, id: Int32Array, nbrs: number[]) {
  const me = id[v];
  const up = nbrs.filter((u) => id[u] > me).sort((a, b) => id[a] - id[b]);
  const down = nbrs.filter((u) => id[u] < me).sort((a, b) => id[b] - id[a]);
  const rows: GapRow[] = [];
  let prev = me;
  for (const u of up) {
    const gp = id[u] - prev;
    rows.push({ p: u, id: id[u], gap: gp, up: true, bits: bitLen(gp) });
    prev = id[u];
  }
  prev = me;
  for (const u of down) {
    const gp = prev - id[u];
    rows.push({ p: u, id: id[u], gap: gp, up: false, bits: bitLen(gp) });
    prev = id[u];
  }
  return { rows, bits: rows.reduce((s, r) => s + r.bits, 0) };
}

type Numbering = { id: Int32Array; at: Int32Array; perGap: number; perList: number };
type Data = { wd: World; order: number[]; members: number[][]; cells: Cell[]; row: Int32Array; before: Numbering; after: Numbering };

let cached: Data | null = null;
function data(): Data {
  if (cached) return cached;
  const wd = world("main");
  const n = wd.pts.length;
  const L = wd.leafCentres.length;
  const order = leafOrder(
    wd.leafCentres,
    Array.from({ length: L }, (_, i) => i),
  );
  const rank = new Int32Array(L);
  order.forEach((l, r) => (rank[l] = r));
  const make = (at: number[]): Numbering => {
    const id = new Int32Array(n);
    at.forEach((p, j) => (id[p] = j));
    let bits = 0;
    let gaps = 0;
    for (let v = 0; v < n; v++) {
      const r = gapRows(v, id, wd.adj[v]);
      bits += r.bits;
      gaps += r.rows.length;
    }
    return { id, at: Int32Array.from(at), perGap: bits / Math.max(1, gaps), perList: bits / n };
  };
  const before = make(shuffle(Array.from({ length: n }, (_, i) => i), rng(7)));
  const after = make(
    Array.from({ length: n }, (_, i) => i).sort((a, b) => rank[wd.leafOf[a]] - rank[wd.leafOf[b]] || before.id[a] - before.id[b]),
  );
  const members: number[][] = Array.from({ length: L }, () => []);
  wd.leafOf.forEach((l, i) => members[l].push(i));
  cached = { wd, order, members, cells: voronoi(wd.leafCentres, 0, 0, wd.w, 1), row: before.id, before, after };
  return cached;
}

type Hover = { v: number; x: number; y: number; on: "plot" | "strip" };

export default function ReorderFigure({ n }: { n: string }) {
  const D = data();
  const { wd } = D;
  const pts = wd.pts;
  const N = pts.length;
  const ROWS = Math.ceil(N / COLS);

  const [mode, setMode] = useState<Mode>("before");
  const [pinned, setPinned] = useState(DEFAULT_V);
  const [hover, setHover] = useState<Hover | null>(null);
  const v = hover ? hover.v : pinned;
  const num = mode === "after" ? D.after : D.before;
  const other = mode === "after" ? D.before : D.after;

  const [vref, inView] = useInView<HTMLDivElement>({ margin: "0px 0px -15% 0px" });
  const [wref, bw] = useWidth<HTMLDivElement>(900);
  const stack = bw < STACK_BELOW;
  const leftW = stack ? bw : Math.round((bw - GAP) * 0.48);
  const rightW = stack ? bw : bw - GAP - leftW;
  const g = useMemo(() => makeGeo(leftW, wd.w), [leftW, wd.w]);
  const cell = clamp(Math.floor((rightW - GUT) / COLS), 6, 16);
  const SW = GUT + cell * COLS;
  const SH = ROWS * cell;
  const [pref, pctx] = useCanvas(g.W, g.H);
  const [sref, sctx] = useCanvas(SW, SH);

  // grid position (column, row) of every vector, animated between numberings
  const anim = useRef({
    init: false,
    fc: new Float32Array(N),
    fr: new Float32Array(N),
    tc: new Float32Array(N),
    tr: new Float32Array(N),
    delay: new Float32Array(N),
    t0: -1e9,
  });
  const posAt = (p: number, now: number) => {
    const a = anim.current;
    const e = easeInOut(clamp((now - a.t0 - a.delay[p]) / SLIDE, 0, 1));
    return { c: a.fc[p] + (a.tc[p] - a.fc[p]) * e, r: a.fr[p] + (a.tr[p] - a.fr[p]) * e };
  };

  const nb = wd.adj[v];

  const kick = useDrawLoop((now) => {
    const a = anim.current;
    const el = now - a.t0;

    // 2D view
    const c = pctx();
    if (c) {
      c.clearRect(0, 0, g.W, g.H);
      for (const cl of D.cells) {
        c.beginPath();
        traceCell(c, cl, g);
        c.fillStyle = leafColor(cl.site, 0.07);
        c.fill();
      }
      c.beginPath();
      for (const ed of cellEdges(D.cells)) {
        c.moveTo(g.X(ed.a.x), g.Y(ed.a.y));
        c.lineTo(g.X(ed.b.x), g.Y(ed.b.y));
      }
      c.strokeStyle = alpha(T.ink2, 0.14);
      c.lineWidth = 0.6;
      c.stroke();
      frameRect(c, g, wd.w);

      // the leaf order, as a path through the leaf centres
      const pathA = mode === "after" ? clamp(el / 600, 0, 1) : 1 - clamp(el / 300, 0, 1);
      if (pathA > 0.01) {
        c.beginPath();
        D.order.forEach((l, i) => {
          const q = wd.leafCentres[l];
          if (i === 0) c.moveTo(g.X(q.x), g.Y(q.y));
          else c.lineTo(g.X(q.x), g.Y(q.y));
        });
        c.strokeStyle = alpha(T.ink2, 0.42 * pathA);
        c.lineWidth = 1;
        c.setLineDash([3, 3]);
        c.stroke();
        c.setLineDash([]);
        const s0 = wd.leafCentres[D.order[0]];
        const s1 = wd.leafCentres[D.order[D.order.length - 1]];
        c.font = "500 10px 'IBM Plex Mono', monospace";
        c.fillStyle = alpha(T.ink2, pathA);
        c.fillText("ID 0", g.X(s0.x) + 6, g.Y(s0.y) - 6);
        c.fillText(`ID ${N - 1}`, g.X(s1.x) + 6, g.Y(s1.y) - 6);
      }

      D.members.forEach((ms, l) => {
        c.beginPath();
        for (const i of ms) {
          const x = g.X(pts[i].x);
          const y = g.Y(pts[i].y);
          c.moveTo(x + PT_R, y);
          c.arc(x, y, PT_R, 0, Math.PI * 2);
        }
        c.fillStyle = leafColor(l);
        c.fill();
      });

      const vx = g.X(pts[v].x);
      const vy = g.Y(pts[v].y);
      c.beginPath();
      for (const u of nb) {
        c.moveTo(vx, vy);
        c.lineTo(g.X(pts[u].x), g.Y(pts[u].y));
      }
      c.strokeStyle = T.blue;
      c.lineWidth = 1.2;
      c.stroke();
      c.beginPath();
      for (const u of nb) {
        const x = g.X(pts[u].x);
        const y = g.Y(pts[u].y);
        c.moveTo(x + 4.6, y);
        c.arc(x, y, 4.6, 0, Math.PI * 2);
      }
      c.lineWidth = 1.4;
      c.stroke();
      c.beginPath();
      c.arc(vx, vy, 4.6, 0, Math.PI * 2);
      c.fillStyle = T.paper2;
      c.fill();
      c.beginPath();
      c.arc(vx, vy, 3.5, 0, Math.PI * 2);
      c.fillStyle = T.ink;
      c.fill();
    }

    // ID strip
    const s = sctx();
    if (s) {
      s.clearRect(0, 0, SW, SH);
      s.font = "400 9.5px 'IBM Plex Mono', monospace";
      s.fillStyle = T.ink3;
      s.textAlign = "right";
      s.textBaseline = "middle";
      for (let r = 0; r < ROWS; r += 5) s.fillText(String(r * COLS), GUT - 6, r * cell + cell / 2);
      s.textAlign = "left";
      s.textBaseline = "alphabetic";
      D.members.forEach((ms, l) => {
        s.fillStyle = leafColor(l);
        for (const p of ms) {
          const q = posAt(p, now);
          s.fillRect(GUT + q.c * cell + 0.5, q.r * cell + 0.5, cell - 1, cell - 1);
        }
      });
      const box = (p: number, color: string) => {
        const q = posAt(p, now);
        const x = GUT + q.c * cell;
        const y = q.r * cell;
        s.strokeStyle = T.paper2;
        s.lineWidth = 3;
        s.strokeRect(x - 0.5, y - 0.5, cell + 1, cell + 1);
        s.strokeStyle = color;
        s.lineWidth = 1.5;
        s.strokeRect(x - 0.5, y - 0.5, cell + 1, cell + 1);
      };
      for (const u of nb) box(u, T.blue);
      box(v, T.ink);
    }
    return el < SLIDE + STAGGER + 650;
  });

  // retarget the strip whenever the numbering changes
  useEffect(() => {
    const a = anim.current;
    const now = performance.now();
    const ids = (mode === "after" ? D.after : D.before).id;
    for (let p = 0; p < N; p++) {
      if (a.init) {
        const q = posAt(p, now);
        a.fc[p] = q.c;
        a.fr[p] = q.r;
      }
      a.tc[p] = ids[p] % COLS;
      a.tr[p] = Math.floor(ids[p] / COLS);
      a.delay[p] = (STAGGER * ids[p]) / N;
      if (!a.init) {
        a.fc[p] = a.tc[p];
        a.fr[p] = a.tr[p];
      }
    }
    a.t0 = a.init ? now : -1e9;
    a.init = true;
    kick();
  }, [mode]);

  useEffect(() => {
    kick();
  });

  const started = useRef(false);
  useEffect(() => {
    if (!inView || started.current) return;
    const id = window.setTimeout(() => {
      if (started.current) return;
      started.current = true;
      setMode("after");
    }, 700);
    return () => window.clearTimeout(id);
  }, [inView]);

  const choose = (m: Mode) => {
    started.current = true;
    setMode(m);
  };

  const plotHit = (e: MouseEvent<HTMLDivElement>): Hover | null => {
    const { x, y } = localXY(e);
    const p = pickPoint(pts, g, x, y, 14);
    return p >= 0 ? { v: p, x: g.X(pts[p].x), y: g.Y(pts[p].y), on: "plot" } : null;
  };
  const stripHit = (e: MouseEvent<HTMLDivElement>): Hover | null => {
    const { x, y } = localXY(e);
    const col = Math.floor((x - GUT) / cell);
    const row = Math.floor(y / cell);
    const j = row * COLS + col;
    if (col < 0 || col >= COLS || row < 0 || j >= N) return null;
    return { v: num.at[j], x: GUT + col * cell + cell, y: row * cell + cell / 2, on: "strip" };
  };
  const pin = (h: Hover | null) => {
    if (h) setPinned(h.v);
  };

  const gaps = useMemo(() => gapRows(v, num.id, nb), [v, num, nb]);
  const otherBits = useMemo(() => gapRows(v, other.id, nb).bits, [v, other, nb]);
  const maxPerGap = Math.max(D.before.perGap, D.after.perGap);

  const tipText = (p: number) => (
    <>
      ID <b>{num.id[p]}</b>
      {mode === "after" && (
        <>
          {" "}
          (was row <b>{D.row[p]}</b>)
        </>
      )}{" "}
      · leaf <b>{wd.leafOf[p]}</b> · {wd.adj[p].length} links
    </>
  );

  const table = (
    <div className="bf-block">
      <span className="bf-label">
        Neighbour list of ID {num.id[v]} ({mode === "after" ? "after reordering" : "original rows"})
      </span>
      <table className="bf-table">
        <thead>
          <tr>
            <th />
            <th>ID</th>
            <th>gap</th>
            <th>binary</th>
            <th>bits</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>node</td>
            <td style={{ color: T.ink }}>{num.id[v]}</td>
            <td />
            <td />
            <td />
          </tr>
          {gaps.rows.map((r, i) => {
            const first = i === 0 || gaps.rows[i - 1].up !== r.up;
            return (
              <tr key={r.p}>
                <td>{first ? (r.up ? "above" : "below") : ""}</td>
                <td style={{ color: T.blue }}>{r.id}</td>
                <td>{r.gap}</td>
                <td>{bin(r.gap, 1)}</td>
                <td>{r.bits}</td>
              </tr>
            );
          })}
          <tr className="sum">
            <td>total</td>
            <td />
            <td />
            <td />
            <td>{gaps.bits}</td>
          </tr>
        </tbody>
      </table>
      <div className="bf-muted" style={{ marginTop: 6 }}>
        {mode === "after" ? "In the original rows" : "After reordering"} the same list needs{" "}
        <span className="bf-mono">{otherBits}</span> bits.
      </div>
    </div>
  );

  const summary = (
    <div className="bf-block">
      <span className="bf-label">Bits per gap, all {N} vectors</span>
      {MODES.map((m) => {
        const s = m.value === "after" ? D.after : D.before;
        const on = m.value === mode;
        return (
          <button
            key={m.value}
            type="button"
            className={`bf-rowbtn ${on ? "on" : ""}`}
            style={{ gridTemplateColumns: "118px 1fr 40px" }}
            onClick={() => choose(m.value)}
          >
            <span>{m.label}</span>
            <span style={{ height: 6, background: T.paper3, position: "relative" }}>
              <span
                style={{
                  position: "absolute",
                  left: 0,
                  top: 0,
                  bottom: 0,
                  width: `${(100 * s.perGap) / maxPerGap}%`,
                  background: on ? T.ink2 : T.ink4,
                  transition: "background 0.2s",
                }}
              />
            </span>
            <span className="bf-mono" style={{ textAlign: "right" }}>
              {fmt(s.perGap, 2)}
            </span>
          </button>
        );
      })}
      <div className="bf-muted" style={{ marginTop: 4 }}>
        per list: <span className="bf-mono">{fmt(D.before.perList, 1)}</span> bits in the original rows,{" "}
        <span className="bf-mono">{fmt(D.after.perList, 1)}</span> after reordering
      </div>
    </div>
  );

  return (
    <Figure
      n={n}
      title="Renumbering"
      hint="hover or click a point"
      controls={
        <>
          <Seg value={mode} options={MODES} onChange={choose} />
          <Readout>
            ID {num.id[v]}: <b>{gaps.bits}</b> bits for {gaps.rows.length} gaps · average over all vectors{" "}
            <b>{fmt(num.perGap, 2)}</b> bits per gap
          </Readout>
        </>
      }
      caption={
        <>
          {N} points in 2D coloured by leaf; on the right each square is one ID, {COLS} per row. Switch the numbering
          and hover or click a point: after reordering its neighbours (blue) get IDs close to its own, so the gaps
          between them need fewer bits. In the real index this turns a {BUILD.degree * 4}-byte list into{" "}
          <b>{fmt(ADJ.avgListBytes, 1)} bytes</b> on average.
        </>
      }
    >
      <div ref={vref}>
        <div ref={wref} className={`bf-layout ${stack ? "stack" : ""}`}>
          <div style={{ width: leftW, flex: "none" }}>
            <span className="bf-label">2D view, coloured by leaf</span>
            <div
              className="bf-plot"
              style={{ width: g.W, height: g.H, cursor: "pointer" }}
              onPointerMove={(e) => setHover(plotHit(e))}
              onPointerLeave={() => setHover(null)}
              onClick={(e) => pin(plotHit(e))}
            >
              <canvas ref={pref} />
              {hover && hover.on === "plot" && (
                <Tip x={hover.x} y={hover.y} W={g.W}>
                  {tipText(hover.v)}
                </Tip>
              )}
            </div>
            {!stack && summary}
          </div>
          <div style={{ width: rightW, flex: "none" }}>
            <span className="bf-label">
              IDs 0–{N - 1} in order, {COLS} per row
            </span>
            <div
              className="bf-plot"
              style={{ width: SW, height: SH, cursor: "pointer" }}
              onPointerMove={(e) => setHover(stripHit(e))}
              onPointerLeave={() => setHover(null)}
              onClick={(e) => pin(stripHit(e))}
            >
              <canvas ref={sref} />
              {hover && hover.on === "strip" && (
                <Tip x={hover.x} y={hover.y} W={SW}>
                  {tipText(hover.v)}
                </Tip>
              )}
            </div>
            <div className="bf-side" style={{ marginTop: 14 }}>
              {table}
              {stack && summary}
            </div>
          </div>
        </div>
      </div>
    </Figure>
  );
}
