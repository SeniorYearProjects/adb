import { useCallback, useEffect, useRef, type ReactNode } from "react";
import type { P } from "../lib/points";
import { T } from "../lib/theme";
import "./BuildFigures.style.css";

// Drawing rules shared by the chapter 3 figures, so the toy database looks the
// same from figure to figure: point size, frame, hairlines, tooltips.
export const PT_R = 2.4;
export const PAD = 10;
export const STACK_BELOW = 720;
export const GAP = 28;

export type Geo = {
  W: number;
  H: number;
  s: number;
  X: (x: number) => number;
  Y: (y: number) => number;
  inv: (px: number, py: number) => P;
};

// The world box [0, worldW] × [0, 1] drawn into a plot W px wide, aspect kept.
export function makeGeo(W: number, worldW: number, pad = PAD): Geo {
  const w = Math.max(160, Math.round(W));
  const s = (w - 2 * pad) / worldW;
  return {
    W: w,
    H: Math.round(s + 2 * pad),
    s,
    X: (x) => pad + x * s,
    Y: (y) => pad + y * s,
    inv: (px, py) => ({ x: (px - pad) / s, y: (py - pad) / s }),
  };
}

// Plot on the left and a side panel on the right; stacked on narrow screens.
export function plotLayout(bodyW: number, sideW = 214, maxPlot = 780) {
  const stack = bodyW < STACK_BELOW;
  const plotW = stack ? bodyW : Math.min(maxPlot, bodyW - sideW - GAP);
  return { stack, plotW, sideW: stack ? bodyW : bodyW - plotW - GAP };
}

export function pickPoint(pts: P[], g: Geo, px: number, py: number, maxPx = 14): number {
  let best = -1;
  let bd = maxPx * maxPx;
  for (let i = 0; i < pts.length; i++) {
    const dx = g.X(pts[i].x) - px;
    const dy = g.Y(pts[i].y) - py;
    const d = dx * dx + dy * dy;
    if (d < bd) {
      bd = d;
      best = i;
    }
  }
  return best;
}

export function localXY(e: { clientX: number; clientY: number; currentTarget: Element }) {
  const r = e.currentTarget.getBoundingClientRect();
  return { x: e.clientX - r.left, y: e.clientY - r.top };
}

// Redraws a canvas on the next animation frame. `draw` returns true while it
// still animates; call the returned kick() whenever something changed.
export function useDrawLoop(draw: (now: number) => boolean) {
  const drawRef = useRef(draw);
  drawRef.current = draw;
  const raf = useRef(0);
  const kick = useCallback(() => {
    if (raf.current) return;
    const tick = (now: number) => {
      raf.current = 0;
      if (drawRef.current(now)) raf.current = requestAnimationFrame(tick);
    };
    raf.current = requestAnimationFrame(tick);
  }, []);
  useEffect(
    () => () => {
      cancelAnimationFrame(raf.current);
      raf.current = 0;
    },
    [],
  );
  return kick;
}

// ---------- Voronoi cells by clipping half-planes ----------

// tags[k] = the other site whose bisector made the edge poly[k] → poly[k + 1]
// (-1 for the box).
export type Cell = { site: number; poly: P[]; tags: number[] };

function clip(poly: P[], tags: number[], nx: number, ny: number, c: number, tag: number) {
  const out: P[] = [];
  const outT: number[] = [];
  const m = poly.length;
  for (let k = 0; k < m; k++) {
    const a = poly[k];
    const b = poly[(k + 1) % m];
    const fa = nx * a.x + ny * a.y - c;
    const fb = nx * b.x + ny * b.y - c;
    const cut = () => {
      const t = fa / (fa - fb);
      return { x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t };
    };
    if (fa <= 0) {
      out.push(a);
      outT.push(tags[k]);
      if (fb > 0) {
        out.push(cut());
        outT.push(tag);
      }
    } else if (fb <= 0) {
      out.push(cut());
      outT.push(tags[k]);
    }
  }
  return { poly: out, tags: outT };
}

export function voronoi(sites: P[], x0: number, y0: number, x1: number, y1: number): Cell[] {
  return sites.map((c, i) => {
    let poly: P[] = [
      { x: x0, y: y0 },
      { x: x1, y: y0 },
      { x: x1, y: y1 },
      { x: x0, y: y1 },
    ];
    let tags = [-1, -1, -1, -1];
    for (let j = 0; j < sites.length && poly.length; j++) {
      if (j === i) continue;
      const o = sites[j];
      const nx = o.x - c.x;
      const ny = o.y - c.y;
      if (nx * nx + ny * ny < 1e-14) continue;
      const r = clip(poly, tags, nx, ny, (nx * (o.x + c.x) + ny * (o.y + c.y)) / 2, j);
      poly = r.poly;
      tags = r.tags;
    }
    return { site: i, poly, tags };
  });
}

// Every border between two cells once.
export function cellEdges(cells: Cell[]): { a: P; b: P; i: number; j: number }[] {
  const out: { a: P; b: P; i: number; j: number }[] = [];
  for (const c of cells) {
    const p = c.poly;
    for (let k = 0; k < p.length; k++) {
      const j = c.tags[k];
      if (j < 0 || j < c.site) continue;
      out.push({ a: p[k], b: p[(k + 1) % p.length], i: c.site, j });
    }
  }
  return out;
}

export function traceCell(ctx: CanvasRenderingContext2D, cell: Cell, g: Geo) {
  const p = cell.poly;
  if (p.length < 3) return;
  ctx.moveTo(g.X(p[0].x), g.Y(p[0].y));
  for (let k = 1; k < p.length; k++) ctx.lineTo(g.X(p[k].x), g.Y(p[k].y));
  ctx.closePath();
}

export function cellD(cell: Cell, g: Geo): string {
  if (cell.poly.length < 3) return "";
  return "M" + cell.poly.map((q) => `${g.X(q.x).toFixed(1)},${g.Y(q.y).toFixed(1)}`).join("L") + "Z";
}

// ---------- marks ----------

export function frameRect(ctx: CanvasRenderingContext2D, g: Geo, worldW: number) {
  ctx.strokeStyle = T.line;
  ctx.lineWidth = 1;
  ctx.strokeRect(Math.round(g.X(0)) + 0.5, Math.round(g.Y(0)) + 0.5, Math.round(worldW * g.s) - 1, Math.round(g.s) - 1);
}

// A leaf centre: a small cross with a paper-coloured knockout under it.
export function drawCross(ctx: CanvasRenderingContext2D, x: number, y: number, color: string = T.ink, arm = 4.5, lw = 1.5) {
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(x - arm, y);
  ctx.lineTo(x + arm, y);
  ctx.moveTo(x, y - arm);
  ctx.lineTo(x, y + arm);
  ctx.strokeStyle = T.paper2;
  ctx.lineWidth = lw + 2.4;
  ctx.stroke();
  ctx.strokeStyle = color;
  ctx.lineWidth = lw;
  ctx.stroke();
}

export function Cross({ x, y, color = T.ink, arm = 4.5, width = 1.5, opacity = 1 }: { x: number; y: number; color?: string; arm?: number; width?: number; opacity?: number }) {
  const d = `M${(x - arm).toFixed(1)},${y.toFixed(1)}H${(x + arm).toFixed(1)}M${x.toFixed(1)},${(y - arm).toFixed(1)}V${(y + arm).toFixed(1)}`;
  return (
    <g style={{ opacity, transition: "opacity 450ms ease-out" }}>
      <path d={d} stroke={T.paper2} strokeWidth={width + 2.4} strokeLinecap="round" fill="none" />
      <path d={d} stroke={color} strokeWidth={width} strokeLinecap="round" fill="none" />
    </g>
  );
}

// Small label box next to a mark; flips to the left near the right edge.
export function Tip({ x, y, W, children }: { x: number; y: number; W: number; children: ReactNode }) {
  const left = x > W - 210;
  return (
    <div
      className="bf-tip"
      style={{ left: x, top: y, transform: left ? "translate(calc(-100% - 12px), -50%)" : "translate(12px, -50%)" }}
    >
      {children}
    </div>
  );
}

export const bitLen = (v: number) => (v <= 0 ? 0 : 32 - Math.clz32(v));
