import { useEffect, useMemo, useRef, useState, type MouseEvent, type ReactNode } from "react";
import { Figure } from "../components/Figure";
import { ResetButton, Slider } from "../components/controls";
import { BUILD, DB } from "../data/real";
import { clamp, easeOut, fmt, pct } from "../lib/format";
import { useCanvas, useInView, useWidth } from "../lib/hooks";
import { d2, dist } from "../lib/points";
import { T, alpha } from "../lib/theme";
import { world } from "../lib/world";
import {
  PT_R,
  Tip,
  cellEdges,
  drawCross,
  frameRect,
  localXY,
  makeGeo,
  pickPoint,
  plotLayout,
  traceCell,
  useDrawLoop,
  voronoi,
} from "./BuildFigures.shared";

const DEFAULT_V = 425; // 3 leaves find 11 of its 12 true neighbours, 4 leaves find all 12
const LINE_START = 220;
const LINE_SPREAD = 620;
const LINE_GROW = 240;
const KEPT_AT = 1020;
const MISSED_AT = 1180;
const DONE = 1500;

let cells: ReturnType<typeof voronoi> | null = null;
function leafCells() {
  if (!cells) {
    const wd = world("main");
    cells = voronoi(wd.leafCentres, 0, 0, wd.w, 1);
  }
  return cells;
}

export default function CandidatesFigure({ n }: { n: string }) {
  const wd = world("main");
  const pts = wd.pts;
  const N = pts.length;
  const cl = leafCells();
  const edges = useMemo(() => cellEdges(cl), [cl]);

  const [v, setV] = useState(DEFAULT_V);
  const [nl, setNl] = useState(3);
  const [K, setK] = useState(12);
  const [hover, setHover] = useState(-1);

  const [vref, inView] = useInView<HTMLDivElement>({ margin: "0px 0px -15% 0px" });
  const [wref, bw] = useWidth<HTMLDivElement>(900);
  const { stack, plotW, sideW } = plotLayout(bw, 224);
  const g = useMemo(() => makeGeo(plotW, wd.w), [plotW, wd.w]);
  const [cref, ctx] = useCanvas(g.W, g.H);

  const sel = useMemo(() => {
    const p = pts[v];
    const leafRank = wd.leafCentres
      .map((c, l) => ({ l, d: d2(c, p) }))
      .sort((a, b) => a.d - b.d)
      .map((x) => x.l);
    const chosen = leafRank.slice(0, nl);
    const chosenSet = new Set(chosen);
    const byDist = (a: number, b: number) => d2(pts[a], p) - d2(pts[b], p);
    const compared: number[] = [];
    for (let i = 0; i < N; i++) if (i !== v && chosenSet.has(wd.leafOf[i])) compared.push(i);
    compared.sort(byDist);
    const all = Array.from({ length: N }, (_, i) => i)
      .filter((i) => i !== v)
      .sort(byDist);
    const kept = compared.slice(0, K);
    const keptSet = new Set(kept);
    const truth = all.slice(0, K);
    const missed = truth.filter((t) => !keptSet.has(t));
    const comparedRank = new Map<number, number>(compared.map((q, i) => [q, i + 1]));
    const trueRank = new Int32Array(N);
    all.forEach((q, i) => (trueRank[q] = i + 1));
    return { chosen, chosenSet, compared, kept, keptSet, missed, missedSet: new Set(missed), comparedRank, trueRank };
  }, [pts, wd, N, v, nl, K]);

  const t0 = useRef(-1e9);

  const kick = useDrawLoop((now) => {
    const c = ctx();
    if (!c) return false;
    const el = now - t0.current;
    c.clearRect(0, 0, g.W, g.H);

    for (const l of sel.chosen) {
      c.beginPath();
      traceCell(c, cl[l], g);
      c.fillStyle = alpha(T.ink, 0.045);
      c.fill();
    }
    c.beginPath();
    for (const ed of edges) {
      c.moveTo(g.X(ed.a.x), g.Y(ed.a.y));
      c.lineTo(g.X(ed.b.x), g.Y(ed.b.y));
    }
    c.strokeStyle = alpha(T.ink2, 0.16);
    c.lineWidth = 0.6;
    c.stroke();
    c.beginPath();
    for (const l of sel.chosen) traceCell(c, cl[l], g);
    c.strokeStyle = alpha(T.ink2, 0.45);
    c.lineWidth = 0.9;
    c.stroke();
    frameRect(c, g, wd.w);

    const vx = g.X(pts[v].x);
    const vy = g.Y(pts[v].y);

    // step 1: the nearest leaf centres
    const cA = clamp(el / 250, 0, 1);
    c.beginPath();
    for (const l of sel.chosen) {
      c.moveTo(vx, vy);
      c.lineTo(g.X(wd.leafCentres[l].x), g.Y(wd.leafCentres[l].y));
    }
    c.setLineDash([3, 3]);
    c.strokeStyle = alpha(T.ink2, 0.55 * cA);
    c.lineWidth = 1;
    c.stroke();
    c.setLineDash([]);

    // step 2: one comparison per member of those leaves
    const C = sel.compared.length;
    c.beginPath();
    sel.compared.forEach((q, r) => {
      const start = LINE_START + (C > 1 ? (r / (C - 1)) * LINE_SPREAD : 0);
      const t = clamp((el - start) / LINE_GROW, 0, 1);
      if (t <= 0) return;
      const e = easeOut(t);
      c.moveTo(vx, vy);
      c.lineTo(vx + (g.X(pts[q].x) - vx) * e, vy + (g.Y(pts[q].y) - vy) * e);
    });
    c.strokeStyle = alpha(T.ink2, 0.22);
    c.lineWidth = 0.6;
    c.stroke();

    c.beginPath();
    for (let i = 0; i < N; i++) {
      if (i === v || sel.chosenSet.has(wd.leafOf[i])) continue;
      const x = g.X(pts[i].x);
      const y = g.Y(pts[i].y);
      c.moveTo(x + PT_R, y);
      c.arc(x, y, PT_R, 0, Math.PI * 2);
    }
    c.fillStyle = alpha(T.ink3, 0.3);
    c.fill();
    c.beginPath();
    for (const i of sel.compared) {
      const x = g.X(pts[i].x);
      const y = g.Y(pts[i].y);
      c.moveTo(x + PT_R, y);
      c.arc(x, y, PT_R, 0, Math.PI * 2);
    }
    c.fillStyle = T.ink2;
    c.fill();

    // step 3: keep the best K
    const kA = clamp((el - KEPT_AT) / 300, 0, 1);
    if (kA > 0) {
      c.beginPath();
      for (const i of sel.kept) {
        const x = g.X(pts[i].x);
        const y = g.Y(pts[i].y);
        c.moveTo(x + PT_R + 0.7, y);
        c.arc(x, y, PT_R + 0.7, 0, Math.PI * 2);
      }
      c.fillStyle = alpha(T.ochre, kA);
      c.fill();
    }
    const mA = clamp((el - MISSED_AT) / 300, 0, 1);
    if (mA > 0 && sel.missed.length) {
      c.beginPath();
      for (const i of sel.missed) {
        const x = g.X(pts[i].x);
        const y = g.Y(pts[i].y);
        c.moveTo(x + 5, y);
        c.arc(x, y, 5, 0, Math.PI * 2);
      }
      c.strokeStyle = alpha(T.red, mA);
      c.lineWidth = 1.3;
      c.stroke();
    }

    wd.leafCentres.forEach((q, l) => {
      if (!sel.chosenSet.has(l)) drawCross(c, g.X(q.x), g.Y(q.y), alpha(T.ink3, 0.5), 3.2, 1);
    });
    c.font = "500 10px 'IBM Plex Mono', monospace";
    sel.chosen.forEach((l, r) => {
      const q = wd.leafCentres[l];
      drawCross(c, g.X(q.x), g.Y(q.y), T.ink);
      c.fillStyle = alpha(T.ink, cA);
      c.fillText(String(r + 1), g.X(q.x) + 6, g.Y(q.y) - 5);
    });

    c.beginPath();
    c.arc(vx, vy, 4.8, 0, Math.PI * 2);
    c.fillStyle = T.paper2;
    c.fill();
    c.beginPath();
    c.arc(vx, vy, 3.8, 0, Math.PI * 2);
    c.fillStyle = T.red;
    c.fill();
    return el < DONE;
  });

  useEffect(() => {
    kick();
  });

  // replay the comparisons when the vector or the number of leaves changes
  const started = useRef(false);
  useEffect(() => {
    if (!started.current) return;
    t0.current = performance.now();
    kick();
  }, [v, nl, kick]);
  useEffect(() => {
    if (!inView || started.current) return;
    started.current = true;
    t0.current = performance.now();
    kick();
  }, [inView, kick]);

  const hit = (e: MouseEvent<HTMLDivElement>) => {
    const { x, y } = localXY(e);
    return pickPoint(pts, g, x, y, 12);
  };
  const choose = (p: number) => {
    if (p < 0 || p === v) return;
    started.current = true;
    setV(p);
  };

  const C = sel.compared.length;
  const found = K - sel.missed.length;
  const realCompared = BUILD.nearLeaves * BUILD.perLeaf;

  let tip: ReactNode = null;
  if (hover >= 0) {
    const d = fmt(dist(pts[hover], pts[v]), 3);
    const rank = sel.comparedRank.get(hover);
    const tr = sel.trueRank[hover];
    if (hover === v)
      tip = (
        <>
          vector <b>{v}</b> · leaf <b>{wd.leafOf[v]}</b> · compared with <b>{C}</b>
        </>
      );
    else if (sel.keptSet.has(hover))
      tip = (
        <>
          kept <b>#{rank}</b> of {K} · true rank <b>{tr}</b> · distance <b>{d}</b>
        </>
      );
    else if (sel.missedSet.has(hover))
      tip = (
        <>
          true rank <b>{tr}</b>, missed: leaf <b>{wd.leafOf[hover]}</b> is not among the {nl} nearest
        </>
      );
    else if (rank !== undefined)
      tip = (
        <>
          compared, rank <b>{rank}</b> of {C} · not kept
        </>
      );
    else
      tip = (
        <>
          not compared · leaf <b>{wd.leafOf[hover]}</b>
        </>
      );
  }
  const showRanks = hover === v || sel.keptSet.has(hover);

  const controls = (
    <>
      <Slider
        label={`nearest leaves (real: ${BUILD.nearLeaves} of ${fmt(BUILD.leaves)})`}
        value={nl}
        min={1}
        max={8}
        onChange={(x) => {
          started.current = true;
          setNl(x);
        }}
      />
      <Slider label={`kept (real: ${BUILD.candidates})`} value={K} min={4} max={24} onChange={setK} />
      <ResetButton
        onClick={() => {
          started.current = true;
          setV(DEFAULT_V);
          setNl(3);
          setK(12);
          t0.current = performance.now();
          kick();
        }}
      />
    </>
  );

  return (
    <Figure
      n={n}
      title="Candidates from nearby leaves"
      hint="click a point to choose another vector"
      controls={controls}
      caption={
        <>
          {N} points in 2D in {wd.leafCentres.length} leaves. The red vector is compared only with the members of its
          nearest leaves (thin lines) and keeps the closest of them (ochre); a red ring marks a true neighbour in a leaf
          that was not searched. Move the leaves slider, or click any point to choose another vector.
        </>
      }
    >
      <div ref={vref}>
        <div ref={wref} className={`bf-layout ${stack ? "stack" : ""}`}>
          <div
            className="bf-plot"
            style={{ width: g.W, height: g.H, cursor: hover >= 0 && hover !== v ? "pointer" : "crosshair" }}
            onPointerMove={(e) => setHover(hit(e))}
            onPointerLeave={() => setHover(-1)}
            onClick={(e) => choose(hit(e))}
          >
            <canvas ref={cref} />
            <svg width={g.W} height={g.H} style={{ pointerEvents: "none" }}>
              {showRanks &&
                sel.kept.map((q, i) => (
                  <text
                    key={q}
                    x={g.X(pts[q].x) + 5}
                    y={g.Y(pts[q].y) - 4}
                    fontSize={10}
                    className="svg-mono"
                    fill={q === hover ? T.ink : T.ochre}
                    stroke={T.paper2}
                    strokeWidth={3}
                    paintOrder="stroke"
                    style={{ fontWeight: 500 }}
                  >
                    {i + 1}
                  </text>
                ))}
              {hover >= 0 && hover !== v && (
                <circle cx={g.X(pts[hover].x)} cy={g.Y(pts[hover].y)} r={5.5} fill="none" stroke={T.ink} strokeWidth={1} />
              )}
            </svg>
            {tip && hover >= 0 && (
              <Tip x={g.X(pts[hover].x)} y={g.Y(pts[hover].y)} W={g.W}>
                {tip}
              </Tip>
            )}
          </div>
          <div className="bf-side" style={stack ? undefined : { width: sideW }}>
            <div className="bf-block">
              <span className="bf-label">Compared</span>
              <div>
                compared with <span className="bf-big">{C}</span> of {N} vectors{" "}
                <span className="bf-mono">({pct(C / N)})</span>
              </div>
              <div className="bf-muted">
                the members of the {nl} nearest {nl === 1 ? "leaf" : "leaves"}, out of {wd.leafCentres.length}
              </div>
            </div>
            <div className="bf-block">
              <span className="bf-label">Found</span>
              <div>
                found <span className="bf-big" style={{ color: found < K ? T.red : T.ink }}>{found}</span> of its true{" "}
                {K} nearest
              </div>
              <div className="bf-muted">
                {sel.missed.length === 0
                  ? "every true neighbour lies in a searched leaf"
                  : sel.missed.length === 1
                    ? "1 missed (red ring): it lies in a leaf that was not searched"
                    : `${sel.missed.length} missed (red rings): they lie in leaves that were not searched`}
              </div>
            </div>
            <div className="bf-block">
              <span className="bf-label">Real index</span>
              <div>
                <span className="bf-mono">{BUILD.nearLeaves}</span> leaves × ~{BUILD.perLeaf} ={" "}
                <b className="bf-mono">~{fmt(realCompared)}</b> comparisons per vector instead of{" "}
                <span className="bf-mono">{fmt(DB.vectors)}</span>
              </div>
              <div className="bf-muted">
                that is {pct(realCompared / DB.vectors, 2)} of the database; the best {BUILD.candidates} become candidates
              </div>
            </div>
          </div>
        </div>
      </div>
    </Figure>
  );
}
