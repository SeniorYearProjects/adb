import { useEffect, useMemo, useRef, useState, type PointerEvent, type ReactNode } from "react";
import { Figure } from "../components/Figure";
import { PlayButton, Readout, ResetButton, Slider, StepButton } from "../components/controls";
import { BUILD, DB } from "../data/real";
import { clamp, easeOut, fmt, lerp } from "../lib/format";
import { useCanvas, useInView, usePrefersReducedMotion, useWidth } from "../lib/hooks";
import { kmeansHistory, type KmeansFrame } from "../lib/kmeans";
import type { P } from "../lib/points";
import { T, alpha } from "../lib/theme";
import { world } from "../lib/world";
import { leafColor } from "./BuildFigures.palette";
import {
  PT_R,
  Tip,
  cellEdges,
  drawCross,
  frameRect,
  localXY,
  makeGeo,
  plotLayout,
  traceCell,
  useDrawLoop,
  voronoi,
} from "./BuildFigures.shared";

const SEED = 12; // the seed world("main") uses for its own leaves
const ROUNDS = 15;
const GLIDE = 520;
const HOLD = 600;
const RING = 900;

type Anim = { frames: KmeansFrame[] | null; from: P[]; to: P[]; prev: Int32Array; t0: number };

function nearestCentre(p: P, C: P[]) {
  let best = 0;
  let bd = Infinity;
  for (let c = 0; c < C.length; c++) {
    const d = (p.x - C[c].x) ** 2 + (p.y - C[c].y) ** 2;
    if (d < bd) {
      bd = d;
      best = c;
    }
  }
  return best;
}

function RoundsChart({ frames, f, width, onPick }: { frames: KmeansFrame[]; f: number; width: number; onPick: (r: number) => void }) {
  const top = 15;
  const H = 54;
  const bw = width / ROUNDS;
  const moved = frames.slice(1).map((x) => x.moved);
  const max = Math.max(1, ...moved);
  const realX = BUILD.partitionIters * bw;
  return (
    <svg width={width} height={top + H + 16} style={{ display: "block", overflow: "visible" }}>
      <line x1={realX} x2={realX} y1={2} y2={top + H} stroke={T.ink4} strokeDasharray="2 3" />
      <text x={realX - 4} y={9} textAnchor="end" fontSize={10} fill={T.ink3}>
        real: {BUILD.partitionIters}
      </text>
      {Array.from({ length: ROUNDS }, (_, i) => {
        const r = i + 1;
        const v = moved[i];
        const has = v !== undefined;
        const h = has && v > 0 ? Math.max(1.5, (v / max) * H) : 0;
        const x = i * bw;
        const cur = has && r === f;
        const done = has && r <= f;
        return (
          <g key={r} onClick={has ? () => onPick(r) : undefined} style={{ cursor: has ? "pointer" : "default" }}>
            <rect x={x} y={0} width={bw} height={top + H} fill="transparent" />
            {has && v > 0 && (
              <rect x={x + 1.5} y={top + H - h} width={Math.max(1, bw - 3)} height={h} fill={cur ? T.ink : done ? T.ink3 : T.line2} />
            )}
            {has && v === 0 && <circle cx={x + bw / 2} cy={top + H - 3} r={2.3} fill={done ? T.green : T.line2} />}
            {cur && (
              <text x={x + bw / 2} y={top + H - h - 4} textAnchor="middle" fontSize={10.5} className="svg-mono" fill={T.ink}>
                {v}
              </text>
            )}
            {has && <title>{`round ${r}: ${v} points changed leaf`}</title>}
          </g>
        );
      })}
      <line x1={0} x2={width} y1={top + H + 0.5} y2={top + H + 0.5} stroke={T.line2} />
      {[1, 5, 10, 15].map((r) => (
        <text key={r} x={(r - 0.5) * bw} y={top + H + 13} textAnchor="middle" fontSize={10} className="svg-mono" fill={T.ink3}>
          {r}
        </text>
      ))}
    </svg>
  );
}

export default function PartitionFigure({ n }: { n: string }) {
  const wd = world("main");
  const pts = wd.pts;
  const [k, setK] = useState(24);
  const frames = useMemo(() => kmeansHistory(pts, k, SEED, ROUNDS), [pts, k]);
  const last = frames.length - 1;
  const [frame, setFrame] = useState(0);
  const f = Math.min(frame, last);
  const [playing, setPlaying] = useState(false);
  const [hover, setHover] = useState<{ leaf: number; x: number; y: number } | null>(null);

  const [vref, inView] = useInView<HTMLDivElement>({ margin: "0px 0px -15% 0px" });
  const reduced = usePrefersReducedMotion();
  const [wref, bw] = useWidth<HTMLDivElement>(900);
  const { stack, plotW, sideW } = plotLayout(bw);
  const g = useMemo(() => makeGeo(plotW, wd.w), [plotW, wd.w]);
  const [cref, ctx] = useCanvas(g.W, g.H);

  const anim = useRef<Anim>({ frames: null, from: [], to: [], prev: new Int32Array(0), t0: -1e9 });
  const live = useRef<{ C: P[]; lab: Int32Array } | null>(null);
  const hoverLeaf = hover ? hover.leaf : -1;

  const kick = useDrawLoop((now) => {
    const c = ctx();
    const a = anim.current;
    if (!c || !a.to.length) return false;
    const el = now - a.t0;
    const e = easeOut(clamp(el / GLIDE, 0, 1));
    const C = a.to.map((q, i) => {
      const p0 = a.from[i] ?? q;
      return { x: lerp(p0.x, q.x, e), y: lerp(p0.y, q.y, e) };
    });
    const lab = new Int32Array(pts.length);
    for (let i = 0; i < pts.length; i++) lab[i] = nearestCentre(pts[i], C);
    live.current = { C, lab };

    c.clearRect(0, 0, g.W, g.H);
    const cells = voronoi(C, 0, 0, wd.w, 1);
    for (const cell of cells) {
      c.beginPath();
      traceCell(c, cell, g);
      c.fillStyle = leafColor(cell.site, hoverLeaf < 0 ? 0.11 : cell.site === hoverLeaf ? 0.24 : 0.035);
      c.fill();
    }
    c.beginPath();
    for (const ed of cellEdges(cells)) {
      c.moveTo(g.X(ed.a.x), g.Y(ed.a.y));
      c.lineTo(g.X(ed.b.x), g.Y(ed.b.y));
    }
    c.strokeStyle = alpha(T.ink2, 0.2);
    c.lineWidth = 0.75;
    c.stroke();
    if (hoverLeaf >= 0 && cells[hoverLeaf]) {
      c.beginPath();
      traceCell(c, cells[hoverLeaf], g);
      c.strokeStyle = alpha(T.ink2, 0.65);
      c.lineWidth = 1;
      c.stroke();
    }
    frameRect(c, g, wd.w);

    for (let l = 0; l < C.length; l++) {
      c.beginPath();
      for (let i = 0; i < pts.length; i++) {
        if (lab[i] !== l) continue;
        const x = g.X(pts[i].x);
        const y = g.Y(pts[i].y);
        c.moveTo(x + PT_R, y);
        c.arc(x, y, PT_R, 0, Math.PI * 2);
      }
      c.fillStyle = leafColor(l, hoverLeaf < 0 || hoverLeaf === l ? 1 : 0.15);
      c.fill();
    }

    // points that switched leaf during this round
    const ringA = el < GLIDE ? 0.7 * clamp(el / 120, 0, 1) : 0.7 * (1 - clamp((el - GLIDE) / RING, 0, 1));
    if (ringA > 0.01 && a.prev.length === pts.length) {
      c.beginPath();
      for (let i = 0; i < pts.length; i++) {
        if (lab[i] === a.prev[i]) continue;
        const x = g.X(pts[i].x);
        const y = g.Y(pts[i].y);
        c.moveTo(x + PT_R + 2.4, y);
        c.arc(x, y, PT_R + 2.4, 0, Math.PI * 2);
      }
      c.strokeStyle = alpha(T.ink, ringA);
      c.lineWidth = 1;
      c.stroke();
    }

    for (let l = 0; l < C.length; l++) {
      drawCross(c, g.X(C[l].x), g.Y(C[l].y), hoverLeaf < 0 || hoverLeaf === l ? T.ink : alpha(T.ink, 0.28));
    }
    return el < GLIDE + RING;
  });

  // Start a glide whenever the shown round (or k) changes.
  useEffect(() => {
    const a = anim.current;
    const target = frames[f];
    const lv = live.current;
    if (a.frames !== frames || !lv || lv.C.length !== target.centroids.length) {
      a.frames = frames;
      a.from = target.centroids;
      a.to = target.centroids;
      a.prev = target.labels;
      a.t0 = -1e9;
    } else {
      a.from = lv.C;
      a.prev = lv.lab;
      a.to = target.centroids;
      a.t0 = performance.now();
    }
    kick();
  }, [frames, f, kick]);

  useEffect(() => {
    kick();
  });

  useEffect(() => {
    if (!playing) return;
    if (f >= last) {
      setPlaying(false);
      return;
    }
    const id = window.setTimeout(() => setFrame((x) => Math.min(x + 1, last)), f === 0 ? 700 : GLIDE + HOLD);
    return () => window.clearTimeout(id);
  }, [playing, f, last]);

  const started = useRef(false);
  useEffect(() => {
    if (!inView || started.current) return;
    started.current = true;
    if (reduced) setFrame(ROUNDS);
    else setPlaying(true);
  }, [inView, reduced]);

  const onK = (v: number) => {
    started.current = true;
    setK(v);
    setHover(null);
    setFrame(reduced ? ROUNDS : 0);
    setPlaying(!reduced);
  };

  const onMove = (e: PointerEvent<HTMLDivElement>) => {
    const { x, y } = localXY(e);
    const p = g.inv(x, y);
    if (p.x < 0 || p.x > wd.w || p.y < 0 || p.y > 1) {
      setHover(null);
      return;
    }
    const C = live.current?.C ?? frames[f].centroids;
    setHover({ leaf: nearestCentre(p, C), x, y });
  };

  const fr = frames[f];
  const sizes = useMemo(() => {
    const s = new Array<number>(k).fill(0);
    fr.labels.forEach((l) => s[l]++);
    return s;
  }, [fr, k]);
  const used = sizes.filter((s) => s > 0);
  const converged = fr.moved === 0;

  let read: ReactNode;
  if (f === 0) read = <>start · {k} centres placed by k-means++</>;
  else if (f === last && converged) read = <>converged after <b>{last}</b> rounds</>;
  else if (f === last)
    read = (
      <>
        stopped after <b>{last}</b> rounds · <b>{fr.moved}</b> points still changed leaf
      </>
    );
  else
    read = (
      <>
        round <b>{f}</b> · <b>{fr.moved}</b> points changed leaf
      </>
    );

  const controls = (
    <>
      <PlayButton
        playing={playing}
        onToggle={() => {
          started.current = true;
          if (playing) setPlaying(false);
          else {
            if (f >= last) setFrame(0);
            setPlaying(true);
          }
        }}
      />
      <StepButton
        disabled={f >= last}
        onClick={() => {
          started.current = true;
          setPlaying(false);
          setFrame(Math.min(f + 1, last));
        }}
      />
      <ResetButton
        onClick={() => {
          started.current = true;
          setPlaying(false);
          setFrame(0);
        }}
      />
      <Slider label="leaves k" value={k} min={6} max={40} onChange={onK} />
      <Readout>{read}</Readout>
    </>
  );

  return (
    <Figure
      n={n}
      title="Partition into leaves"
      hint="hover a leaf"
      controls={controls}
      caption={
        <>
          {fmt(pts.length)} points in 2D. Each round every point joins its nearest centre (cross), then each centre moves to
          the average of its points; press Step for one round, drag k, or hover a leaf. The real build makes{" "}
          <b>{fmt(BUILD.leaves)} leaves of about {BUILD.perLeaf} vectors</b>, trained for {BUILD.partitionIters} rounds on a{" "}
          {fmt(BUILD.partitionSample)}-vector sample; queries never use the leaves.
        </>
      }
    >
      <div ref={vref}>
        <div ref={wref} className={`bf-layout ${stack ? "stack" : ""}`}>
          <div
            className="bf-plot"
            style={{ width: g.W, height: g.H, cursor: "crosshair" }}
            onPointerMove={onMove}
            onPointerLeave={() => setHover(null)}
          >
            <canvas ref={cref} />
            {hover && (
              <Tip x={hover.x} y={hover.y} W={g.W}>
                leaf <b>{hover.leaf}</b> · <b>{sizes[hover.leaf] ?? 0}</b> points
              </Tip>
            )}
          </div>
          <div className="bf-side" style={stack ? undefined : { width: sideW }}>
            <div className="bf-block">
              <span className="bf-label">Points that changed leaf</span>
              <RoundsChart
                frames={frames}
                f={f}
                width={Math.max(120, Math.min(sideW, 420))}
                onPick={(r) => {
                  started.current = true;
                  setPlaying(false);
                  setFrame(r);
                }}
              />
            </div>
            <div className="bf-block">
              <span className="bf-label">This toy</span>
              <div>
                <span className="bf-mono">{k}</span> leaves, <span className="bf-mono">{fmt(pts.length / k, 1)}</span> points
                each on average
              </div>
              <div className="bf-muted">
                smallest <span className="bf-mono">{used.length ? Math.min(...used) : 0}</span> · largest{" "}
                <span className="bf-mono">{used.length ? Math.max(...used) : 0}</span>
              </div>
            </div>
            <div className="bf-block">
              <span className="bf-label">Real build</span>
              <div>
                <span className="bf-mono">{fmt(BUILD.leaves)}</span> leaves of about{" "}
                <span className="bf-mono">{BUILD.perLeaf}</span> vectors
              </div>
              <div className="bf-muted">
                {BUILD.partitionIters} rounds on a <span className="bf-mono">{fmt(BUILD.partitionSample)}</span>-vector
                sample, then all {fmt(DB.vectors)} vectors go to their closest centre
              </div>
            </div>
          </div>
        </div>
      </div>
    </Figure>
  );
}
