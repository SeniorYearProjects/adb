import { useEffect, useMemo, useRef, useState, type PointerEvent, type ReactNode } from "react";
import { Figure } from "../components/Figure";
import { Readout, ResetButton, Seg, StepButton } from "../components/controls";
import { BUILD } from "../data/real";
import { clamp, fmt } from "../lib/format";
import { useInView, useWidth } from "../lib/hooks";
import { d2, dist, type P } from "../lib/points";
import { T } from "../lib/theme";
import { seedsFor, world } from "../lib/world";
import { leafColor } from "./BuildFigures.palette";
import { Cross, PT_R, Tip, cellD, cellEdges, localXY, makeGeo, plotLayout, voronoi, type Cell } from "./BuildFigures.shared";

const STAGES = ["Leaves", "Medoids", "Super-clusters", "Entry points"];
const DEFAULT_Q: P = { x: 1.02, y: 0.4 };
const SEEDS = 3;
const FADE = "opacity 550ms ease-out";
const FILL = "fill 600ms ease-out";

type Data = {
  cells: Cell[];
  edges: ReturnType<typeof cellEdges>;
  groupOf: number[];
  groupLeaves: number[];
  groupPts: number[];
  leafSize: number[];
};

let cached: Data | null = null;
function data(): Data {
  if (cached) return cached;
  const wd = world("main");
  const cells = voronoi(wd.leafCentres, 0, 0, wd.w, 1);
  // each leaf joins the entry point closest to its centre
  const groupOf = wd.leafCentres.map((c) => {
    let best = 0;
    let bd = Infinity;
    wd.entries.forEach((e, k) => {
      const d = d2(c, wd.pts[e]);
      if (d < bd) {
        bd = d;
        best = k;
      }
    });
    return best;
  });
  const leafSize = new Array<number>(wd.leafCentres.length).fill(0);
  wd.leafOf.forEach((l) => leafSize[l]++);
  const groupLeaves = new Array<number>(wd.entries.length).fill(0);
  const groupPts = new Array<number>(wd.entries.length).fill(0);
  groupOf.forEach((gi, l) => {
    groupLeaves[gi]++;
    groupPts[gi] += leafSize[l];
  });
  cached = { cells, edges: cellEdges(cells), groupOf, groupLeaves, groupPts, leafSize };
  return cached;
}

type Hover = { kind: "entry" | "medoid" | "centre"; i: number; x: number; y: number };

export default function EntriesFigure({ n }: { n: string }) {
  const wd = world("main");
  const pts = wd.pts;
  const D = data();
  const L = wd.leafCentres.length;
  const E = wd.entries.length;

  const [stage, setStage] = useState(0);
  const [q, setQ] = useState<P | null>(null);
  const [auto, setAuto] = useState(false);
  const [hover, setHover] = useState<Hover | null>(null);
  const dragging = useRef(false);

  const [vref, inView] = useInView<HTMLDivElement>({ margin: "0px 0px -15% 0px" });
  const [wref, bw] = useWidth<HTMLDivElement>(900);
  const { stack, plotW, sideW } = plotLayout(bw, 250);
  const g = useMemo(() => makeGeo(plotW, wd.w), [plotW, wd.w]);

  const base = useMemo(
    () => (
      <g>
        {D.cells.map((cell) => {
          const l = cell.site;
          const fill = stage >= 2 ? leafColor(D.groupOf[l], stage === 2 ? 0.17 : 0.1) : leafColor(l, 0.06);
          return <path key={l} d={cellD(cell, g)} style={{ fill, transition: FILL }} />;
        })}
        {D.edges.map((ed, k) => {
          const between = D.groupOf[ed.i] !== D.groupOf[ed.j];
          const op = stage >= 2 ? (between ? 0.62 : 0.07) : 0.24;
          return (
            <line
              key={k}
              x1={g.X(ed.a.x)}
              y1={g.Y(ed.a.y)}
              x2={g.X(ed.b.x)}
              y2={g.Y(ed.b.y)}
              stroke={T.ink2}
              strokeWidth={stage >= 2 && between ? 1 : 0.6}
              style={{ opacity: op, transition: FADE }}
            />
          );
        })}
        <rect x={g.X(0) + 0.5} y={g.Y(0) + 0.5} width={wd.w * g.s - 1} height={g.s - 1} fill="none" stroke={T.line} />
        {pts.map((p, i) => {
          const l = wd.leafOf[i];
          const fill =
            stage >= 2 ? leafColor(D.groupOf[l], stage === 3 ? 0.42 : 0.72) : leafColor(l, stage === 1 ? 0.42 : 0.8);
          return <circle key={i} cx={g.X(p.x)} cy={g.Y(p.y)} r={PT_R} style={{ fill, transition: FILL }} />;
        })}
        {wd.medoids.map((m, l) =>
          m < 0 ? null : (
            <line
              key={`cm${l}`}
              x1={g.X(wd.leafCentres[l].x)}
              y1={g.Y(wd.leafCentres[l].y)}
              x2={g.X(pts[m].x)}
              y2={g.Y(pts[m].y)}
              stroke={T.ink2}
              strokeWidth={1}
              style={{ opacity: stage === 1 ? 0.75 : 0, transition: FADE }}
            />
          ),
        )}
        {wd.medoids.map((m, l) => {
          if (m < 0) return null;
          const e = wd.entries[D.groupOf[l]];
          return (
            <line
              key={`sp${l}`}
              x1={g.X(pts[m].x)}
              y1={g.Y(pts[m].y)}
              x2={g.X(pts[e].x)}
              y2={g.Y(pts[e].y)}
              stroke={T.ink2}
              strokeWidth={0.8}
              style={{ opacity: stage === 2 ? 0.45 : 0, transition: FADE }}
            />
          );
        })}
        {wd.medoids.map((m, l) =>
          m < 0 ? null : (
            <circle
              key={`m${l}`}
              cx={g.X(pts[m].x)}
              cy={g.Y(pts[m].y)}
              r={3.4}
              fill={leafColor(stage >= 2 ? D.groupOf[l] : l)}
              stroke={T.ink}
              strokeWidth={1}
              style={{ opacity: stage === 0 ? 0 : stage === 3 ? 0.35 : 1, transition: FADE }}
            />
          ),
        )}
        {wd.leafCentres.map((c, l) => (
          <Cross key={`c${l}`} x={g.X(c.x)} y={g.Y(c.y)} opacity={stage <= 1 ? 1 : stage === 2 ? 0.22 : 0} />
        ))}
        {wd.entries.map((e, k) => (
          <g key={`e${e}`}>
            <circle
              cx={g.X(pts[e].x)}
              cy={g.Y(pts[e].y)}
              r={3.6}
              fill={T.ink}
              style={{ opacity: stage === 2 ? 1 : 0, transition: FADE }}
            />
            <circle
              cx={g.X(pts[e].x)}
              cy={g.Y(pts[e].y)}
              r={6.6}
              fill={T.paper2}
              fillOpacity={0.55}
              stroke={e === wd.root ? T.red : T.ink}
              strokeWidth={e === wd.root ? 1.8 : 1.5}
              style={{ opacity: stage === 3 ? 1 : 0, transition: FADE }}
            />
            <circle
              cx={g.X(pts[e].x)}
              cy={g.Y(pts[e].y)}
              r={2.2}
              fill={e === wd.root ? T.red : T.ink}
              style={{ opacity: stage === 3 ? 1 : 0, transition: FADE }}
            />
            {e === wd.root && (
              <text
                x={g.X(pts[e].x)}
                y={g.Y(pts[e].y) + 20}
                textAnchor="middle"
                fontSize={12}
                fill={T.red}
                stroke={T.paper2}
                strokeWidth={3}
                paintOrder="stroke"
                style={{ opacity: stage === 3 ? 1 : 0, transition: FADE, fontWeight: 500 }}
              >
                root
              </text>
            )}
          </g>
        ))}
      </g>
    ),
    [stage, g, D, pts, wd],
  );

  const ranked = useMemo(
    () => (q ? wd.entries.map((e) => ({ e, d: dist(pts[e], q) })).sort((a, b) => a.d - b.d) : []),
    [q, wd, pts],
  );
  const seeds = useMemo(() => (q ? seedsFor(wd, q, SEEDS) : []), [q, wd]);
  const seedSet = new Set(seeds);
  const showQ = q !== null && stage === 3;

  const queryLayer = showQ && q && (
    <g>
      {seeds.map((e) => (
        <line
          key={`l${e}`}
          x1={g.X(q.x)}
          y1={g.Y(q.y)}
          x2={g.X(pts[e].x)}
          y2={g.Y(pts[e].y)}
          stroke={T.red}
          strokeWidth={1.1}
          strokeOpacity={0.6}
          strokeDasharray={e === wd.root && ranked.findIndex((r) => r.e === e) >= SEEDS ? "4 3" : undefined}
        />
      ))}
      {seeds.map((e) => (
        <circle
          key={`s${e}`}
          cx={g.X(pts[e].x)}
          cy={g.Y(pts[e].y)}
          r={8.6}
          fill="none"
          stroke={e === wd.root ? T.red : T.ink}
          strokeWidth={1}
        />
      ))}
      {ranked.map((r, i) => (
        <text
          key={`r${r.e}`}
          x={g.X(pts[r.e].x) + 10}
          y={g.Y(pts[r.e].y) - 8}
          fontSize={11}
          className="svg-mono"
          fill={seedSet.has(r.e) ? T.ink : T.ink4}
          stroke={T.paper2}
          strokeWidth={3}
          paintOrder="stroke"
          style={{ fontWeight: 500 }}
        >
          {i + 1}
        </text>
      ))}
      <circle cx={g.X(q.x)} cy={g.Y(q.y)} r={5.4} fill={T.paper2} />
      <circle cx={g.X(q.x)} cy={g.Y(q.y)} r={4.3} fill={T.red} />
    </g>
  );

  // stages advance once on scroll-in, then a query drops
  useEffect(() => {
    if (!auto) return;
    const id = window.setTimeout(
      () => {
        if (stage < 3) setStage(stage + 1);
        else {
          setQ(DEFAULT_Q);
          setAuto(false);
        }
      },
      stage === 0 ? 1200 : stage === 3 ? 900 : 1700,
    );
    return () => window.clearTimeout(id);
  }, [auto, stage]);

  const started = useRef(false);
  useEffect(() => {
    if (!inView || started.current) return;
    started.current = true;
    setAuto(true);
  }, [inView]);

  const stopAuto = () => {
    started.current = true;
    setAuto(false);
  };

  const toWorld = (x: number, y: number): P => {
    const p = g.inv(x, y);
    return { x: clamp(p.x, 0, wd.w), y: clamp(p.y, 0, 1) };
  };

  const findHover = (x: number, y: number): Hover | null => {
    const near = (p: P, r: number) => (g.X(p.x) - x) ** 2 + (g.Y(p.y) - y) ** 2 <= r * r;
    if (stage >= 2) {
      for (let k = 0; k < E; k++) {
        const e = wd.entries[k];
        if (near(pts[e], 10)) return { kind: "entry", i: k, x: g.X(pts[e].x), y: g.Y(pts[e].y) };
      }
    }
    if (stage >= 1) {
      for (let l = 0; l < L; l++) {
        const m = wd.medoids[l];
        if (m >= 0 && near(pts[m], 7)) return { kind: "medoid", i: l, x: g.X(pts[m].x), y: g.Y(pts[m].y) };
      }
    }
    if (stage <= 1) {
      for (let l = 0; l < L; l++) {
        const c = wd.leafCentres[l];
        if (near(c, 7)) return { kind: "centre", i: l, x: g.X(c.x), y: g.Y(c.y) };
      }
    }
    return null;
  };

  const onDown = (e: PointerEvent<HTMLDivElement>) => {
    const { x, y } = localXY(e);
    stopAuto();
    dragging.current = true;
    e.currentTarget.setPointerCapture(e.pointerId);
    setStage(3);
    setQ(toWorld(x, y));
    setHover(null);
  };
  const onMove = (e: PointerEvent<HTMLDivElement>) => {
    const { x, y } = localXY(e);
    if (dragging.current) {
      setQ(toWorld(x, y));
      return;
    }
    setHover(findHover(x, y));
  };
  const onUp = () => {
    dragging.current = false;
  };

  let tip: ReactNode = null;
  if (hover) {
    if (hover.kind === "entry") {
      const e = wd.entries[hover.i];
      const r = ranked.findIndex((x) => x.e === e);
      tip = (
        <>
          {e === wd.root ? "root" : "entry"} <b>{e}</b> · {D.groupLeaves[hover.i]} leaves, {D.groupPts[hover.i]} points
          {showQ && r >= 0 && (
            <>
              {" "}
              · rank <b>{r + 1}</b>, distance <b>{fmt(ranked[r].d, 3)}</b>
            </>
          )}
        </>
      );
    } else if (hover.kind === "medoid") {
      tip = (
        <>
          medoid of leaf <b>{hover.i}</b> · vector <b>{wd.medoids[hover.i]}</b> · {D.leafSize[hover.i]} points
        </>
      );
    } else {
      tip = (
        <>
          centre of leaf <b>{hover.i}</b> · {D.leafSize[hover.i]} points
        </>
      );
    }
  }

  const realRows = [
    { toy: L, real: fmt(BUILD.leaves) },
    { toy: L, real: fmt(BUILD.leaves) },
    { toy: E, real: fmt(BUILD.entries) },
    { toy: E, real: `${fmt(BUILD.entries)}, ${BUILD.smallEntries} used` },
  ];

  return (
    <Figure
      n={n}
      title="Entry points"
      hint="click or drag to drop a query"
      controls={
        <>
          <Seg
            value={stage}
            options={STAGES.map((s, i) => ({ value: i, label: s }))}
            onChange={(i) => {
              stopAuto();
              setStage(i);
            }}
          />
          <StepButton
            disabled={stage >= 3}
            onClick={() => {
              stopAuto();
              setStage(Math.min(3, stage + 1));
            }}
          />
          <ResetButton
            onClick={() => {
              stopAuto();
              setStage(0);
              setQ(null);
            }}
          />
          <Readout>
            {showQ ? (
              <>
                seeds: best <b>{SEEDS}</b> + root (real: best {BUILD.seedEntries} of {BUILD.smallEntries} + root)
              </>
            ) : (
              <>
                {stage === 0 && `${L} leaves and their centres`}
                {stage === 1 && `${L} medoids: the real point nearest each centre`}
                {stage === 2 && `${L} leaves grouped around ${E} entry points`}
                {stage === 3 && `${E} entry points; the root is the one nearest the middle`}
              </>
            )}
          </Readout>
        </>
      }
      caption={
        <>
          The same {pts.length} points: leaves, the medoid of each leaf, the leaves grouped around entry points, and the
          root. Click or drag anywhere to drop a query: its seeds are the {SEEDS} nearest entries plus the root. The build
          makes {BUILD.entries} super-cluster entries; queries use {BUILD.smallEntries}, stored with their codes in{" "}
          <code>meta.bin</code>.
        </>
      }
    >
      <div ref={vref}>
        <div ref={wref} className={`bf-layout ${stack ? "stack" : ""}`}>
          <div
            className="bf-plot"
            style={{ width: g.W, height: g.H, cursor: "crosshair" }}
            onPointerDown={onDown}
            onPointerMove={onMove}
            onPointerUp={onUp}
            onPointerCancel={onUp}
            onPointerLeave={() => setHover(null)}
          >
            <svg width={g.W} height={g.H}>
              {base}
              {queryLayer}
            </svg>
            {tip && hover && (
              <Tip x={hover.x} y={hover.y} W={g.W}>
                {tip}
              </Tip>
            )}
          </div>
          <div className="bf-side" style={stack ? undefined : { width: sideW }}>
            <div className="bf-block">
              <span className="bf-label">Toy and real</span>
              <div
                style={{ display: "grid", gridTemplateColumns: "1fr 34px 92px", gap: 8, fontSize: 11, color: T.ink3, paddingBottom: 3 }}
              >
                <span />
                <span style={{ textAlign: "right" }}>toy</span>
                <span style={{ textAlign: "right" }}>real</span>
              </div>
              {STAGES.map((s, i) => (
                <button
                  key={s}
                  type="button"
                  className={`bf-rowbtn ${i === stage ? "on" : ""}`}
                  style={{ gridTemplateColumns: "1fr 34px 92px" }}
                  onClick={() => {
                    stopAuto();
                    setStage(i);
                  }}
                >
                  <span>{s}</span>
                  <span className="bf-mono" style={{ textAlign: "right" }}>
                    {realRows[i].toy}
                  </span>
                  <span className="bf-mono" style={{ textAlign: "right" }}>
                    {realRows[i].real}
                  </span>
                </button>
              ))}
              <div className="bf-muted" style={{ marginTop: 6 }}>
                Queries read {BUILD.smallEntries} entries from <code>meta.bin</code>: the root and 31 medoids of a k-means
                on 200,000 vectors.
              </div>
            </div>
            <div className="bf-block">
              <span className="bf-label">Seeds for this query</span>
              {showQ ? (
                <div style={{ display: "grid", gridTemplateColumns: "18px 1fr auto", gap: "1px 8px" }} className="bf-mono">
                  {ranked.map((r, i) => {
                    const s = seedSet.has(r.e);
                    return (
                      <div key={r.e} style={{ display: "contents", color: s ? T.ink : T.ink4 }}>
                        <span style={{ textAlign: "right" }}>{i + 1}</span>
                        <span>
                          {r.e === wd.root ? "root" : "entry"} {r.e}
                          {s && <span style={{ color: r.e === wd.root ? T.red : T.ink2 }}> · seed</span>}
                        </span>
                        <span style={{ textAlign: "right" }}>{fmt(r.d, 3)}</span>
                      </div>
                    );
                  })}
                </div>
              ) : (
                <div className="bf-muted">Click the plot to drop a query.</div>
              )}
              <div className="bf-muted" style={{ marginTop: 6 }}>
                here the best {SEEDS} + root; the real index takes the best {BUILD.seedEntries} of {BUILD.smallEntries} + root
              </div>
            </div>
          </div>
        </div>
      </div>
    </Figure>
  );
}
