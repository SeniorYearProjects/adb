import { useEffect, useMemo, useRef, useState, type MouseEvent, type ReactNode } from "react";
import { Figure } from "../components/Figure";
import { Button, PlayButton, Readout, ResetButton, StepButton } from "../components/controls";
import { BUILD, DB } from "../data/real";
import { fmt, pct } from "../lib/format";
import { useInView, useWidth } from "../lib/hooks";
import { bfsLayers, edgePairs, type Repair } from "../lib/graph";
import { T, alpha } from "../lib/theme";
import { world, type World } from "../lib/world";
import { PT_R, Tip, localXY, makeGeo, pickPoint, plotLayout } from "./BuildFigures.shared";

const HOP_MS = 260;
const HOP_DRAW = 220;
const STAGGER = 90;
const LINK_MS = 420;

type Ev =
  | { kind: "root" }
  | { kind: "hop"; nodes: number[]; phase: 0 | 1 }
  | { kind: "stuck"; lost: number }
  | { kind: "repair"; round: number; links: Repair[] }
  | { kind: "done" };

type Data = {
  wd: World;
  n: number;
  events: Ev[];
  litEv: Int32Array; // event at which a vector is first reached, -1 = never
  parent: Int32Array; // the vector it was reached from
  viaRepair: Int32Array; // index of the new link that reached it, -1 = an old link
  hops: Int32Array;
  stuckEv: number;
  repairEv: Int32Array;
  repairOrder: Int32Array;
  pairs: [number, number][];
  pairGone: number[]; // event at which both directions of a link were replaced (Infinity = never)
};

// Replays the connect stage as a list of events: flood from the root over the
// pruned graph, stop, then add each round's links and let the flood go on.
let cached: Data | null = null;
function data(): Data {
  if (cached) return cached;
  const wd = world("small");
  const n = wd.pts.length;
  const g0 = wd.built.final;
  const events: Ev[] = [{ kind: "root" }];
  const litEv = new Int32Array(n).fill(-1);
  const parent = new Int32Array(n).fill(-1);
  const viaRepair = new Int32Array(n).fill(-1);
  const hops = new Int32Array(n).fill(-1);
  litEv[wd.root] = 0;
  hops[wd.root] = 0;

  const layers = bfsLayers(g0, wd.root);
  for (let d = 1; d < layers.length; d++) {
    const ei = events.length;
    for (const u of layers[d]) {
      litEv[u] = ei;
      hops[u] = d;
      parent[u] = layers[d - 1].find((v) => g0[v].includes(u)) ?? -1;
    }
    events.push({ kind: "hop", nodes: layers[d], phase: 0 });
  }
  let reached = 0;
  litEv.forEach((x) => (reached += x >= 0 ? 1 : 0));
  const stuckEv = events.length;
  events.push({ kind: "stuck", lost: n - reached });

  const g = g0.map((l) => l.slice());
  const repairs = wd.repairs;
  const repairEv = new Int32Array(repairs.length).fill(-1);
  const repairOrder = new Int32Array(repairs.length);
  const removedAt = new Map<number, number>();
  const rounds = Array.from(new Set(repairs.map((r) => r.round))).sort((a, b) => a - b);
  for (const round of rounds) {
    const ei = events.length;
    const idx = repairs.map((r, i) => (r.round === round ? i : -1)).filter((i) => i >= 0);
    idx.forEach((i, j) => {
      const r = repairs[i];
      repairEv[i] = ei;
      repairOrder[i] = j;
      const slot = r.replaced === null ? -1 : g[r.parent].indexOf(r.replaced);
      if (r.replaced !== null) removedAt.set(r.parent * n + r.replaced, ei);
      if (slot >= 0) g[r.parent][slot] = r.child;
      else g[r.parent].push(r.child);
    });
    events.push({ kind: "repair", round, links: idx.map((i) => repairs[i]) });
    let frontier: number[] = [];
    for (const i of idx) {
      const r = repairs[i];
      if (litEv[r.parent] >= 0 && litEv[r.child] < 0) {
        litEv[r.child] = ei;
        parent[r.child] = r.parent;
        viaRepair[r.child] = i;
        hops[r.child] = hops[r.parent] + 1;
        frontier.push(r.child);
      }
    }
    while (frontier.length) {
      const ej = events.length;
      const next: number[] = [];
      for (const v of frontier) {
        for (const u of g[v]) {
          if (litEv[u] >= 0) continue;
          litEv[u] = ej;
          parent[u] = v;
          hops[u] = hops[v] + 1;
          next.push(u);
        }
      }
      if (!next.length) break;
      events.push({ kind: "hop", nodes: next, phase: 1 });
      frontier = next;
    }
  }
  events.push({ kind: "done" });

  const pairs = edgePairs(g0);
  const pairGone = pairs.map(([a, b]) => {
    let at = -Infinity;
    for (const [p, q] of [
      [a, b],
      [b, a],
    ]) {
      if (!g0[p].includes(q)) continue;
      at = Math.max(at, removedAt.get(p * n + q) ?? Infinity);
    }
    return at === -Infinity ? Infinity : at;
  });

  cached = { wd, n, events, litEv, parent, viaRepair, hops, stuckEv, repairEv, repairOrder, pairs, pairGone };
  return cached;
}

function dwell(e: Ev) {
  if (e.kind === "root") return 600;
  if (e.kind === "hop") return HOP_MS;
  if (e.kind === "stuck") return 1200;
  if (e.kind === "repair") return e.links.length * STAGGER + LINK_MS + 360;
  return 0;
}

export default function ConnectFigure({ n }: { n: string }) {
  const D = data();
  const { wd } = D;
  const pts = wd.pts;
  const N = D.n;
  const last = D.events.length - 1;

  const [ev, setEv] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [until, setUntil] = useState(last);
  const [hover, setHover] = useState(-1);

  const [vref, inView] = useInView<HTMLDivElement>({ margin: "0px 0px -15% 0px" });
  const [wref, bw] = useWidth<HTMLDivElement>(900);
  const { stack, plotW, sideW } = plotLayout(bw, 250);
  const g = useMemo(() => makeGeo(plotW, wd.w), [plotW, wd.w]);

  useEffect(() => {
    if (!playing) return;
    if (ev >= until) {
      setPlaying(false);
      return;
    }
    const id = window.setTimeout(() => setEv((x) => Math.min(x + 1, last)), dwell(D.events[ev]));
    return () => window.clearTimeout(id);
  }, [playing, ev, until, last, D]);

  const started = useRef(false);
  useEffect(() => {
    if (!inView || started.current) return;
    started.current = true;
    setUntil(D.stuckEv);
    setPlaying(true);
  }, [inView, D]);

  const lit = (u: number) => D.litEv[u] >= 0 && D.litEv[u] <= ev;
  const afterStuck = ev >= D.stuckEv;
  let reached = 0;
  for (let u = 0; u < N; u++) if (lit(u)) reached++;
  const lost = afterStuck ? N - reached : 0;
  const hopsSoFar = D.events.slice(1, ev + 1).filter((x) => x.kind === "hop").length;
  const cur = D.events[ev];
  const repairsShown = D.wd.repairs.filter((_, i) => D.repairEv[i] >= 0 && D.repairEv[i] <= ev);
  const directlyLinked = repairsShown.filter((r) => D.viaRepair[r.child] >= 0).length;
  const lostAtStuck = (D.events[D.stuckEv] as { kind: "stuck"; lost: number }).lost;

  const nodeDelay = (u: number) => {
    if (D.litEv[u] !== ev) return 0;
    const ri = D.viaRepair[u];
    if (ri >= 0) return D.repairOrder[ri] * STAGGER + LINK_MS - 80;
    return HOP_DRAW * 0.6;
  };

  const baseLinks = useMemo(
    () =>
      D.pairs.map(([a, b], k) => (
        <line
          key={k}
          x1={g.X(pts[a].x)}
          y1={g.Y(pts[a].y)}
          x2={g.X(pts[b].x)}
          y2={g.Y(pts[b].y)}
          stroke={T.ink3}
          strokeWidth={0.75}
          style={{ opacity: D.pairGone[k] <= ev ? 0 : 0.38, transition: "opacity 500ms ease-out" }}
        />
      )),
    [D, g, pts, ev],
  );

  const pick = (e: MouseEvent<HTMLDivElement>) => {
    const { x, y } = localXY(e);
    return pickPoint(pts, g, x, y, 12);
  };

  const play = () => {
    started.current = true;
    if (playing) {
      setPlaying(false);
      return;
    }
    if (ev >= last) setEv(0);
    setUntil(last);
    setPlaying(true);
  };
  const repair = () => {
    started.current = true;
    if (ev < D.stuckEv) setEv(D.stuckEv);
    setUntil(last);
    setPlaying(true);
  };

  let read: ReactNode;
  if (cur.kind === "done") read = <>all {N} vectors can be reached</>;
  else if (afterStuck)
    read = (
      <>
        <b style={{ color: T.red }}>{lost}</b> of {N} cannot be reached
      </>
    );
  else
    read = (
      <>
        hop <b>{hopsSoFar}</b> · <b>{reached}</b> of {N} reached
      </>
    );

  let tip: ReactNode = null;
  if (hover >= 0) {
    const u = hover;
    const via = D.viaRepair[u];
    let state: ReactNode;
    if (lit(u))
      state =
        u === wd.root ? (
          <>the root</>
        ) : (
          <>
            reached after <b>{D.hops[u]}</b> hops{via >= 0 && <>, through the new link from {D.parent[u]}</>}
          </>
        );
    else if (afterStuck) state = <span style={{ color: T.red }}>cannot be reached yet</span>;
    else state = <>not reached yet</>;
    tip = (
      <>
        vector <b>{u}</b> · {state} · {wd.built.final[u].length} links out
      </>
    );
  }

  const bar = (w: number, color: string) => (
    <span style={{ width: `${(100 * w) / N}%`, background: color, transition: "width 260ms ease-out" }} />
  );

  return (
    <Figure
      n={n}
      title="Making every vector reachable"
      hint="Play the flood, then Repair"
      controls={
        <>
          <PlayButton playing={playing} onToggle={play} />
          <StepButton
            disabled={ev >= last}
            onClick={() => {
              started.current = true;
              setPlaying(false);
              setEv(Math.min(ev + 1, last));
            }}
          />
          <Button primary={ev === D.stuckEv && !playing} disabled={ev > D.stuckEv} onClick={repair}>
            Repair
          </Button>
          <ResetButton
            onClick={() => {
              started.current = true;
              setPlaying(false);
              setEv(0);
            }}
          />
          <Readout>{read}</Readout>
        </>
      }
      caption={
        <>
          {N} points in 2D whose pruned graph leaves whole clusters cut off from the root. Press Play: the flood follows
          links from the root one hop at a time and what it never reaches turns red; Repair adds links from reachable
          vectors and the flood goes on. The real graph had <b>{fmt(BUILD.unreachableBefore)}</b> unreachable vectors out
          of {fmt(DB.vectors)} ({pct(BUILD.unreachableBefore / DB.vectors, 3)}); in this tiny toy whole clusters are cut
          off, far more than in the real graph.
        </>
      }
    >
      <div ref={vref}>
        <div ref={wref} className={`bf-layout ${stack ? "stack" : ""}`}>
          <div
            className="bf-plot"
            style={{ width: g.W, height: g.H, cursor: "crosshair" }}
            onPointerMove={(e) => setHover(pick(e))}
            onPointerLeave={() => setHover(-1)}
            onClick={(e) => setHover(pick(e))}
          >
            <svg width={g.W} height={g.H}>
              <rect x={g.X(0) + 0.5} y={g.Y(0) + 0.5} width={wd.w * g.s - 1} height={g.s - 1} fill="none" stroke={T.line} />
              <g>{baseLinks}</g>
              <g>
                {Array.from({ length: N }, (_, u) => {
                  const p = D.parent[u];
                  if (p < 0 || D.viaRepair[u] >= 0) return null;
                  const x1 = g.X(pts[p].x);
                  const y1 = g.Y(pts[p].y);
                  const x2 = g.X(pts[u].x);
                  const y2 = g.Y(pts[u].y);
                  const len = Math.hypot(x2 - x1, y2 - y1) + 1;
                  const on = lit(u);
                  return (
                    <line
                      key={u}
                      x1={x1}
                      y1={y1}
                      x2={x2}
                      y2={y2}
                      stroke={T.blue}
                      strokeWidth={1.25}
                      strokeLinecap="round"
                      style={{
                        strokeDasharray: `${len} ${len}`,
                        strokeDashoffset: on ? 0 : len,
                        opacity: on ? 0.8 : 0,
                        transition: on
                          ? `stroke-dashoffset ${HOP_DRAW}ms ease-out, opacity 80ms`
                          : "stroke-dashoffset 200ms ease-in, opacity 200ms 150ms",
                      }}
                    />
                  );
                })}
              </g>
              <g>
                {wd.repairs.map((r, i) => {
                  const x1 = g.X(pts[r.parent].x);
                  const y1 = g.Y(pts[r.parent].y);
                  const x2 = g.X(pts[r.child].x);
                  const y2 = g.Y(pts[r.child].y);
                  const len = Math.hypot(x2 - x1, y2 - y1) + 1;
                  const on = D.repairEv[i] >= 0 && D.repairEv[i] <= ev;
                  const delay = D.repairEv[i] === ev ? D.repairOrder[i] * STAGGER : 0;
                  return (
                    <line
                      key={i}
                      x1={x1}
                      y1={y1}
                      x2={x2}
                      y2={y2}
                      stroke={T.green}
                      strokeWidth={1.8}
                      strokeLinecap="round"
                      style={{
                        strokeDasharray: `${len} ${len}`,
                        strokeDashoffset: on ? 0 : len,
                        opacity: on ? 1 : 0,
                        transition: on
                          ? `stroke-dashoffset ${LINK_MS}ms ease-out ${delay}ms, opacity 60ms ${delay}ms`
                          : "stroke-dashoffset 200ms ease-in, opacity 200ms 150ms",
                      }}
                    />
                  );
                })}
              </g>
              <g>
                {pts.map((p, u) => {
                  const on = lit(u);
                  const fill = on ? T.blue : afterStuck ? T.red : T.ink4;
                  return (
                    <circle
                      key={u}
                      cx={g.X(p.x)}
                      cy={g.Y(p.y)}
                      r={PT_R}
                      style={{ fill, transition: `fill 240ms ease-out ${nodeDelay(u)}ms` }}
                    />
                  );
                })}
              </g>
              <circle cx={g.X(pts[wd.root].x)} cy={g.Y(pts[wd.root].y)} r={6.4} fill="none" stroke={T.red} strokeWidth={1.7} />
              <text
                x={g.X(pts[wd.root].x)}
                y={g.Y(pts[wd.root].y) + 20}
                textAnchor="middle"
                fontSize={12}
                fill={T.red}
                stroke={T.paper2}
                strokeWidth={3}
                paintOrder="stroke"
                style={{ fontWeight: 500 }}
              >
                root
              </text>
              {hover >= 0 && (
                <circle cx={g.X(pts[hover].x)} cy={g.Y(pts[hover].y)} r={5.4} fill="none" stroke={T.ink} strokeWidth={1} />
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
              <span className="bf-label">Reachable from the root</span>
              <div style={{ display: "flex", height: 8, background: T.paper3, margin: "4px 0 8px" }}>
                {bar(reached, T.blue)}
                {bar(lost, T.red)}
              </div>
              {afterStuck ? (
                <div>
                  <span className="bf-big" style={{ color: lost > 0 ? T.red : T.green }}>
                    {lost}
                  </span>{" "}
                  of {N} cannot be reached
                </div>
              ) : (
                <div>
                  <span className="bf-big" style={{ color: T.blue }}>
                    {reached}
                  </span>{" "}
                  of {N} reached after {hopsSoFar} {hopsSoFar === 1 ? "hop" : "hops"}
                </div>
              )}
              <div className="bf-muted">
                {cur.kind === "done"
                  ? "every vector can now be reached from the root"
                  : afterStuck
                    ? `the flood stopped after ${D.events.slice(1, D.stuckEv).filter((x) => x.kind === "hop").length} hops`
                    : "the flood follows out-links, one hop per step"}
              </div>
            </div>
            <div className="bf-block">
              <span className="bf-label">Repairs</span>
              {repairsShown.length ? (
                <>
                  <div>
                    <span className="bf-mono" style={{ color: T.green }}>
                      {repairsShown.length}
                    </span>{" "}
                    new links ({repairsShown.filter((r) => r.replaced === null).length} into free slots,{" "}
                    {repairsShown.filter((r) => r.replaced !== null).length} replacing a link)
                  </div>
                  <div className="bf-mono" style={{ fontSize: 11.5, color: T.ink2, margin: "4px 0" }}>
                    {repairsShown.map((r) => `${r.parent}→${r.child}`).join("  ")}
                  </div>
                  <div className="bf-muted">
                    the other {Math.max(0, lostAtStuck - directlyLinked)} lost vectors are reached through these links
                  </div>
                </>
              ) : (
                <div className="bf-muted">
                  {afterStuck ? "press Repair: each lost group gets a link from its best reachable candidate" : "none yet"}
                </div>
              )}
            </div>
            <div className="bf-block">
              <span className="bf-label">Real graph</span>
              <div>
                <span className="bf-mono">{fmt(BUILD.unreachableBefore)}</span> of{" "}
                <span className="bf-mono">{fmt(DB.vectors)}</span> vectors could not be reached (
                {pct(BUILD.unreachableBefore / DB.vectors, 3)})
              </div>
              <div className="bf-muted">each got a link from its best reachable candidate, repeated until all were reachable</div>
            </div>
          </div>
        </div>
      </div>
    </Figure>
  );
}
