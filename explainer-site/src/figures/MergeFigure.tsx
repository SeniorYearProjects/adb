import { useEffect, useMemo, useRef, useState, type MouseEvent } from "react";
import { Figure } from "../components/Figure";
import { PlayButton, Readout, Seg } from "../components/controls";
import { BUILD } from "../data/real";
import { clamp, easeOut, fmt } from "../lib/format";
import { useCanvas, useInView, useWidth } from "../lib/hooks";
import type { Adj } from "../lib/graph";
import { T, alpha } from "../lib/theme";
import { world } from "../lib/world";
import { PT_R, Tip, frameRect, localXY, makeGeo, pickPoint, plotLayout, useDrawLoop } from "./BuildFigures.shared";

const STATES = [
  { label: `Forward (α = ${BUILD.alpha})`, short: "Forward", real: `≤ ${BUILD.degree}` },
  { label: "+ Reverse", short: "+ Reverse", real: `+ ≤ ${BUILD.reverseCap}` },
  { label: "Merged, pruned again", short: "Merged", real: `≤ ${BUILD.degree}` },
  { label: `Thinned (α = ${BUILD.sparsifyAlpha})`, short: "Thinned", real: `${BUILD.avgDegree} avg` },
];
const TRANS = 720;
const FLASH = 180;
const AUTO_STEP = 1900;

type St = { out: Adj; inn: Adj; keys: Set<number>; list: Int32Array; count: number; avg: number };
type Data = { states: St[]; revOnly: Set<number>; n: number };

function mkState(out: Adj, n: number): St {
  const keys = new Set<number>();
  const inn: Adj = Array.from({ length: n }, () => []);
  const flat: number[] = [];
  out.forEach((l, p) =>
    l.forEach((q) => {
      keys.add(p * n + q);
      inn[q].push(p);
      flat.push(p, q);
    }),
  );
  return { out, inn, keys, list: Int32Array.from(flat), count: flat.length / 2, avg: flat.length / 2 / Math.max(1, n) };
}

let cached: Data | null = null;
function data(): Data {
  if (cached) return cached;
  const { built, pts } = world("main");
  const n = pts.length;
  const union = built.fwd.map((f, p) => Array.from(new Set([...f, ...built.rev[p]])));
  const states = [built.fwd, union, built.merged, built.final].map((a) => mkState(a, n));
  const revOnly = new Set<number>();
  for (const k of states[1].keys) if (!states[0].keys.has(k)) revOnly.add(k);
  cached = { states, revOnly, n };
  return cached;
}

// Directed link drawn as a full line, nudged sideways so a pair of opposite
// links shows as two parallel lines; arrowhead at the target.
function linkPath(x1: number, y1: number, x2: number, y2: number) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const L = Math.hypot(dx, dy) || 1;
  const ux = dx / L;
  const uy = dy / L;
  const ox = -uy * 1.6;
  const oy = ux * 1.6;
  const ax = x1 + ox + ux * (PT_R + 1);
  const ay = y1 + oy + uy * (PT_R + 1);
  const tx = x2 + ox - ux * (PT_R + 2);
  const ty = y2 + oy - uy * (PT_R + 2);
  const bx = tx - ux * 5.5;
  const by = ty - uy * 5.5;
  return {
    line: `M${ax.toFixed(1)},${ay.toFixed(1)}L${bx.toFixed(1)},${by.toFixed(1)}`,
    head: `M${tx.toFixed(1)},${ty.toFixed(1)}L${(bx - uy * 2.6).toFixed(1)},${(by + ux * 2.6).toFixed(1)}L${(bx + uy * 2.6).toFixed(1)},${(by - ux * 2.6).toFixed(1)}Z`,
  };
}

export default function MergeFigure({ n }: { n: string }) {
  const wd = world("main");
  const pts = wd.pts;
  const D = data();
  const N = D.n;

  const [st, setSt] = useState(0);
  const [prev, setPrev] = useState(0);
  const [auto, setAuto] = useState(false);
  const [hover, setHover] = useState(-1);

  const [vref, inView] = useInView<HTMLDivElement>({ margin: "0px 0px -15% 0px" });
  const [wref, bw] = useWidth<HTMLDivElement>(900);
  const { stack, plotW, sideW } = plotLayout(bw, 250);
  const g = useMemo(() => makeGeo(plotW, wd.w), [plotW, wd.w]);
  const [cref, ctx] = useCanvas(g.W, g.H);

  const anim = useRef({ from: 0, to: 0, t0: -1e9 });

  const kick = useDrawLoop((now) => {
    const c = ctx();
    if (!c) return false;
    const a = anim.current;
    const el = now - a.t0;
    const S = D.states[a.to];
    const F = D.states[a.from];
    const moving = a.from !== a.to && el < TRANS;
    const dim = hover >= 0 ? 0.3 : 1;
    const grow = easeOut(clamp((el - 80) / (TRANS - 200), 0, 1));
    c.clearRect(0, 0, g.W, g.H);
    frameRect(c, g, wd.w);

    const blue = new Path2D();
    const ochre = new Path2D();
    const gone = new Path2D();
    const half = (path: Path2D, p: number, q: number, t: number) => {
      const x1 = g.X(pts[p].x);
      const y1 = g.Y(pts[p].y);
      const mx = (x1 + g.X(pts[q].x)) / 2;
      const my = (y1 + g.Y(pts[q].y)) / 2;
      path.moveTo(x1, y1);
      path.lineTo(x1 + (mx - x1) * t, y1 + (my - y1) * t);
    };
    const L = S.list;
    for (let k = 0; k < L.length; k += 2) {
      const p = L[k];
      const q = L[k + 1];
      const key = p * N + q;
      const t = moving && !F.keys.has(key) ? grow : 1;
      if (t <= 0) continue;
      half(a.to === 1 && D.revOnly.has(key) ? ochre : blue, p, q, t);
    }
    const goneA = el < FLASH ? 0.9 : 0.9 * (1 - clamp((el - FLASH) / (TRANS - FLASH), 0, 1));
    if (moving && goneA > 0.01) {
      const FL = F.list;
      for (let k = 0; k < FL.length; k += 2) {
        if (!S.keys.has(FL[k] * N + FL[k + 1])) half(gone, FL[k], FL[k + 1], 1);
      }
    }
    c.lineCap = "round";
    c.strokeStyle = alpha(T.blue, 0.5 * dim);
    c.lineWidth = 0.85;
    c.stroke(blue);
    c.strokeStyle = alpha(T.ochre, 0.9 * dim);
    c.lineWidth = 1.1;
    c.stroke(ochre);
    if (moving && goneA > 0.01) {
      c.strokeStyle = alpha(T.red, goneA);
      c.lineWidth = 1.2;
      c.stroke(gone);
    }

    c.beginPath();
    for (let i = 0; i < N; i++) {
      const x = g.X(pts[i].x);
      const y = g.Y(pts[i].y);
      c.moveTo(x + PT_R, y);
      c.arc(x, y, PT_R, 0, Math.PI * 2);
    }
    c.fillStyle = hover >= 0 ? alpha(T.ink3, 0.55) : T.ink2;
    c.fill();
    return el < TRANS;
  });

  useEffect(() => {
    kick();
  });

  const go = (i: number) => {
    const a = anim.current;
    if (i === a.to && performance.now() - a.t0 > TRANS) return;
    a.from = a.to;
    a.to = i;
    a.t0 = performance.now();
    setPrev(st);
    setSt(i);
    kick();
  };

  useEffect(() => {
    if (!auto) return;
    if (st >= STATES.length - 1) {
      setAuto(false);
      return;
    }
    const id = window.setTimeout(() => go(st + 1), st === 0 ? 900 : AUTO_STEP);
    return () => window.clearTimeout(id);
  }, [auto, st]);

  const started = useRef(false);
  useEffect(() => {
    if (!inView || started.current) return;
    started.current = true;
    setAuto(true);
  }, [inView]);

  const pick = (e: MouseEvent<HTMLDivElement>) => {
    const { x, y } = localXY(e);
    return pickPoint(pts, g, x, y, 12);
  };

  const S = D.states[st];
  const P = D.states[prev];
  const added = useMemo(() => {
    let c = 0;
    for (const k of S.keys) if (!P.keys.has(k)) c++;
    return c;
  }, [S, P]);
  const removed = useMemo(() => {
    let c = 0;
    for (const k of P.keys) if (!S.keys.has(k)) c++;
    return c;
  }, [S, P]);
  const maxAvg = Math.max(...D.states.map((s) => s.avg));

  const hv = hover >= 0 ? hover : -1;
  const outs = hv >= 0 ? S.out[hv] : [];
  const ins = hv >= 0 ? S.inn[hv] : [];

  const controls = (
    <>
      <Seg
        value={st}
        options={STATES.map((s, i) => ({ value: i, label: bw < 560 ? s.short : s.label }))}
        onChange={(i) => {
          started.current = true;
          setAuto(false);
          go(i);
        }}
      />
      <PlayButton
        playing={auto}
        label={["Play all", "Pause"]}
        onToggle={() => {
          started.current = true;
          if (auto) setAuto(false);
          else {
            if (st >= STATES.length - 1) go(0);
            setAuto(true);
          }
        }}
      />
      <Readout>
        <b>{fmt(S.avg, 2)}</b> links per vector · {fmt(S.count)} links
      </Readout>
    </>
  );

  return (
    <Figure
      n={n}
      title="Reverse, merge, thin out"
      hint="hover a vector"
      controls={controls}
      caption={
        <>
          {N} points in 2D; each link is drawn from its vector to the midpoint, so a one-way link is half a line. Step
          through the four states and hover a vector to see its out-links (blue) and the links pointing at it (ochre).
          Every link the walk follows costs the bytes of a code, so a sparser graph is cheaper to walk: the real graph ends
          at {BUILD.avgDegree} links on average (cap {BUILD.degree}), and a 2D toy needs far fewer links than 64 dimensions.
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
            <canvas ref={cref} />
            <svg width={g.W} height={g.H} style={{ pointerEvents: "none" }}>
              {hv >= 0 && (
                <g>
                  {ins.map((p) => {
                    const lp = linkPath(g.X(pts[p].x), g.Y(pts[p].y), g.X(pts[hv].x), g.Y(pts[hv].y));
                    return (
                      <g key={`i${p}`}>
                        <path d={lp.line} stroke={T.ochre} strokeWidth={1.4} fill="none" />
                        <path d={lp.head} fill={T.ochre} />
                        <circle cx={g.X(pts[p].x)} cy={g.Y(pts[p].y)} r={4.4} fill="none" stroke={T.ochre} strokeWidth={1.3} />
                      </g>
                    );
                  })}
                  {outs.map((q) => {
                    const lp = linkPath(g.X(pts[hv].x), g.Y(pts[hv].y), g.X(pts[q].x), g.Y(pts[q].y));
                    return (
                      <g key={`o${q}`}>
                        <path d={lp.line} stroke={T.blue} strokeWidth={1.4} fill="none" />
                        <path d={lp.head} fill={T.blue} />
                        <circle cx={g.X(pts[q].x)} cy={g.Y(pts[q].y)} r={4.4} fill="none" stroke={T.blue} strokeWidth={1.3} />
                      </g>
                    );
                  })}
                  <circle cx={g.X(pts[hv].x)} cy={g.Y(pts[hv].y)} r={4.4} fill={T.paper2} />
                  <circle cx={g.X(pts[hv].x)} cy={g.Y(pts[hv].y)} r={3.4} fill={T.ink} />
                </g>
              )}
            </svg>
            {hv >= 0 && (
              <Tip x={g.X(pts[hv].x)} y={g.Y(pts[hv].y)} W={g.W}>
                vector <b>{hv}</b> · <span style={{ color: T.blue }}>{outs.length} out</span> ·{" "}
                <span style={{ color: T.ochre }}>{ins.length} pointing at it</span>
              </Tip>
            )}
          </div>
          <div className="bf-side" style={stack ? undefined : { width: sideW }}>
            <div className="bf-block">
              <span className="bf-label">Links per vector</span>
              <div
                style={{ display: "grid", gridTemplateColumns: "1fr 44px 64px", gap: 8, fontSize: 11, color: T.ink3, paddingBottom: 3 }}
              >
                <span />
                <span style={{ textAlign: "right" }}>toy 2D</span>
                <span style={{ textAlign: "right" }}>real 64-d</span>
              </div>
              {STATES.map((s, i) => (
                <button
                  key={i}
                  type="button"
                  className={`bf-rowbtn ${i === st ? "on" : ""}`}
                  style={{ gridTemplateColumns: "1fr 44px 64px" }}
                  onClick={() => {
                    started.current = true;
                    setAuto(false);
                    go(i);
                  }}
                >
                  <span>
                    {s.label}
                    <span
                      style={{
                        display: "block",
                        height: 3,
                        marginTop: 3,
                        width: `${(100 * D.states[i].avg) / maxAvg}%`,
                        background: i === st ? (i === 1 ? T.ochre : T.blue) : T.line2,
                        transition: "background 0.2s",
                      }}
                    />
                  </span>
                  <span className="bf-mono" style={{ textAlign: "right" }}>
                    {fmt(D.states[i].avg, 2)}
                  </span>
                  <span className="bf-mono" style={{ textAlign: "right" }}>
                    {s.real}
                  </span>
                </button>
              ))}
            </div>
            <div className="bf-block">
              <span className="bf-label">This state</span>
              <div>
                <span className="bf-mono">{fmt(S.count)}</span> links among {N} vectors
              </div>
              {st !== prev && (
                <div className="bf-muted">
                  {added > 0 && (
                    <>
                      <span className="bf-mono" style={{ color: st === 1 ? T.ochre : T.blue }}>
                        +{fmt(added)}
                      </span>{" "}
                      {st === 1 && prev === 0 ? "reverse links" : "links"}
                    </>
                  )}
                  {added > 0 && removed > 0 && " · "}
                  {removed > 0 && (
                    <>
                      <span className="bf-mono" style={{ color: T.red }}>
                        −{fmt(removed)}
                      </span>{" "}
                      {st > prev && st >= 2 ? "removed by the prune" : "links"}
                    </>
                  )}{" "}
                  since “{STATES[prev].short}”
                </div>
              )}
            </div>
            <div className="bf-block">
              <span className="bf-label">Real graph</span>
              <div>
                at most <span className="bf-mono">{BUILD.degree}</span> links, <span className="bf-mono">{BUILD.avgDegree}</span>{" "}
                on average after thinning
              </div>
              <div className="bf-muted">fewer links per step means fewer codes read per step</div>
            </div>
          </div>
        </div>
      </div>
    </Figure>
  );
}
