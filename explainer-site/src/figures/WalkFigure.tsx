import { useEffect, useMemo, useRef, useState } from "react";
import { Figure } from "../components/Figure";
import { PlayButton, ResetButton, Seg, Slider, Spacer, StepButton } from "../components/controls";
import { WALK_STATS } from "../data/real";
import { edgePairs } from "../lib/graph";
import { useInView, useInterval, useWidth } from "../lib/hooks";
import { dist, type P } from "../lib/points";
import { T, alpha as A } from "../lib/theme";
import { recallAt, trueTopK, walk, type WalkResult } from "../lib/walk";
import { seedsFor, world } from "../lib/world";

const SEEDS = 2;
const SPEEDS = { slow: 1100, normal: 620, fast: 220 } as const;
type Speed = keyof typeof SPEEDS;
const d3 = (x: number) => x.toFixed(3);

function runWalk(q: P, L: number): WalkResult {
  const wd = world("main");
  return walk(wd.adj, wd.pts, q, L, seedsFor(wd, q, SEEDS));
}

export default function WalkFigure({ n }: { n: string }) {
  const wd = useMemo(() => world("main"), []);
  const pts = wd.pts;

  // default query: on the data, a walk that travels a while and still finds all 10
  const defaultQ = useMemo(() => {
    let best: P = { x: 0.8, y: 0.5 };
    let bestLen = -1;
    for (let gx = 0; gx < 12; gx++) {
      for (let gy = 0; gy < 7; gy++) {
        const q = { x: 0.12 + (gx / 11) * (wd.w - 0.24), y: 0.12 + (gy / 6) * 0.76 };
        const near = pts.reduce((m, p) => Math.min(m, dist(p, q)), Infinity);
        if (near > 0.025) continue;
        const r = runWalk(q, 12);
        const found = r.final.slice(0, 10).map((s) => s.id);
        if (recallAt(found, trueTopK(pts, q, 10)) < 1) continue;
        if (r.frames.length > bestLen) {
          bestLen = r.frames.length;
          best = q;
        }
      }
    }
    return best;
  }, [pts, wd.w]);

  const [q, setQ] = useState<P>(defaultQ);
  const [L, setL] = useState(12);
  const [speed, setSpeed] = useState<Speed>("normal");
  const [f, setF] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [frameRef, inView] = useInView<HTMLDivElement>();
  const [boxRef, width] = useWidth<HTMLDivElement>(960);
  const drag = useRef<{ down: boolean; moved: boolean; x: number; y: number }>({ down: false, moved: false, x: 0, y: 0 });

  const res = useMemo(() => runWalk(q, L), [q, L]);
  const frames = res.frames;
  const last = frames.length - 1;
  const cur = Math.min(f, last);
  const fr = frames[cur];
  const done = cur === last;

  const truth = useMemo(() => trueTopK(pts, q, 10), [pts, q]);
  const found = res.final.slice(0, 10).map((s) => s.id);
  const recall = recallAt(found, truth);

  useEffect(() => {
    if (inView) {
      setF(0);
      setPlaying(true);
    }
  }, [inView]);

  useInterval(playing, SPEEDS[speed], () => {
    setF((x) => {
      if (x >= last) {
        setPlaying(false);
        return last;
      }
      return x + 1;
    });
  });

  // when each vector was opened / scored, and whether it got into the list when scored
  const meta = useMemo(() => {
    const openedAt = new Map<number, number>();
    const scoredAt = new Map<number, number>();
    const fate = new Map<number, "in" | "out">();
    res.seeds.forEach((s) => {
      scoredAt.set(s, 0);
      fate.set(s, "in");
    });
    frames.forEach((x, i) => {
      if (i === 0) return;
      openedAt.set(x.v, i);
      x.nbrs.forEach((nb) => {
        scoredAt.set(nb.u, i);
        fate.set(nb.u, nb.fate);
      });
    });
    return { openedAt, scoredAt, fate };
  }, [res, frames]);

  // layout
  const narrow = width < 820;
  const sideW = narrow ? width : 300;
  const gw = narrow ? width : width - sideW - 22;
  const gh = Math.round(gw / wd.w);
  const pad = 10;
  const sx = (gw - 2 * pad) / wd.w;
  const sy = gh - 2 * pad;
  const X = (x: number) => pad + x * sx;
  const Y = (y: number) => pad + y * sy;
  const scale = Math.min(sx, sy);

  const baseEdges = useMemo(() => {
    let d = "";
    for (const [a, b] of edgePairs(wd.adj)) d += `M${X(pts[a].x).toFixed(1)} ${Y(pts[a].y).toFixed(1)}L${X(pts[b].x).toFixed(1)} ${Y(pts[b].y).toFixed(1)}`;
    return d;
  }, [wd, gw, gh]); // eslint-disable-line react-hooks/exhaustive-deps

  const exploredEdges = useMemo(() => {
    let d = "";
    for (let i = 1; i < cur; i++) {
      const v = frames[i].v;
      for (const u of wd.adj[v]) d += `M${X(pts[v].x).toFixed(1)} ${Y(pts[v].y).toFixed(1)}L${X(pts[u].x).toFixed(1)} ${Y(pts[u].y).toFixed(1)}`;
    }
    return d;
  }, [frames, cur, gw, gh]); // eslint-disable-line react-hooks/exhaustive-deps

  const inList = new Set(fr.list.map((s) => s.id));
  const nextUp = fr.list.find((s) => !(meta.openedAt.get(s.id)! <= cur));
  const full = fr.list.length >= L;
  const barD = full ? -fr.bar : null;
  const truthSet = new Set(truth);
  const foundSet = new Set(found);

  // pointer: click to replay from a new spot, drag to watch the result follow the query
  const toWorld = (e: React.PointerEvent<SVGSVGElement>): P => {
    const r = e.currentTarget.getBoundingClientRect();
    const x = ((e.clientX - r.left) * (gw / r.width) - pad) / sx;
    const y = ((e.clientY - r.top) * (gh / r.height) - pad) / sy;
    return { x: Math.max(0.01, Math.min(wd.w - 0.01, x)), y: Math.max(0.01, Math.min(0.99, y)) };
  };
  const onDown = (e: React.PointerEvent<SVGSVGElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    drag.current = { down: true, moved: false, x: e.clientX, y: e.clientY };
    setPlaying(false);
    setQ(toWorld(e));
    setF(Infinity);
  };
  const onMove = (e: React.PointerEvent<SVGSVGElement>) => {
    const d = drag.current;
    if (!d.down) return;
    if (Math.hypot(e.clientX - d.x, e.clientY - d.y) > 4) d.moved = true;
    setQ(toWorld(e));
  };
  const onUp = () => {
    const d = drag.current;
    if (!d.down) return;
    d.down = false;
    if (!d.moved) {
      setF(0);
      setPlaying(true);
    }
  };

  // what is happening, in words
  let story: React.ReactNode;
  if (cur === 0) {
    story = (
      <>
        <b>Start.</b> Score the {res.seeds.length} seeds: the entry points closest to the query, plus the root. They are
        the first candidates in the list.
      </>
    );
  } else {
    const newIn = fr.nbrs.filter((x) => x.fate === "in").length;
    const newOut = fr.nbrs.length - newIn;
    const seen = wd.adj[fr.v].length - fr.nbrs.length;
    story = (
      <>
        <b>Step {cur}.</b> Open #{fr.v}, the best candidate not opened yet (distance {d3(-fr.vScore)}). Its list has{" "}
        {wd.adj[fr.v].length} links{seen ? `, ${seen} already seen` : ""}. Of the {fr.nbrs.length} new ones,{" "}
        <span style={{ color: T.ochre, fontWeight: 600 }}>{newIn} enter the list</span>
        {newOut ? (
          <>
            {" "}
            and <span style={{ color: T.ink3, fontWeight: 600 }}>{newOut} are worse than the bar</span>
          </>
        ) : null}
        .
      </>
    );
  }
  if (done && !playing) {
    story = (
      <>
        <b>Stop.</b>{" "}
        {res.stop === "list"
          ? `Every candidate in the list has been opened, so nothing left can improve it.`
          : `No candidates left to open.`}{" "}
        The walk opened {last} of {pts.length} lists and scored {fr.scored} vectors. Its 10 best contain{" "}
        <b style={{ color: recall === 1 ? T.green : T.red }}>{Math.round(recall * 10)} of the true 10 nearest</b>
        {recall < 1 ? ". Raise L and the walk looks wider and finds them." : "."}
      </>
    );
  }

  const listRows = fr.list;
  const rowH = Math.max(7, Math.min(21, Math.floor(318 / Math.max(L, 1))));
  const showText = rowH >= 14;
  const maxD = Math.max(1e-6, -frames[0].list[frames[0].list.length - 1]?.s || 0.3, ...listRows.map((s) => -s.s));

  const real = WALK_STATS[136];

  return (
    <Figure
      n={n}
      title="The graph walk"
      hint="Click to move the query · drag to watch the answer follow"
      controls={
        <>
          <PlayButton
            playing={playing}
            onToggle={() => {
              if (!playing && cur >= last) setF(0);
              setPlaying(!playing);
            }}
          />
          <StepButton onClick={() => setF(Math.min(last, cur + 1))} disabled={cur >= last} />
          <ResetButton
            onClick={() => {
              setPlaying(false);
              setF(0);
            }}
          />
          <Slider
            label="List width L"
            min={10}
            max={48}
            step={1}
            value={L}
            onChange={(v) => {
              setL(v);
              setPlaying(false);
              setF(Infinity);
            }}
          />
          <Seg
            value={speed}
            onChange={setSpeed}
            options={[
              { value: "slow", label: "Slow" },
              { value: "normal", label: "Normal" },
              { value: "fast", label: "Fast" },
            ]}
          />
          <Spacer />
          <span className="readout">
            opened <b>{cur}</b> · scored <b>{fr.scored}</b> of {pts.length}
          </span>
        </>
      }
      caption={
        <>
          A best-first walk over the toy graph. Blue vectors have been <b>opened</b> (their neighbour list read); ochre
          ones are in the <b>candidate list</b>; grey rings were scored but did not make the list. The dashed red circle
          is the bar: once the list is full, a neighbour must land inside it to get in, and the circle shrinks as better
          candidates arrive. When every candidate inside has been opened, the walk stops. On the real index at L = 136
          it opens {real.expanded} lists and scores {Math.round(real.scored).toLocaleString("en-US")} of 20,000,000 vectors.
        </>
      }
    >
      <div ref={frameRef}>
        <div ref={boxRef} style={{ display: "flex", flexDirection: narrow ? "column" : "row", gap: 22 }}>
          <svg
            width={gw}
            height={gh}
            viewBox={`0 0 ${gw} ${gh}`}
            style={{ flex: "none", touchAction: "none", cursor: "crosshair", background: T.paper2, borderRadius: 4 }}
            onPointerDown={onDown}
            onPointerMove={onMove}
            onPointerUp={onUp}
            onPointerCancel={onUp}
          >
            <style>{`
              @keyframes walk-draw { from { stroke-dashoffset: 1; } to { stroke-dashoffset: 0; } }
              @keyframes walk-pulse { from { r: 5px; opacity: .9; } to { r: 22px; opacity: 0; } }
              @keyframes walk-pop { 0% { transform: scale(.2); } 70% { transform: scale(1.35); } 100% { transform: scale(1); } }
            `}</style>
            <path d={baseEdges} stroke={A(T.ink, 0.085)} strokeWidth={0.8} fill="none" />
            <path d={exploredEdges} stroke={A(T.blue, 0.26)} strokeWidth={1} fill="none" />

            {barD !== null && (
              <circle
                cx={X(q.x)}
                cy={Y(q.y)}
                r={barD * scale}
                fill={A(T.red, 0.03)}
                stroke={A(T.red, 0.55)}
                strokeDasharray="5 4"
                style={{ transition: drag.current.down ? "none" : "r .45s cubic-bezier(.22,.8,.24,1)" }}
              />
            )}

            {cur > 0 &&
              wd.adj[fr.v].map((u) => (
                <line
                  key={`${cur}-${fr.v}-${u}`}
                  x1={X(pts[fr.v].x)}
                  y1={Y(pts[fr.v].y)}
                  x2={X(pts[u].x)}
                  y2={Y(pts[u].y)}
                  stroke={T.blue}
                  strokeWidth={1.6}
                  pathLength={1}
                  strokeDasharray="1"
                  style={{ animation: drag.current.down ? "none" : "walk-draw .4s ease-out both" }}
                />
              ))}

            {pts.map((p, i) => {
              const opened = (meta.openedAt.get(i) ?? Infinity) <= cur;
              const scored = (meta.scoredAt.get(i) ?? Infinity) <= cur;
              const listed = inList.has(i);
              const fresh = meta.scoredAt.get(i) === cur && cur > 0;
              const x = X(p.x);
              const y = Y(p.y);
              if (opened) return <circle key={i} cx={x} cy={y} r={3.6} fill={T.blue} />;
              if (listed)
                return (
                  <circle
                    key={`${i}-${fresh ? cur : "l"}`}
                    cx={x}
                    cy={y}
                    r={3.6}
                    fill={T.ochre}
                    style={{ transformOrigin: `${x}px ${y}px`, animation: fresh ? "walk-pop .45s ease-out both" : undefined }}
                  />
                );
              if (scored) return <circle key={i} cx={x} cy={y} r={3.2} fill={T.paper2} stroke={T.ink3} strokeWidth={1} />;
              return <circle key={i} cx={x} cy={y} r={2} fill={A(T.ink, 0.3)} />;
            })}

            {/* entry points */}
            {wd.entries.map((e) => (
              <rect
                key={`e-${e}`}
                x={X(pts[e].x) - 5}
                y={Y(pts[e].y) - 5}
                width={10}
                height={10}
                fill="none"
                stroke={res.seeds.includes(e) ? T.green : A(T.ink, 0.35)}
                strokeWidth={res.seeds.includes(e) ? 1.6 : 1}
              />
            ))}

            {/* the vector being opened */}
            {cur > 0 && (
              <>
                <circle
                  key={`pulse-${cur}`}
                  cx={X(pts[fr.v].x)}
                  cy={Y(pts[fr.v].y)}
                  r={5}
                  fill="none"
                  stroke={T.blue}
                  strokeWidth={1.5}
                  style={{ animation: drag.current.down ? "none" : "walk-pulse .8s ease-out both" }}
                />
                <circle cx={X(pts[fr.v].x)} cy={Y(pts[fr.v].y)} r={5.5} fill={T.blue} stroke={T.paper2} strokeWidth={1.5} />
              </>
            )}

            {/* answer vs truth once finished */}
            {done &&
              truth.map((t) => (
                <circle
                  key={`t-${t}`}
                  cx={X(pts[t].x)}
                  cy={Y(pts[t].y)}
                  r={7}
                  fill="none"
                  stroke={T.red}
                  strokeWidth={foundSet.has(t) ? 1.4 : 1.6}
                  strokeDasharray={foundSet.has(t) ? undefined : "2.5 2"}
                />
              ))}

            {/* query */}
            <g transform={`translate(${X(q.x)},${Y(q.y)})`} pointerEvents="none">
              <line x1={-11} x2={-4} y1={0} y2={0} stroke={T.red} strokeWidth={1.5} />
              <line x1={4} x2={11} y1={0} y2={0} stroke={T.red} strokeWidth={1.5} />
              <line y1={-11} y2={-4} x1={0} x2={0} stroke={T.red} strokeWidth={1.5} />
              <line y1={4} y2={11} x1={0} x2={0} stroke={T.red} strokeWidth={1.5} />
              <circle r={3} fill={T.red} />
              <text x={9} y={-9} fontSize={11} fontWeight={600} fill={T.red}>
                query
              </text>
            </g>
          </svg>

          <div style={{ width: sideW, flex: "none", fontFamily: "var(--sans)", display: "flex", flexDirection: "column", gap: 12 }}>
            <div>
              <div
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  fontSize: 11,
                  letterSpacing: "0.08em",
                  textTransform: "uppercase",
                  color: T.ink3,
                  paddingBottom: 6,
                  borderBottom: `1px solid ${T.line}`,
                }}
              >
                <span>Candidate list</span>
                <span className="mono" style={{ letterSpacing: 0, textTransform: "none" }}>
                  {listRows.length} / {L}
                </span>
              </div>
              <div style={{ marginTop: 6 }}>
                {listRows.map((s, i) => {
                  const opened = (meta.openedAt.get(s.id) ?? Infinity) <= cur;
                  const isNext = nextUp?.id === s.id && !done;
                  const isBar = full && i === listRows.length - 1;
                  const fresh = meta.scoredAt.get(s.id) === cur && cur > 0;
                  const d = -s.s;
                  const hit = done && truthSet.has(s.id) && i < 10;
                  return (
                    <div
                      key={s.id}
                      style={{
                        display: "grid",
                        gridTemplateColumns: showText ? "18px 12px 1fr 44px" : "1fr",
                        alignItems: "center",
                        gap: 6,
                        height: rowH,
                        fontSize: 11.5,
                        color: T.ink2,
                        background: isNext ? A(T.blue, 0.08) : "transparent",
                        animation: fresh ? "walk-row .6s ease-out" : undefined,
                      }}
                    >
                      {showText && (
                        <span className="mono" style={{ fontSize: 11, color: i < 10 ? T.ink : T.ink4 }}>
                          {i + 1}
                        </span>
                      )}
                      {showText && (
                        <span
                          style={{
                            width: 8,
                            height: 8,
                            borderRadius: "50%",
                            background: opened ? T.blue : "transparent",
                            border: `1.5px solid ${opened ? T.blue : T.ochre}`,
                          }}
                        />
                      )}
                      <span style={{ position: "relative", height: Math.max(4, rowH - 8), background: T.paper3, borderRadius: 2 }}>
                        <span
                          style={{
                            position: "absolute",
                            inset: 0,
                            width: `${Math.min(100, (d / maxD) * 100)}%`,
                            background: hit ? T.red : opened ? A(T.blue, 0.75) : A(T.ochre, 0.85),
                            borderRadius: 2,
                            transition: "width .45s cubic-bezier(.22,.8,.24,1), background .3s",
                          }}
                        />
                      </span>
                      {showText && (
                        <span className="mono" style={{ fontSize: 11, textAlign: "right", color: isBar ? T.red : T.ink2 }}>
                          {d3(d)}
                        </span>
                      )}
                    </div>
                  );
                })}
              </div>
              <div style={{ display: "flex", gap: 14, marginTop: 8, fontSize: 11.5, color: T.ink3 }}>
                <span>
                  <span style={{ color: T.blue }}>●</span> opened
                </span>
                <span>
                  <span style={{ color: T.ochre }}>○</span> waiting
                </span>
                {full && (
                  <span>
                    <span style={{ color: T.red }}>{d3(barD!)}</span> = bar
                  </span>
                )}
              </div>
            </div>
            <div
              style={{
                padding: "10px 12px",
                background: T.paper3,
                borderRadius: 4,
                fontSize: 12.5,
                lineHeight: 1.5,
                color: T.ink2,
                minHeight: 96,
              }}
            >
              {story}
            </div>
          </div>
        </div>
      </div>
      <style>{`@keyframes walk-row { from { background: ${A(T.ochre, 0.3)}; } to { background: transparent; } }`}</style>
    </Figure>
  );
}
