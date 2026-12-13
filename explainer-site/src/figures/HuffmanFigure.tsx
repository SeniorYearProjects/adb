import { motion } from "motion/react";
import { useEffect, useMemo, useRef, useState, type PointerEvent as RPointerEvent } from "react";
import { Figure } from "../components/Figure";
import { PlayButton, Readout, ResetButton, Seg, Slider, Spacer, StepButton } from "../components/controls";
import { GAP_EXAMPLE } from "../data/real";
import { bin, clamp, fmt } from "../lib/format";
import { useInView, usePrefersReducedMotion, useRaf, useWidth } from "../lib/hooks";
import { canonicalCodes, gapCodeLengths, type HuffAttempt, type HuffNode } from "../lib/huffman";
import { T, alpha } from "../lib/theme";
import { MONO } from "./DiskFigure.files";
import { classColor, classHi, classLo, compactPow, payloadColor } from "./GapFigure.classes";

const CLASSES = Array.from({ length: 25 }, (_, i) => i + 1);
const LOGMAX = 5.5; // bars go up to ~316,000
const MAX_COUNT = 300_000;

type Preset = "example" | "flat" | "steep" | "custom";
const PRESETS: Record<Exclude<Preset, "custom">, number[]> = {
  example: GAP_EXAMPLE.exampleCounts.slice(),
  flat: Array.from({ length: 26 }, (_, c) => (c === 0 ? 0 : 5000)),
  steep: Array.from({ length: 26 }, (_, c) => (c === 0 ? 0 : Math.round(100_000 * 0.5 ** (c - 1)))),
};

const SEC = {
  fontFamily: "var(--sans)",
  fontSize: 11,
  letterSpacing: "0.08em",
  textTransform: "uppercase" as const,
  color: T.ink3,
};

function compactCount(v: number): string {
  if (v < 1000) return String(v);
  if (v < 10_000) return `${(v / 1000).toFixed(1).replace(/\.0$/, "")}k`;
  return `${Math.round(v / 1000)}k`;
}

// The merge tree of one attempt: leaf order (no crossing lines), node positions.
type Tree = {
  order: number[]; // classes, top to bottom
  row: Map<number, number>; // class -> row
  mergeOf: Map<HuffNode, number>;
  y: (nd: HuffNode) => number; // row units (leaves 0..24)
  depthPath: (c: number) => number[]; // merges above a class
};

function treeOf(att: HuffAttempt): Tree {
  const children = new Map<HuffNode, [HuffNode, HuffNode]>();
  const mergeOf = new Map<HuffNode, number>();
  att.merges.forEach((m, i) => {
    children.set(m.merged, [m.a, m.b]);
    mergeOf.set(m.merged, i);
  });
  const order: number[] = [];
  const visit = (nd: HuffNode) => {
    const ch = children.get(nd);
    if (!ch) {
      order.push(nd.classes[0]);
      return;
    }
    visit(ch[0]);
    visit(ch[1]);
  };
  if (att.merges.length) visit(att.merges[att.merges.length - 1].merged);
  const row = new Map<number, number>();
  order.forEach((c, i) => row.set(c, i));
  const yCache = new Map<HuffNode, number>();
  const y = (nd: HuffNode): number => {
    const hit = yCache.get(nd);
    if (hit !== undefined) return hit;
    const ch = children.get(nd);
    const v = ch ? (y(ch[0]) + y(ch[1])) / 2 : row.get(nd.classes[0]) ?? 0;
    yCache.set(nd, v);
    return v;
  };
  const depthPath = (c: number) => att.merges.map((m, i) => (m.merged.classes.includes(c) ? i : -1)).filter((i) => i >= 0);
  return { order, row, mergeOf, y, depthPath };
}

export default function HuffmanFigure({ n }: { n: string }) {
  const [wRef, W] = useWidth<HTMLDivElement>(960);
  const [viewRef, inView] = useInView<HTMLDivElement>({ margin: "0px 0px -20% 0px" });
  const reduced = usePrefersReducedMotion();

  const [counts, setCounts] = useState<number[]>(PRESETS.example);
  const [preset, setPreset] = useState<Preset>("example");
  const [maxLen, setMaxLen] = useState(12);
  const result = useMemo(() => gapCodeLengths(counts, maxLen), [counts, maxLen]);
  const attempts = result.attempts;
  const last = attempts.length - 1;

  const [ai, setAi] = useState(0);
  const [k, setK] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [hoverC, setHoverC] = useState<number | null>(null);
  const [drag, setDrag] = useState<number | null>(null);
  const acc = useRef(0);

  const A = attempts[Math.min(ai, last)];
  const M = A.merges.length;
  const kk = Math.min(k, M);
  const complete = kk >= M;
  const over = A.longest > maxLen;

  const finish = () => {
    setPlaying(false);
    setAi(Number.MAX_SAFE_INTEGER);
    setK(Number.MAX_SAFE_INTEGER);
  };

  useEffect(() => {
    if (!inView) return;
    if (reduced) finish();
    else {
      setAi(0);
      setK(0);
      acc.current = 0;
      setPlaying(true);
    }
  }, [inView, reduced]); // eslint-disable-line react-hooks/exhaustive-deps

  // the first attempt is built merge by merge, later ones in one go
  useRaf(playing, (dt) => {
    acc.current += dt;
    const idx = Math.min(ai, last);
    if (kk < M) {
      if (idx > 0) {
        acc.current = 0;
        setK(M);
      } else if (acc.current >= 0.12) {
        acc.current = 0;
        setK(kk + 1);
      }
      return;
    }
    if (idx < last && over) {
      if (acc.current >= 1.25) {
        acc.current = 0;
        setAi(idx + 1);
        setK(0);
      }
      return;
    }
    setPlaying(false);
  });

  const step = () => {
    setPlaying(false);
    const idx = Math.min(ai, last);
    if (kk < M) setK(kk + 1);
    else if (idx < last) {
      setAi(idx + 1);
      setK(0);
    }
  };

  const changeCounts = (next: number[], p: Preset) => {
    setCounts(next);
    setPreset(p);
    finish();
  };

  // ---------- layout
  const sideBySide = W >= 900;
  const treeW = sideBySide ? 236 : W;
  const chartW = sideBySide ? W - treeW - 26 : W;
  const narrow = chartW < 620;
  const labelW = narrow ? 0 : 92;
  const colW = (chartW - labelW) / 25;
  const cx = (c: number) => labelW + (c - 0.5) * colW;
  const barTop = 10;
  const barH = narrow ? 96 : 112;
  const axisY = barTop + barH;
  const hOf = (v: number) => (v <= 0 ? 0 : ((Math.log10(v) + 0.3) / (LOGMAX + 0.3)) * barH);
  const rowsY = axisY + 15; // class numbers
  const textRows = narrow ? [] : (["gaps from", "count", "length"] as const);
  const lenRowY = rowsY + (narrow ? 13 : 15 * textRows.length);
  const cellW = Math.max(6, Math.min(17, Math.floor(colW - 7)));
  const cellPitch = narrow ? 8 : 11;
  const cellH = cellPitch - 1.5;
  const labelTop = lenRowY + (narrow ? 12 : 8);
  const depthShown = Math.max(maxLen, ...attempts.map((a) => a.longest)) + 1;
  const chartH = labelTop + depthShown * cellPitch + 14;
  const digits = cellW >= 10 && cellH >= 9;

  // the lengths reached after kk merges of this attempt
  const partial = useMemo(() => {
    const L = new Array(26).fill(0);
    for (let i = 0; i < kk; i++) for (const c of A.merges[i].merged.classes) L[c] += 1;
    return L;
  }, [A, kk]);
  const codes = useMemo(() => canonicalCodes(A.lengths), [A]);
  const lens = complete ? A.lengths : partial;

  const tree = useMemo(() => treeOf(A), [A]);

  // average label length under the input counts (classes with no gaps count as 0)
  const inputTotal = CLASSES.reduce((s, c) => s + counts[c], 0);
  const avgLen = inputTotal ? CLASSES.reduce((s, c) => s + counts[c] * A.lengths[c], 0) / inputTotal : 0;

  // ---------- dragging a bar
  const svgRef = useRef<SVGSVGElement | null>(null);
  const classAt = (clientX: number) => {
    const s = svgRef.current;
    if (!s) return 1;
    const r = s.getBoundingClientRect();
    return clamp(Math.floor((clientX - r.left - labelW) / colW) + 1, 1, 25);
  };
  const countAt = (clientY: number) => {
    const s = svgRef.current;
    if (!s) return 0;
    const r = s.getBoundingClientRect();
    const y = clientY - r.top;
    const h = axisY - y;
    if (h <= 2) return 0;
    const v = 10 ** ((h / barH) * (LOGMAX + 0.3) - 0.3);
    const rounded = v < 100 ? Math.round(v) : Number(v.toPrecision(2));
    return clamp(rounded, 0, MAX_COUNT);
  };
  const setCount = (c: number, v: number) => {
    const next = counts.slice();
    next[c] = v;
    changeCounts(next, "custom");
  };
  const onDown = (e: RPointerEvent<SVGSVGElement>) => {
    const s = svgRef.current;
    if (!s) return;
    const y = e.clientY - s.getBoundingClientRect().top;
    if (y > axisY + 6) return;
    const c = classAt(e.clientX);
    s.setPointerCapture(e.pointerId);
    setDrag(c);
    setHoverC(c);
    setCount(c, countAt(e.clientY));
  };
  const onMove = (e: RPointerEvent<SVGSVGElement>) => {
    if (drag !== null) setCount(drag, countAt(e.clientY));
    else setHoverC(classAt(e.clientX));
  };
  const onUp = (e: RPointerEvent<SVGSVGElement>) => {
    if (drag === null) return;
    setDrag(null);
    const s = svgRef.current;
    if (s && s.hasPointerCapture(e.pointerId)) s.releasePointerCapture(e.pointerId);
  };

  // ---------- tree geometry
  const treeTop = 22;
  const rowH = sideBySide ? Math.min(13.5, (chartH - treeTop - 8) / 25) : 11;
  const treeH = treeTop + 25 * rowH + 8;
  const leafX = 34;
  const dx = (treeW - leafX - 54) / Math.max(1, M);
  const nodeX = (nd: HuffNode) => {
    const m = tree.mergeOf.get(nd);
    return m === undefined ? leafX : leafX + (m + 1) * dx;
  };
  const nodeY = (nd: HuffNode) => treeTop + (tree.y(nd) + 0.5) * rowH;
  const hoverPath = hoverC !== null ? new Set(tree.depthPath(hoverC)) : null;
  const next = kk < M ? A.merges[kk] : null;
  const justDone = kk > 0 ? A.merges[kk - 1] : null;

  const mergeText = next ? (
    <>
      merge {kk + 1} of {M}: the two smallest weights, <b>{fmt(next.a.count)}</b> + <b>{fmt(next.b.count)}</b> ={" "}
      {fmt(next.merged.count)}
    </>
  ) : justDone ? (
    <>
      {M} merges done: a label is as long as the number of merges above its class (longest <b>{A.longest}</b> bits).
    </>
  ) : null;

  const verdict = !complete ? (
    <span style={{ color: T.ink3 }}>building attempt {Math.min(ai, last) + 1}…</span>
  ) : over ? (
    <>
      longest label <b style={{ color: T.red }}>{A.longest} bits</b> &gt; {maxLen} → every count halved (+1) → build again
    </>
  ) : (
    <>
      longest label <b style={{ color: T.green }}>{A.longest} bits</b> ≤ {maxLen}: done. Average label{" "}
      {avgLen.toFixed(2)} bits per gap.
    </>
  );

  const hc = hoverC;
  const hoverInfo =
    hc !== null ? (
      <>
        class {hc} · gaps {fmt(classLo(hc))}–{fmt(classHi(hc))} · count {fmt(counts[hc])}
        {Math.min(ai, last) > 0 ? ` (attempt ${Math.min(ai, last) + 1}: ${fmt(A.counts[hc])})` : ""} · label{" "}
        {complete ? (
          <>
            <b style={{ color: classColor(hc) }}>{bin(codes[hc], A.lengths[hc])}</b> ({A.lengths[hc]} bits)
          </>
        ) : (
          `${partial[hc]} bits so far`
        )}
      </>
    ) : Math.min(ai, last) > 0 ? (
      <span style={{ color: T.ink3 }}>Solid bars: the counts after halving for this attempt. Dashed: the counts you set.</span>
    ) : (
      <span style={{ color: T.ink3 }}>Drag a bar up or down to change how often that class occurs.</span>
    );

  return (
    <Figure
      n={n}
      title="Building the labels"
      hint="drag the bars"
      controls={
        <>
          <PlayButton
            playing={playing}
            onToggle={() => {
              if (playing) setPlaying(false);
              else {
                if (complete && ai >= last) {
                  setAi(0);
                  setK(0);
                }
                acc.current = 0;
                setPlaying(true);
              }
            }}
          />
          <StepButton onClick={step} disabled={complete && ai >= last} />
          <ResetButton
            onClick={() => {
              setPlaying(false);
              setAi(0);
              setK(0);
            }}
          />
          <Seg
            value={preset}
            onChange={(p) => {
              if (p !== "custom") changeCounts(PRESETS[p].slice(), p);
            }}
            options={[
              { value: "example", label: "Example" },
              { value: "flat", label: "Flat" },
              { value: "steep", label: "Steep" },
            ]}
          />
          <Slider label="max label" value={maxLen} min={8} max={16} onChange={(v) => {
            setMaxLen(v);
            finish();
          }} format={(v) => `${v} bits`} width={110} />
          <Spacer />
          <Readout>
            attempt <b>{Math.min(ai, last) + 1}</b> of {attempts.length}
          </Readout>
        </>
      }
      caption={
        <>
          Example counts per gap class; the real ones come from a sample of 200,000 lists. Press <b>Play</b> to build the
          code: each merge joins the two smallest weights, and every class under a merge gets one more bit. Only the 26
          label lengths are stored (26 bytes); the reader decodes a label by looking up the next 12 bits in a
          4,096-entry table.
        </>
      }
    >
      <div ref={wRef} style={{ width: "100%" }}>
        {/* attempts */}
        <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: "6px 6px", marginBottom: 10 }}>
          <span style={{ ...SEC, marginRight: 4 }}>attempts</span>
          {attempts.map((a, i) => {
            const sel = i === Math.min(ai, last);
            const bad = a.longest > maxLen;
            return (
              <button
                key={i}
                type="button"
                onClick={() => {
                  setPlaying(false);
                  setAi(i);
                  setK(Number.MAX_SAFE_INTEGER);
                }}
                style={{
                  appearance: "none",
                  border: `1px solid ${sel ? T.ink : T.line2}`,
                  background: sel ? T.ink : T.paper2,
                  color: sel ? T.paper2 : bad ? T.red : T.green,
                  borderRadius: 3,
                  padding: "2px 7px",
                  fontFamily: "var(--mono)",
                  fontSize: 11.5,
                  cursor: "pointer",
                  lineHeight: 1.5,
                }}
                title={`attempt ${i + 1}: longest label ${a.longest} bits`}
              >
                {i + 1}: {a.longest}
              </button>
            );
          })}
          <span className="mono" style={{ fontSize: 12.5, color: T.ink2, marginLeft: 8 }}>
            {verdict}
          </span>
        </div>

        <div ref={viewRef} style={{ display: "flex", flexDirection: sideBySide ? "row" : "column", gap: sideBySide ? 26 : 12 }}>
          {/* the class columns: count up, label down */}
          <svg
            ref={svgRef}
            width={chartW}
            height={chartH}
            style={{ display: "block", flex: "none", touchAction: "pan-y", userSelect: "none" }}
            onPointerDown={onDown}
            onPointerMove={onMove}
            onPointerUp={onUp}
            onPointerCancel={() => setDrag(null)}
            onPointerLeave={() => drag === null && setHoverC(null)}
          >
            {/* log grid */}
            {[0, 1, 2, 3, 4, 5].map((e) => {
              const y = axisY - hOf(10 ** e);
              return (
                <g key={e}>
                  <line x1={labelW} x2={chartW} y1={y} y2={y} stroke={T.line} strokeWidth={0.8} />
                  {!narrow && (
                    <text x={labelW - 8} y={y + 3.5} textAnchor="end" fontSize={9.5} fill={T.ink4} style={MONO}>
                      {e === 0 ? "1" : e < 3 ? 10 ** e : `${10 ** (e - 3)}k`}
                    </text>
                  )}
                </g>
              );
            })}
            {!narrow && (
              <g fontSize={11} fill={T.ink3}>
                <text x={0} y={barTop + 9}>
                  count
                </text>
                <text x={0} y={barTop + 22} fontSize={10} fill={T.ink4}>
                  (log scale)
                </text>
                <text x={0} y={rowsY}>
                  class
                </text>
                {textRows.map((r, i) => (
                  <text key={r} x={0} y={rowsY + 15 * (i + 1)}>
                    {r}
                  </text>
                ))}
                <text x={0} y={labelTop + 9}>
                  label
                </text>
              </g>
            )}
            {/* drag surface */}
            <rect x={labelW} y={barTop - 8} width={chartW - labelW} height={barH + 14} fill="transparent" style={{ touchAction: "none", cursor: "ns-resize" }} />
            {CLASSES.map((c) => {
              const x = cx(c);
              const col = classColor(c);
              const hIn = hOf(counts[c]);
              const hWork = hOf(A.counts[c]);
              const bw = Math.max(3, Math.min(18, colW - 8));
              const hl = hoverC === c;
              return (
                <g key={c} pointerEvents="none">
                  {hl && <rect x={x - colW / 2 + 0.5} y={barTop - 6} width={colW - 1} height={chartH - barTop - 2} fill={alpha(col, 0.07)} />}
                  <rect x={x - bw / 2} y={axisY - hWork} width={bw} height={hWork} fill={alpha(col, 0.78)} style={{ transition: drag === null ? "y 0.5s, height 0.5s" : "none" }} />
                  {Math.abs(hIn - hWork) > 0.5 && (
                    <rect x={x - bw / 2 + 0.5} y={axisY - hIn + 0.5} width={bw - 1} height={Math.max(0, hIn - 1)} fill="none" stroke={col} strokeWidth={1} strokeDasharray="2 2" />
                  )}
                  <text x={x} y={rowsY} textAnchor="middle" fontSize={narrow ? 8.5 : 10} fill={col} style={MONO} fontWeight={hl ? 600 : 400}>
                    {c}
                  </text>
                  {!narrow && (
                    <g fontSize={9.5} fill={T.ink3} style={MONO} textAnchor="middle">
                      <text x={x} y={rowsY + 15}>
                        {compactPow(classLo(c))}
                      </text>
                      <text x={x} y={rowsY + 30}>
                        {compactCount(A.counts[c])}
                      </text>
                    </g>
                  )}
                  <text x={x} y={lenRowY} textAnchor="middle" fontSize={narrow ? 8.5 : 10} fill={lens[c] > maxLen ? T.red : T.ink} style={MONO}>
                    {lens[c] || ""}
                  </text>
                  {Array.from({ length: lens[c] }, (_, i) => {
                    const y = labelTop + i * cellPitch;
                    const beyond = i >= maxLen;
                    const fill = beyond ? T.red : complete ? col : payloadColor(c);
                    return (
                      <g key={i}>
                        <rect x={x - cellW / 2} y={y} width={cellW} height={cellH} fill={fill} />
                        {complete && digits && (
                          <text x={x} y={y + cellH / 2 + 3} textAnchor="middle" fontSize={8.5} fill={T.paper2} style={MONO}>
                            {bin(codes[c], A.lengths[c])[i]}
                          </text>
                        )}
                      </g>
                    );
                  })}
                </g>
              );
            })}
            <line x1={labelW} x2={chartW} y1={axisY + 0.5} y2={axisY + 0.5} stroke={T.ink3} strokeWidth={1} />
            {/* the cap */}
            <line
              x1={labelW}
              x2={chartW}
              y1={labelTop + maxLen * cellPitch - 1}
              y2={labelTop + maxLen * cellPitch - 1}
              stroke={T.red}
              strokeWidth={1}
              strokeDasharray="4 3"
            />
            <text x={narrow ? chartW : labelW - 8} y={labelTop + maxLen * cellPitch + (narrow ? 10 : 3)} textAnchor="end" fontSize={10.5} fill={T.red}>
              {maxLen}-bit cap
            </text>
          </svg>

          {/* the merge tree */}
          <div style={{ flex: "none", width: treeW }}>
            <svg width={treeW} height={treeH} style={{ display: "block" }} onMouseLeave={() => setHoverC(null)}>
              <text x={0} y={11} fontSize={11} letterSpacing="0.08em" fill={T.ink3}>
                MERGES, LEFT TO RIGHT
              </text>
              {/* leaves */}
              {tree.order.map((c) => {
                const y = treeTop + (tree.row.get(c)! + 0.5) * rowH;
                const hl = hoverC === c;
                return (
                  <g key={c} onMouseEnter={() => setHoverC(c)} style={{ cursor: "default" }}>
                    <rect x={0} y={y - rowH / 2} width={treeW} height={rowH} fill={hl ? alpha(classColor(c), 0.07) : "transparent"} />
                    <text x={leafX - 8} y={y + 3.3} textAnchor="end" fontSize={9.5} fill={classColor(c)} style={MONO} fontWeight={hl ? 600 : 400}>
                      {c}
                    </text>
                    <circle cx={leafX} cy={y} r={1.8} fill={classColor(c)} />
                    {complete && (
                      <text x={treeW - 2} y={y + 3.3} textAnchor="end" fontSize={9} fill={A.lengths[c] > maxLen ? T.red : T.ink3} style={MONO}>
                        {A.lengths[c]}
                      </text>
                    )}
                  </g>
                );
              })}
              {/* merges done so far: from one child over to the other */}
              {A.merges.slice(0, kk).map((m, i) => {
                const xm = leafX + (i + 1) * dx;
                const onPath = hoverPath?.has(i);
                const newest = i === kk - 1 && !complete;
                return (
                  <motion.path
                    key={`${Math.min(ai, last)}-${i}`}
                    d={`M${nodeX(m.a)} ${nodeY(m.a)}H${xm}V${nodeY(m.b)}H${nodeX(m.b)}`}
                    initial={drag !== null ? false : { pathLength: 0 }}
                    animate={{ pathLength: 1 }}
                    transition={{ duration: 0.28, ease: "easeOut" }}
                    fill="none"
                    stroke={onPath ? T.ink : newest ? T.ochre : T.ink4}
                    strokeWidth={onPath ? 1.6 : 1.1}
                    pointerEvents="none"
                  />
                );
              })}
              {/* the two smallest weights, about to merge */}
              {next &&
                [next.a, next.b].map((nd, j) => (
                  <g key={j} pointerEvents="none">
                    <circle cx={nodeX(nd)} cy={nodeY(nd)} r={3.4} fill={T.ochre} />
                    <text
                      x={nodeX(nd) + 6}
                      y={nodeY(nd) + (j === 0 ? -3 : 9)}
                      fontSize={9.5}
                      fill={T.ochre}
                      style={{ ...MONO, paintOrder: "stroke" }}
                      stroke={T.paper2}
                      strokeWidth={3}
                    >
                      {fmt(nd.count)}
                    </text>
                  </g>
                ))}
              {complete && M > 0 && (
                <circle cx={leafX + M * dx} cy={nodeY(A.merges[M - 1].merged)} r={2.6} fill={T.ink} />
              )}
            </svg>
          </div>
        </div>

        <div className="mono" style={{ fontSize: 12.5, color: T.ink2, marginTop: 10, minHeight: 20 }}>
          {mergeText}
        </div>
        <div className="mono" style={{ fontSize: 12.5, color: T.ink2, marginTop: 4, minHeight: 20 }}>
          {hoverInfo}
        </div>
      </div>
    </Figure>
  );
}
