import { useEffect, useMemo, useRef, useState, type PointerEvent as RPointerEvent } from "react";
import { Figure } from "../components/Figure";
import { Button, Readout, Spacer, Toggle } from "../components/controls";
import { bin, clamp, easeInOut, easeOut, lerp } from "../lib/format";
import { svgPoint, useInView, usePrefersReducedMotion, useRaf, useTween, useWidth } from "../lib/hooks";
import type { P } from "../lib/points";
import { anisoCost, encodeAniso, encodePlain, pairCloud, pairCodebook } from "../lib/pq";
import { T, alpha, diverge } from "../lib/theme";
import { MONO } from "./DiskFigure.files";
import { PLAIN_PAIRS, RANK, SNAKE_PAIRS, VARIANCE, exampleVector, toyAdc, type Pair } from "./PQFigure.dims";

const SEED = 21;
const ETA = 8;
const LIVE = 7; // the pair you drag in the top panel
const VEC_SEED = 1207;

const SEC = {
  fontFamily: "var(--sans)",
  fontSize: 11,
  letterSpacing: "0.08em",
  textTransform: "uppercase" as const,
  color: T.ink3,
};

type Static = {
  cloud: P[];
  book: P[];
  dom: { x0: number; y0: number; span: number };
  cells: P[][];
  start: P;
  base: number[];
  books: P[][];
};

// keep the part of a polygon where a*x + b*y <= c
function clipHalf(poly: P[], a: number, b: number, c: number): P[] {
  const out: P[] = [];
  for (let i = 0; i < poly.length; i++) {
    const p = poly[i];
    const q = poly[(i + 1) % poly.length];
    const fp = a * p.x + b * p.y - c;
    const fq = a * q.x + b * q.y - c;
    if (fp <= 0) out.push(p);
    if ((fp < 0 && fq > 0) || (fp > 0 && fq < 0)) {
      const t = fp / (fp - fq);
      out.push({ x: p.x + (q.x - p.x) * t, y: p.y + (q.y - p.y) * t });
    }
  }
  return out;
}

function direction(t: P): P {
  const n = Math.hypot(t.x, t.y);
  return n > 1e-9 ? { x: t.x / n, y: t.y / n } : { x: 1, y: 0 };
}

function encodePair(t: P, book: P[], scoreAware: boolean): number {
  return scoreAware ? encodeAniso(t, book, direction(t), ETA) : encodePlain(t, book);
}

let STATIC: Static | null = null;
function getStatic(): Static {
  if (STATIC) return STATIC;
  const cloud = pairCloud(1200, SEED);
  const book = pairCodebook(cloud, SEED);
  const xs = cloud.map((p) => p.x).sort((a, b) => a - b);
  const ys = cloud.map((p) => p.y).sort((a, b) => a - b);
  const q = (a: number[], f: number) => a[Math.floor(f * (a.length - 1))];
  const x0 = Math.min(q(xs, 0.004), ...book.map((c) => c.x), 0) - 0.035;
  const x1 = Math.max(q(xs, 0.996), ...book.map((c) => c.x), 0) + 0.035;
  const y0 = Math.min(q(ys, 0.004), ...book.map((c) => c.y), 0) - 0.035;
  const y1 = Math.max(q(ys, 0.996), ...book.map((c) => c.y), 0) + 0.035;
  const span = Math.max(x1 - x0, y1 - y0);
  const dom = { x0: (x0 + x1) / 2 - span / 2, y0: (y0 + y1) / 2 - span / 2, span };
  const box: P[] = [
    { x: dom.x0, y: dom.y0 },
    { x: dom.x0 + span, y: dom.y0 },
    { x: dom.x0 + span, y: dom.y0 + span },
    { x: dom.x0, y: dom.y0 + span },
  ];
  const cells = book.map((ci, i) => {
    let poly = box;
    book.forEach((cj, j) => {
      if (i !== j) poly = clipHalf(poly, 2 * (cj.x - ci.x), 2 * (cj.y - ci.y), cj.x ** 2 + cj.y ** 2 - ci.x ** 2 - ci.y ** 2);
    });
    return poly;
  });
  // start on a real point of the cloud where the two rules disagree
  let start: P = { x: 0.15, y: 0.12 };
  let best = Infinity;
  for (const p of cloud) {
    const r = Math.hypot(p.x, p.y);
    if (r < 0.14 || r > 0.24) continue;
    if (encodePlain(p, book) === encodeAniso(p, book, direction(p), ETA)) continue;
    const d = (p.x - 0.15) ** 2 + (p.y - 0.12) ** 2;
    if (d < best) {
      best = d;
      start = { x: p.x, y: p.y };
    }
  }
  const base = exampleVector(VEC_SEED);
  const books = toyAdc().book.map((cs) => cs.map(([x, y]) => ({ x, y })));
  STATIC = { cloud, book, dom, cells, start, base, books };
  return STATIC;
}

// slot of every dimension when dealt in snake order
const SNAKE_SLOT: number[] = (() => {
  const s = new Array(64).fill(0);
  SNAKE_PAIRS.forEach(([a, b], j) => {
    s[a] = 2 * j;
    s[b] = 2 * j + 1;
  });
  return s;
})();
const MAX_VAR = Math.max(...VARIANCE);

// packing animation timeline (seconds)
const tDim = (s: number) => s * 0.012;
const DIM_FADE = 0.3;
const tCode = (j: number) => 0.95 + j * 0.03;
const CODE_DUR = 0.35;
const tByte = (k: number) => 2.15 + k * 0.05;
const BYTE_DUR = 0.5;
const END = tByte(15) + BYTE_DUR + 0.05;
const phase = (clk: number, t0: number, dur: number) => clamp((clk - t0) / dur, 0, 1);

const hex1 = (v: number) => v.toString(16);
const hex2 = (v: number) => v.toString(16).padStart(2, "0");
const f3 = (v: number) => (v < 0 ? "−" : "") + Math.abs(v).toFixed(3);
const f4 = (v: number) => v.toFixed(4);

type Hov = { kind: "dim"; d: number } | { kind: "pair"; j: number } | { kind: "byte"; k: number } | null;

export default function PQFigure({ n }: { n: string }) {
  const S0 = getStatic();
  const { cloud, book, dom, cells, base, books } = S0;
  const [wRef, W] = useWidth<HTMLDivElement>(960);
  const [stripRef, stripIn] = useInView<HTMLDivElement>({ margin: "0px 0px -15% 0px" });
  const reduced = usePrefersReducedMotion();

  const [pt, setPt] = useState<P>(S0.start);
  const [sa, setSa] = useState(false);
  const [deal, setDeal] = useState(false);
  const [drag, setDrag] = useState(false);
  const [hoverC, setHoverC] = useState<number | null>(null);
  const [hov, setHov] = useState<Hov>(null);
  const [clk, setClk] = useState(0);
  const [playing, setPlaying] = useState(false);

  useEffect(() => {
    if (!stripIn) return;
    if (reduced) {
      setClk(END);
    } else {
      setClk(0);
      setPlaying(true);
    }
  }, [stripIn, reduced]);

  useRaf(playing, (dt) => {
    const next = clk + dt;
    if (next >= END) {
      setClk(END);
      setPlaying(false);
    } else setClk(next);
  });

  const m = useTween(sa ? 1 : 0, 550);
  const md = useTween(deal ? 1 : 0, 750);

  // ---- layout
  const wide = W >= 720;
  const S = Math.max(240, wide ? Math.min(400, Math.round(W * 0.45)) : Math.min(W, 400));
  const sideW = wide ? W - S - 28 : W;
  const k = S / dom.span;
  const px = (x: number) => (x - dom.x0) * k;
  const py = (y: number) => S - (y - dom.y0) * k;

  // ---- the encoding of the dragged pair
  const u = direction(pt);
  const plainIdx = encodePlain(pt, book);
  const sawIdx = encodeAniso(pt, book, u, ETA);
  const chosen = sa ? sawIdx : plainIdx;
  const etaM = ETA * m;
  const idxM = encodeAniso(pt, book, u, etaM);
  const K = anisoCost(pt, book[idxM], u, etaM);
  const rPerp = Math.sqrt(K) * k;
  const rPar = Math.sqrt(K / (1 + etaM)) * k;
  const angle = (Math.atan2(-u.y, u.x) * 180) / Math.PI;
  const differ = plainIdx !== sawIdx;
  const plainR = Math.sqrt(anisoCost(pt, book[plainIdx], u, 0)) * k;

  const rows = useMemo(() => {
    const order = (a: { e2: number; sa: number }, b: { e2: number; sa: number }) => (sa ? a.sa - b.sa : a.e2 - b.e2);
    const all = book.map((c, i) => ({ i, e2: anisoCost(pt, c, u, 0), sa: anisoCost(pt, c, u, ETA) })).sort(order);
    const top = all.slice(0, 5);
    const must = [plainIdx, sawIdx];
    for (const want of must) {
      if (top.some((r) => r.i === want)) continue;
      for (let i = top.length - 1; i >= 0; i--) {
        if (!must.includes(top[i].i)) {
          top[i] = all.find((r) => r.i === want)!;
          break;
        }
      }
    }
    return top.sort(order);
  }, [book, pt, u.x, u.y, sa, plainIdx, sawIdx]); // eslint-disable-line react-hooks/exhaustive-deps

  // ---- the whole vector, its 32 codes and 16 bytes
  const pairs: Pair[] = deal ? SNAKE_PAIRS : PLAIN_PAIRS;
  const values = base.slice();
  values[pairs[LIVE][0]] = pt.x;
  values[pairs[LIVE][1]] = pt.y;
  const codes = pairs.map(([a, b], j) => (j === LIVE ? chosen : encodePair({ x: values[a], y: values[b] }, books[j], sa)));
  const codeBytes = Array.from({ length: 16 }, (_, b) => codes[2 * b] | (codes[2 * b + 1] << 4));

  // ---- drawing helpers that do not depend on the point
  const cellPolys = useMemo(
    () => cells.map((poly) => poly.map((p) => `${px(p.x).toFixed(1)},${py(p.y).toFixed(1)}`).join(" ")),
    [cells, S], // eslint-disable-line react-hooks/exhaustive-deps
  );
  const dots = useMemo(() => {
    let d = "";
    for (const p of cloud) d += `M${px(p.x).toFixed(1)} ${py(p.y).toFixed(1)}h0`;
    return (
      <path d={d} stroke={alpha(T.ink3, 0.42)} strokeWidth={2.3} strokeLinecap="round" fill="none" pointerEvents="none" />
    );
  }, [cloud, S]); // eslint-disable-line react-hooks/exhaustive-deps

  // ---- pointer
  const svgRef = useRef<SVGSVGElement | null>(null);
  const tap = useRef<{ x: number; y: number } | null>(null);
  const toData = (e: RPointerEvent): P => {
    const s = svgRef.current;
    if (!s) return pt;
    const p = svgPoint(s, e.clientX, e.clientY);
    const lo = 0.004 * dom.span;
    return {
      x: clamp(dom.x0 + p.x / k, dom.x0 + lo, dom.x0 + dom.span - lo),
      y: clamp(dom.y0 + (S - p.y) / k, dom.y0 + lo, dom.y0 + dom.span - lo),
    };
  };
  const onDown = (e: RPointerEvent<SVGSVGElement>) => {
    const onHandle = (e.target as Element).getAttribute("data-handle") === "1";
    if (e.pointerType === "mouse" || onHandle) {
      e.currentTarget.setPointerCapture(e.pointerId);
      setDrag(true);
      if (!onHandle) setPt(toData(e));
      e.preventDefault();
    } else {
      tap.current = { x: e.clientX, y: e.clientY };
    }
  };
  const onMove = (e: RPointerEvent<SVGSVGElement>) => {
    if (drag) setPt(toData(e));
  };
  const onUp = (e: RPointerEvent<SVGSVGElement>) => {
    if (drag) {
      setDrag(false);
      if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId);
    } else if (tap.current && Math.hypot(e.clientX - tap.current.x, e.clientY - tap.current.y) < 8) {
      setPt(toData(e));
    }
    tap.current = null;
  };

  const [da, db] = pairs[LIVE];
  const O = { x: px(0), y: py(0) };
  const P0 = { x: px(pt.x), y: py(pt.y) };
  const rayEnd = { x: px(u.x * dom.span * 2), y: py(u.y * dom.span * 2) };
  const cM = book[idxM];
  const cPlain = book[plainIdx];
  const tickVals = [-0.2, -0.1, 0.1, 0.2].filter((v) => px(v) > 14 && px(v) < S - 14);

  const verdict = !sa ? (
    <>
      Closest centroid: <b>{plainIdx}</b> → code <b>{bin(plainIdx, 4)}</b>.
    </>
  ) : differ ? (
    <>
      Score-aware picks <b style={{ color: T.teal }}>{sawIdx}</b> ({bin(sawIdx, 4)}), not the closest,{" "}
      <b style={{ color: T.ink3 }}>{plainIdx}</b> ({bin(plainIdx, 4)}): error along the vector's own direction costs
      9×.
    </>
  ) : (
    <>
      Score-aware picks the same centroid here: <b style={{ color: T.teal }}>{sawIdx}</b> → {bin(sawIdx, 4)}. Drag
      the point to find a place where they differ.
    </>
  );

  const hoverRow = hoverC === null ? null : { i: hoverC, e2: anisoCost(pt, book[hoverC], u, 0), sa: anisoCost(pt, book[hoverC], u, ETA) };

  return (
    <Figure
      n={n}
      title="The 16-byte navigation code"
      hint="drag the blue point"
      controls={
        <>
          <Toggle on={sa} onChange={setSa}>
            score-aware (η = 8)
          </Toggle>
          <Toggle on={deal} onChange={setDeal}>
            deal dimensions by variance
          </Toggle>
          <Button
            onClick={() => {
              setClk(0);
              setPlaying(true);
            }}
          >
            Pack again
          </Button>
          <Spacer />
          <Readout>
            centroid <b>{chosen}</b> → code <b>{bin(chosen, 4)}</b> (4 bits)
          </Readout>
        </>
      }
      caption={
        <>
          Toy data: 1,200 values of one pair of dimensions and its 16 centroids. Drag the blue point; it is stored as
          the number of a centroid, 4 bits. Turn on <b>score-aware</b> to see when the build picks a farther centroid.
          The real codebook (32 pairs × 16 centroids × 2 int8 + 32 float16 scales = <b>1,088 bytes</b>) is trained on
          200,000 vectors for 25 rounds; a code is <b>16 bytes</b> instead of 256.
        </>
      }
    >
      <div ref={wRef} style={{ width: "100%" }}>
        <div style={{ display: "flex", flexDirection: wide ? "row" : "column", gap: wide ? 28 : 14, alignItems: "flex-start" }}>
          <svg
            ref={svgRef}
            width={S}
            height={S}
            style={{ display: "block", touchAction: "pan-y", cursor: drag ? "grabbing" : "crosshair", userSelect: "none", flex: "none" }}
            onPointerDown={onDown}
            onPointerMove={onMove}
            onPointerUp={onUp}
            onPointerCancel={() => {
              setDrag(false);
              tap.current = null;
            }}
          >
            <rect width={S} height={S} fill={T.paper2} />
            {cellPolys.map((pts, i) => (
              <polygon
                key={i}
                points={pts}
                fill={i === plainIdx ? alpha(sa && differ ? T.ink3 : T.teal, 0.07) : "none"}
                stroke={T.line2}
                strokeWidth={0.8}
                pointerEvents="none"
              />
            ))}
            {/* axes through the origin */}
            <g pointerEvents="none">
              <line x1={0} x2={S} y1={O.y} y2={O.y} stroke={T.line2} strokeWidth={0.8} />
              <line x1={O.x} x2={O.x} y1={0} y2={S} stroke={T.line2} strokeWidth={0.8} />
              {tickVals.map((v) => (
                <g key={v} style={MONO} fontSize={9.5} fill={T.ink4}>
                  <text x={px(v)} y={O.y + 12} textAnchor="middle">
                    {f3(v).replace(/0+$/, "")}
                  </text>
                  <text x={O.x - 4} y={py(v) + 3} textAnchor="end">
                    {f3(v).replace(/0+$/, "")}
                  </text>
                </g>
              ))}
              <text x={S - 6} y={O.y - 6} textAnchor="end" fontSize={11} fill={T.ink3}>
                dimension {da}
              </text>
              <text x={O.x + 6} y={12} fontSize={11} fill={T.ink3}>
                dimension {db}
              </text>
            </g>
            {dots}
            {/* the vector's own direction */}
            <g pointerEvents="none" opacity={m}>
              <line x1={O.x} y1={O.y} x2={rayEnd.x} y2={rayEnd.y} stroke={alpha(T.blue, 0.35)} strokeWidth={1} />
              <text x={O.x - 6} y={O.y + 14} textAnchor="end" fontSize={10.5} fill={T.ink3}>
                origin
              </text>
            </g>
            <circle cx={O.x} cy={O.y} r={2.4} fill={T.ink2} pointerEvents="none" />
            {/* grey circle of the plain choice when score-aware disagrees */}
            {sa && differ && (
              <g pointerEvents="none" opacity={m}>
                <circle cx={P0.x} cy={P0.y} r={plainR} fill="none" stroke={T.ink4} strokeWidth={1} strokeDasharray="3 3" />
                <line x1={P0.x} y1={P0.y} x2={px(cPlain.x)} y2={py(cPlain.y)} stroke={T.ink3} strokeWidth={1.2} strokeDasharray="3 3" />
              </g>
            )}
            {/* equal-cost contour through the chosen centroid */}
            <ellipse
              cx={P0.x}
              cy={P0.y}
              rx={rPar}
              ry={rPerp}
              transform={`rotate(${angle.toFixed(2)} ${P0.x.toFixed(2)} ${P0.y.toFixed(2)})`}
              fill={alpha(T.blue, 0.05)}
              stroke={alpha(T.blue, 0.75)}
              strokeWidth={1.2}
              pointerEvents="none"
            />
            <line
              x1={P0.x}
              y1={P0.y}
              x2={px(cM.x)}
              y2={py(cM.y)}
              stroke={T.ink}
              strokeWidth={1.3}
              strokeDasharray="4 3"
              pointerEvents="none"
            />
            {book.map((c, i) => {
              const isChosen = i === chosen;
              const isPlainAlt = sa && differ && i === plainIdx;
              const fill = isChosen ? T.teal : isPlainAlt ? T.ink4 : T.paper2;
              const stroke = isChosen ? T.teal : isPlainAlt ? T.ink3 : alpha(T.teal, 0.8);
              const text = isChosen || isPlainAlt ? T.paper2 : T.teal;
              return (
                <g
                  key={i}
                  transform={`translate(${px(c.x).toFixed(1)} ${py(c.y).toFixed(1)})`}
                  onMouseEnter={() => setHoverC(i)}
                  onMouseLeave={() => setHoverC(null)}
                  style={{ cursor: "default" }}
                >
                  <circle r={hoverC === i ? 10 : 8.5} fill={fill} stroke={stroke} strokeWidth={hoverC === i ? 1.6 : 1.1} />
                  <text y={3.4} textAnchor="middle" fontSize={9.5} fill={text} style={MONO} pointerEvents="none">
                    {i}
                  </text>
                </g>
              );
            })}
            <circle cx={P0.x} cy={P0.y} r={6} fill={T.blue} stroke={T.paper2} strokeWidth={2} pointerEvents="none" />
            <circle
              data-handle="1"
              cx={P0.x}
              cy={P0.y}
              r={18}
              fill="transparent"
              style={{ cursor: drag ? "grabbing" : "grab", touchAction: "none" }}
            />
          </svg>

          <div style={{ width: sideW, maxWidth: "100%", fontFamily: "var(--sans)", fontSize: 13.5, lineHeight: 1.5, color: T.ink2 }}>
            <div style={SEC}>
              pair {LIVE} · dimensions {da} and {db}
            </div>
            <div className="mono" style={{ fontSize: 12.5, marginTop: 6, color: T.ink2 }}>
              value ({f3(pt.x)}, {f3(pt.y)}) · direction u ({f3(u.x)}, {f3(u.y)})
            </div>
            <table style={{ borderCollapse: "collapse", marginTop: 12, width: "100%", maxWidth: 420, fontSize: 12.5 }}>
              <thead>
                <tr style={{ color: T.ink3, fontSize: 11.5, textAlign: "right" }}>
                  <th style={{ textAlign: "left", fontWeight: 500, padding: "0 6px 4px 0" }}>centroid</th>
                  <th style={{ fontWeight: 500, padding: "0 6px 4px" }}>code</th>
                  <th style={{ fontWeight: 500, padding: "0 6px 4px" }}>|e|²</th>
                  <th style={{ fontWeight: 500, padding: "0 0 4px 6px" }}>|e|² + 8(e·u)²</th>
                </tr>
              </thead>
              <tbody className="mono">
                {rows.map((r) => {
                  const isSaw = r.i === sawIdx;
                  const isPlain = r.i === plainIdx;
                  const col = sa ? (isSaw ? T.teal : isPlain ? T.ink3 : T.ink2) : isPlain ? T.ink : T.ink2;
                  const strong = sa ? isSaw : isPlain;
                  return (
                    <tr
                      key={r.i}
                      style={{
                        color: col,
                        fontWeight: strong ? 500 : 400,
                        textAlign: "right",
                        borderTop: `1px solid ${T.line}`,
                        background: hoverC === r.i ? alpha(T.teal, 0.07) : "transparent",
                      }}
                      onMouseEnter={() => setHoverC(r.i)}
                      onMouseLeave={() => setHoverC(null)}
                    >
                      <td style={{ textAlign: "left", padding: "3px 6px 3px 0" }}>{r.i}</td>
                      <td style={{ padding: "3px 6px" }}>{bin(r.i, 4)}</td>
                      <td style={{ padding: "3px 6px", textDecoration: isPlain ? "underline" : "none", textUnderlineOffset: 3 }}>{f4(r.e2)}</td>
                      <td style={{ padding: "3px 0 3px 6px", textDecoration: isSaw ? "underline" : "none", textUnderlineOffset: 3, opacity: sa ? 1 : 0.55 }}>
                        {f4(r.sa)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
            <div style={{ fontSize: 12, color: T.ink3, marginTop: 4 }}>
              Lowest in each column underlined. e = point − centroid.
            </div>
            <p style={{ margin: "12px 0 0", maxWidth: 440 }}>{verdict}</p>
            <div className="mono" style={{ fontSize: 12, color: T.ink3, marginTop: 8, minHeight: 18 }}>
              {hoverRow
                ? `centroid ${hoverRow.i} (${bin(hoverRow.i, 4)}): |e|² ${f4(hoverRow.e2)}, score-aware ${f4(hoverRow.sa)}`
                : sa
                  ? "the ellipse: every point with the same score-aware cost"
                  : "the circle: every point at the same distance"}
            </div>
          </div>
        </div>

        <div ref={stripRef} style={{ marginTop: 22 }}>
          <Strip W={W} values={values} pairs={pairs} md={md} codes={codes} codeBytes={codeBytes} clk={clk} hov={hov} setHov={setHov} />
          <div className="mono" style={{ fontSize: 12.5, color: T.ink2, marginTop: 8, minHeight: 20 }}>
            <StripReadout hov={hov} values={values} pairs={pairs} codes={codes} codeBytes={codeBytes} />
          </div>
        </div>
      </div>
    </Figure>
  );
}

function StripReadout(props: { hov: Hov; values: number[]; pairs: Pair[]; codes: number[]; codeBytes: number[] }) {
  const { hov, values, pairs, codes, codeBytes } = props;
  if (!hov)
    return (
      <>
        64 values × 4 bytes = <b>256 bytes</b> → 32 codes × 4 bits = <b>16 bytes</b>. Pair {LIVE} is the one you drag.
      </>
    );
  if (hov.kind === "dim") {
    return (
      <>
        dimension {hov.d} = <b>{f3(values[hov.d])}</b> · variance rank {RANK[hov.d] + 1} of 64
      </>
    );
  }
  const pairText = (j: number) => {
    const [a, b] = pairs[j];
    return `pair ${j} (dimensions ${a}, ${b})`;
  };
  if (hov.kind === "pair") {
    const [a, b] = pairs[hov.j];
    return (
      <>
        {pairText(hov.j)} = ({f3(values[a])}, {f3(values[b])}) → centroid {codes[hov.j]} → <b>{bin(codes[hov.j], 4)}</b>{" "}
        = {hex1(codes[hov.j])} · byte {hov.j >> 1}, {hov.j % 2 ? "high" : "low"} nibble
      </>
    );
  }
  const lo = 2 * hov.k;
  const hi = lo + 1;
  return (
    <>
      byte {hov.k} = <b>0x{hex2(codeBytes[hov.k])}</b>: high nibble {hex1(codes[hi])} = {pairText(hi)}, low nibble{" "}
      {hex1(codes[lo])} = {pairText(lo)}
    </>
  );
}

function Strip(props: {
  W: number;
  values: number[];
  pairs: Pair[];
  md: number;
  codes: number[];
  codeBytes: number[];
  clk: number;
  hov: Hov;
  setHov: (h: Hov) => void;
}) {
  const { W, values, pairs, md, codes, clk, hov, setHov } = props;
  const narrow = W < 640;
  const labelW = narrow ? 0 : 78;
  const perRow = narrow ? 32 : 64;
  const pg = 1;
  const bg = narrow ? 2 : 3;
  const avail = W - labelW;
  const extra = (perRow / 2 - 1) * pg + (perRow / 4 - 1) * bg;
  const pitch = Math.max(5, Math.floor((avail + 1 - extra) / perRow));
  const cell = pitch - 1;
  const used = perRow * pitch - 1 + extra;
  const left = labelW + Math.max(0, Math.floor((avail - used) / 2));
  const top = 14;
  const yDim = 0;
  const varH = 9;
  const yVar = yDim + cell + 3;
  const yBr = yVar + varH + 3;
  const yCode = yBr + 9;
  const codeH = 18;
  const yByte = yCode + codeH + 12;
  const byteH = 20;
  const blockH = yByte + byteH + (narrow ? 18 : 4);
  const blocks = 64 / perRow;
  const H = top + blocks * blockH;

  const sx = (s: number) => {
    const c = s % perRow;
    return left + c * pitch + Math.floor(c / 2) * pg + Math.floor(c / 4) * bg;
  };
  const by = (s: number) => top + Math.floor(s / perRow) * blockH;
  const dimPos = (d: number) => {
    const a = d;
    const b = SNAKE_SLOT[d];
    return { x: lerp(sx(a), sx(b), md), y: lerp(by(a), by(b), md) };
  };
  const vmax = 0.3;

  // what to emphasise
  const hiPairs = new Set<number>();
  if (hov?.kind === "byte") {
    hiPairs.add(2 * hov.k);
    hiPairs.add(2 * hov.k + 1);
  } else if (hov?.kind === "pair") hiPairs.add(hov.j);
  else if (hov?.kind === "dim") {
    const j = pairs.findIndex(([a, b]) => a === hov.d || b === hov.d);
    if (j >= 0) hiPairs.add(j);
  }
  const hiDims = new Set<number>();
  hiPairs.forEach((j) => {
    hiDims.add(pairs[j][0]);
    hiDims.add(pairs[j][1]);
  });

  const pairBox = (j: number) => {
    const s = 2 * j;
    const x0 = sx(s);
    const x1 = sx(s + 1) + cell;
    return { x0, x1, cx: (x0 + x1) / 2, y: by(s) };
  };
  const byteBox = (b: number) => {
    const s = 4 * b;
    const x0 = sx(s);
    const x1 = sx(s + 3) + cell;
    return { x0, x1, cx: (x0 + x1) / 2, y: by(s) };
  };

  const labels = !narrow && (
    <g fontSize={11} fill={T.ink3}>
      <text x={0} y={top + yDim + cell / 2 + 4}>
        64 values
      </text>
      <text x={0} y={top + yVar + 8}>
        variance
      </text>
      <text x={0} y={top + yCode + 13}>
        32 codes
      </text>
      <text x={0} y={top + yByte + 14}>
        16 bytes
      </text>
    </g>
  );

  const live = pairBox(LIVE);

  return (
    <svg width={W} height={H} style={{ display: "block", overflow: "visible" }} onMouseLeave={() => setHov(null)}>
      {labels}
      <text x={live.cx} y={top - 4} textAnchor="middle" fontSize={10.5} fill={T.blue}>
        pair {LIVE}
      </text>

      {/* brackets and 4-bit codes */}
      {codes.map((c, j) => {
        const b = pairBox(j);
        const p = easeOut(phase(clk, tCode(j), CODE_DUR));
        const hi = hiPairs.has(j);
        return (
          <g key={`c${j}`} opacity={p} onMouseEnter={() => setHov({ kind: "pair", j })} onClick={() => setHov({ kind: "pair", j })}>
            <path
              d={`M${b.x0 + 1} ${b.y + yBr}v3H${b.x1 - 1}v-3M${b.cx} ${b.y + yBr + 3}v${yCode - yBr - 3}`}
              fill="none"
              stroke={hi ? T.ink2 : T.ink4}
              strokeWidth={1}
            />
            <rect
              x={b.x0}
              y={b.y + yCode}
              width={b.x1 - b.x0}
              height={codeH}
              fill={j === LIVE ? alpha(T.blue, 0.1) : alpha(T.teal, 0.1)}
              stroke={hi ? T.ink : j === LIVE ? T.blue : "none"}
              strokeWidth={1}
            />
            <text
              x={b.cx}
              y={b.y + yCode + 13 - (1 - p) * 6}
              textAnchor="middle"
              fontSize={11.5}
              fill={j === LIVE ? T.blue : T.teal}
              style={MONO}
              fontWeight={500}
            >
              {hex1(c)}
            </text>
          </g>
        );
      })}

      {/* the 64 values, each moving to its slot */}
      {values.map((v, d) => {
        const p = dimPos(d);
        const slot = Math.round(lerp(d, SNAKE_SLOT[d], md));
        const o = easeOut(phase(clk, tDim(slot), DIM_FADE));
        const isLive = d === pairs[LIVE][0] || d === pairs[LIVE][1];
        const hi = hiDims.has(d);
        const vh = Math.max(1, (VARIANCE[d] / MAX_VAR) * varH);
        return (
          <g key={`d${d}`} opacity={o} onMouseEnter={() => setHov({ kind: "dim", d })} onClick={() => setHov({ kind: "dim", d })}>
            <rect
              x={p.x}
              y={p.y + yDim}
              width={cell}
              height={cell}
              fill={diverge(clamp(v / vmax, -1, 1))}
              stroke={hi ? T.ink : isLive ? T.blue : "none"}
              strokeWidth={hi || isLive ? 1.2 : 0}
            />
            <rect x={p.x} y={p.y + yVar} width={cell} height={vh} fill={hi ? T.ink3 : T.ink4} />
          </g>
        );
      })}

      {/* 16 bytes: two nibbles each, low nibble = even pair */}
      {props.codeBytes.map((_, b) => {
        const bb = byteBox(b);
        const p = phase(clk, tByte(b), BYTE_DUR);
        const e = easeInOut(p);
        const fill = easeOut(clamp((p - 0.45) / 0.55, 0, 1));
        const hi = hov?.kind === "byte" ? hov.k === b : [...hiPairs].some((j) => j >> 1 === b);
        const lo = codes[2 * b];
        const hn = codes[2 * b + 1];
        const fly = (j: number, dx: number) => {
          const from = pairBox(j);
          const fx = lerp(from.cx, bb.cx + dx, e);
          const fy = lerp(from.y + yCode + 13, bb.y + yByte + 14, e);
          return { fx, fy };
        };
        const a = fly(2 * b + 1, -3.4);
        const c = fly(2 * b, 3.4);
        const landed = p >= 1;
        const textFill = landed ? T.paper2 : T.teal;
        return (
          <g key={`b${b}`} onMouseEnter={() => setHov({ kind: "byte", k: b })} onClick={() => setHov({ kind: "byte", k: b })}>
            <rect
              x={bb.x0}
              y={bb.y + yByte}
              width={bb.x1 - bb.x0}
              height={byteH}
              fill={alpha(T.teal, 0.92 * fill)}
              stroke={hi ? T.ink : alpha(T.teal, 0.35 * (p > 0 ? 1 : 0))}
              strokeWidth={hi ? 1.4 : 1}
            />
            {p > 0 && (
              <g fontSize={11.5} style={MONO} fontWeight={500} fill={textFill} textAnchor="middle">
                <text x={a.fx} y={a.fy}>
                  {hex1(hn)}
                </text>
                <text x={c.fx} y={c.fy}>
                  {hex1(lo)}
                </text>
              </g>
            )}
          </g>
        );
      })}
    </svg>
  );
}
