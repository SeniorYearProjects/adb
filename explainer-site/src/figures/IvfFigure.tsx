import { useRef, useState, type CSSProperties, type PointerEvent as ReactPointerEvent } from "react";
import { Figure } from "../components/Figure";
import { Seg, Slider } from "../components/controls";
import { DB, RESULTS } from "../data/real";
import { clamp, fmt } from "../lib/format";
import { useInView, useWidth } from "../lib/hooks";
import { T, alpha } from "../lib/theme";
import {
  MONO,
  MONO_HTML,
  easeOutCubic,
  fmtCost,
  logTicks,
  lookCost,
  relPos,
  scaleLog,
  textW,
  times,
  tipAt,
  useAppear,
  useSvgId,
  useTweenArray,
  words,
} from "./charts.helpers";

type Scan = "f32" | "code";
const SCANS: readonly { value: Scan; label: string }[] = [
  { value: "f32", label: "scan float32 rows" },
  { value: "code", label: "scan 16-byte codes" },
];
const PER_SCANNED: Record<Scan, number> = { f32: lookCost(256), code: lookCost(16) };
const PER_CENTRE = lookCost(256);
const N = DB.vectors;
const OURS = RESULTS[0].cost;

const K_MIN = 256;
const K_MAX = 65_536;
const LK_MIN = Math.log2(K_MIN);
const LK_MAX = Math.log2(K_MAX);
const Y_LO = 1e3;
const Y_HI = 5e9;

const fixedCost = (k: number) => k * PER_CENTRE;
const scanCost = (k: number, nprobe: number, c: number) => nprobe * (N / k) * c;
// total(k) = 356·k + nprobe·N·c / k is smallest where both parts are equal.
const bestK = (nprobe: number, c: number) => Math.sqrt((nprobe * N * c) / PER_CENTRE);
const kAt = (lk: number) => Math.round(Math.pow(2, lk));

const SAMPLES = Array.from({ length: 121 }, (_, i) => LK_MIN + ((LK_MAX - LK_MIN) * i) / 120);

const LABEL: CSSProperties = {
  fontFamily: "var(--sans)",
  fontSize: 11,
  fontWeight: 500,
  letterSpacing: "0.08em",
  textTransform: "uppercase",
  color: T.ink3,
};

export default function IvfFigure({ n }: { n: string }) {
  const [viewRef, inView] = useInView<HTMLDivElement>();
  const [boxRef, W] = useWidth<HTMLDivElement>(900);
  const [scan, setScan] = useState<Scan>("f32");
  const [lk, setLk] = useState(15);
  const [nprobe, setNprobe] = useState(8);
  const [hover, setHover] = useState<{ lk: number; x: number; y: number } | null>(null);
  const dragging = useRef(false);
  const clipId = useSvgId("ivf-clip");
  const appear = useAppear(inView, 1500, 150);

  const k = kAt(lk);
  const c = PER_SCANNED[scan];
  const fixed = fixedCost(k);
  const scanned = scanCost(k, nprobe, c);
  const total = fixed + scanned;
  const kBest = bestK(nprobe, c);
  const best = fixedCost(kBest) + scanCost(kBest, nprobe, c);

  // the drawn curves follow tweened parameters, so they slide instead of jumping
  const [tlc, tnp, tlk] = useTweenArray([Math.log10(c), nprobe, lk], 500);
  const tc = Math.pow(10, tlc);
  const tk = Math.pow(2, tlk);
  const tkBest = clamp(bestK(tnp, tc), K_MIN, K_MAX);

  const wide = W >= 720;
  const panelW = wide ? 258 : W;
  const chartW = wide ? W - panelW - 26 : W;
  const H = wide ? 352 : 312;
  const m = { l: 44, r: 12, t: 30, b: 40 };
  const x = scaleLog(K_MIN, K_MAX, m.l, chartW - m.r);
  const y = scaleLog(Y_LO, Y_HI, H - m.b, m.t);
  const plotW = chartW - m.r - m.l;

  const path = (f: (k: number) => number) =>
    SAMPLES.map((l, i) => {
      const kk = Math.pow(2, l);
      return `${i ? "L" : "M"}${x(kk).toFixed(1)},${y(f(kk)).toFixed(1)}`;
    }).join("");
  const dFixed = path(fixedCost);
  const dScan = path((kk) => scanCost(kk, tnp, tc));
  const dTotal = path((kk) => fixedCost(kk) + scanCost(kk, tnp, tc));

  const yTicks = logTicks(Y_LO, Y_HI, [1]);
  const xTicks = [8, 9, 10, 11, 12, 13, 14, 15, 16];

  const reveal = easeOutCubic(appear);
  const after = clamp((appear - 0.6) / 0.4, 0, 1);

  // direct labels: below the centres curve, below or above the scan curve (whichever is
  // farther from the blue line), and above the bottom of the total curve
  const fixedLabelK = Math.pow(2, LK_MIN + 0.4 * (LK_MAX - LK_MIN));
  const scanText = `scan: nprobe × (20M / k) × ${fmtCost(c)}`;
  const scanTW = textW(scanText, 11);
  const scanCx = clamp(x(Math.pow(2, LK_MIN + 0.8 * (LK_MAX - LK_MIN))), m.l + scanTW / 2, chartW - m.r - scanTW / 2);
  const scanCurveY = y(scanCost(x.invert(scanCx), tnp, tc));
  const ourY = y(OURS);
  const scanLabelY = [scanCurveY + 15, scanCurveY - 8]
    .filter((v) => v > m.t + 10 && v < H - m.b - 4)
    .sort((a, b) => Math.abs(b - 4 - ourY) - Math.abs(a - 4 - ourY))[0] ?? scanCurveY + 15;
  const bestX = x(tkBest);
  const bestY = y(fixedCost(tkBest) + scanCost(tkBest, tnp, tc));
  const bestText = `lowest: k = ${fmt(Math.round(tkBest))}, ${words(best)}`;
  const bestTW = textW(bestText, 11.5);
  const bestTX = clamp(bestX, m.l + bestTW / 2, chartW - m.r - bestTW / 2);
  const mx = x(tk);
  const kText = fmt(k);
  const kTW = textW(kText, 11, true);
  const nearMarker = (px: number) => Math.abs(px - mx) < kTW / 2 + 22;

  const lkFromPointer = (e: ReactPointerEvent<SVGSVGElement>) => {
    const p = relPos(e, e.currentTarget);
    const raw = Math.log2(x.invert(clamp(p.x, m.l, chartW - m.r)));
    return { lk: clamp(Math.round(raw / 0.05) * 0.05, LK_MIN, LK_MAX), p };
  };

  const hk = hover ? kAt(hover.lk) : 0;

  const row: CSSProperties = { display: "contents" };
  const num: CSSProperties = { ...MONO_HTML, textAlign: "right", color: T.ink };
  const formula: CSSProperties = { ...MONO_HTML, color: T.ink3, fontSize: 12 };

  return (
    <Figure
      n={n}
      title="The fixed cost of clusters"
      hint="drag on the chart to move k"
      controls={
        <>
          <Seg value={scan} options={SCANS} onChange={setScan} />
          <Slider
            label="centres k"
            value={lk}
            min={LK_MIN}
            max={LK_MAX}
            step={0.05}
            onChange={setLk}
            format={(v) => fmt(kAt(v))}
            width={150}
          />
          <Slider label="clusters scanned" value={nprobe} min={1} max={64} onChange={setNprobe} width={120} />
        </>
      }
      caption={
        <>
          An inverted file pays k × 356 on every query to compare the query with every centre, then nprobe × (20,000,000
          / k) × 356 to scan the closest clusters (22.25 per vector with 16-byte codes). With 32,768 centres the first
          step alone costs 11.7 million; with 4,096 it costs 1.46 million. Move k, the clusters scanned and the scan type:
          the bottom of the curve never comes near the blue line.
        </>
      }
    >
      <div ref={viewRef}>
        <div ref={boxRef} style={{ display: "flex", flexDirection: wide ? "row" : "column", gap: wide ? 26 : 14 }}>
          <div style={{ position: "relative", width: chartW, flex: "none" }}>
            <svg
              width={chartW}
              height={H}
              style={{ display: "block", overflow: "visible", cursor: "ew-resize", touchAction: "pan-y" }}
              onPointerDown={(e) => {
                dragging.current = true;
                e.currentTarget.setPointerCapture(e.pointerId);
                setLk(lkFromPointer(e).lk);
                setHover(null);
              }}
              onPointerMove={(e) => {
                const { lk: l, p } = lkFromPointer(e);
                if (dragging.current) setLk(l);
                else if (p.x >= m.l && p.x <= chartW - m.r && p.y >= m.t && p.y <= H - m.b) setHover({ lk: l, x: p.x, y: p.y });
                else setHover(null);
              }}
              onPointerUp={(e) => {
                dragging.current = false;
                if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId);
              }}
              onPointerCancel={() => {
                dragging.current = false;
              }}
              onPointerLeave={() => setHover(null)}
            >
              <defs>
                <clipPath id={clipId}>
                  <rect x={m.l - 6} y={0} width={(plotW + 12) * reveal} height={H} />
                </clipPath>
              </defs>

              <text x={m.l - 6} y={14} fontSize={11} fill={T.ink3}>
                cost per query (log scale)
              </text>
              {yTicks.map((t) => {
                const ty = Math.round(y(t.v)) + 0.5;
                return (
                  <g key={t.v}>
                    {t.major && <line x1={m.l} x2={chartW - m.r} y1={ty} y2={ty} stroke={T.line} />}
                    <line x1={m.l - (t.major ? 5 : 3)} x2={m.l} y1={ty} y2={ty} stroke={t.major ? T.ink4 : T.line2} />
                    {t.label && (
                      <text x={m.l - 8} y={ty + 3.5} fontSize={10.5} fill={T.ink3} textAnchor="end" style={MONO}>
                        {t.label}
                      </text>
                    )}
                  </g>
                );
              })}
              {xTicks.map((e) => {
                const tx = Math.round(x(Math.pow(2, e))) + 0.5;
                const labelled = e % 2 === 0;
                return (
                  <g key={e}>
                    <line x1={tx} x2={tx} y1={H - m.b} y2={H - m.b + (labelled ? 5 : 3)} stroke={labelled ? T.ink4 : T.line2} />
                    {labelled && !(after > 0 && nearMarker(tx)) && (
                      <text x={tx} y={H - m.b + 17} fontSize={10.5} fill={T.ink3} textAnchor="middle" style={MONO}>
                        {fmt(Math.pow(2, e))}
                      </text>
                    )}
                  </g>
                );
              })}
              <line x1={m.l} x2={chartW - m.r} y1={H - m.b + 0.5} y2={H - m.b + 0.5} stroke={T.ink4} />
              <line x1={m.l + 0.5} x2={m.l + 0.5} y1={m.t} y2={H - m.b} stroke={T.ink4} />
              <text x={chartW - m.r} y={H - 5} fontSize={11} fill={T.ink3} textAnchor="end">
                number of centres k (log scale)
              </text>

              {/* our whole query, for scale */}
              <line x1={m.l} x2={chartW - m.r} y1={y(OURS)} y2={y(OURS)} stroke={T.blue} strokeWidth={1.5} />
              <text x={m.l + 6} y={y(OURS) - 6} fontSize={11.5} fill={T.blue}>
                our graph query, L = 136: <tspan style={MONO}>{fmt(OURS)}</tspan>
              </text>

              <g clipPath={`url(#${clipId})`}>
                <path d={dFixed} fill="none" stroke={T.ink3} strokeWidth={1.25} strokeDasharray="4 3" />
                <path d={dScan} fill="none" stroke={T.ochre} strokeWidth={1.25} />
                <path d={dTotal} fill="none" stroke={T.ink} strokeWidth={2} strokeLinejoin="round" />
              </g>

              <g opacity={after}>
                <text x={x(fixedLabelK)} y={y(fixedCost(fixedLabelK)) + 16} fontSize={11} fill={T.ink3} textAnchor="middle">
                  centres: k × 356
                </text>
                <text x={scanCx} y={scanLabelY} fontSize={11} fill={T.ochre} textAnchor="middle">
                  {scanText}
                </text>

                {/* the bottom of the total curve */}
                <circle cx={bestX} cy={bestY} r={4.5} fill={T.paper2} stroke={T.ink} strokeWidth={1.5} />
                <text x={bestTX} y={bestY - 12} fontSize={11.5} fill={T.ink2} textAnchor="middle">
                  {bestText}
                </text>

                {/* the current k, also marked on the axis */}
                <line x1={mx} x2={mx} y1={m.t} y2={H - m.b} stroke={T.ink3} strokeDasharray="2 3" />
                <path d={`M${mx},${H - m.b + 1}l-4.5,6h9z`} fill={T.ink} />
                <text
                  x={clamp(mx, m.l + kTW / 2, chartW - m.r - kTW / 2)}
                  y={H - m.b + 19}
                  fontSize={11}
                  fontWeight={500}
                  fill={T.ink}
                  textAnchor="middle"
                  style={MONO}
                >
                  {kText}
                </text>
                <circle cx={mx} cy={y(fixedCost(tk))} r={3} fill={T.ink3} />
                <circle cx={mx} cy={y(scanCost(tk, tnp, tc))} r={3} fill={T.ochre} />
                <circle cx={mx} cy={y(fixedCost(tk) + scanCost(tk, tnp, tc))} r={4} fill={T.ink} />
              </g>

              {hover && (
                <line x1={hover.x} x2={hover.x} y1={m.t} y2={H - m.b} stroke={alpha(T.ink, 0.25)} pointerEvents="none" />
              )}
            </svg>

            {hover && (
              <div style={tipAt(hover.x, hover.y + 12, chartW, 220)}>
                <div style={{ ...MONO_HTML, color: T.ink, marginBottom: 2 }}>k = {fmt(hk)}</div>
                <div style={{ ...MONO_HTML, fontSize: 12 }}>
                  <span style={{ color: T.ink3 }}>centres </span>
                  {fmt(fixedCost(hk))}
                  <br />
                  <span style={{ color: T.ochre }}>scan </span>
                  {fmt(Math.round(scanCost(hk, nprobe, c)))}
                  <br />
                  <span style={{ color: T.ink3 }}>total </span>
                  <b style={{ color: T.ink, fontWeight: 500 }}>{fmt(Math.round(fixedCost(hk) + scanCost(hk, nprobe, c)))}</b>
                </div>
                <div style={{ marginTop: 3, color: T.ink3 }}>click to move k here</div>
              </div>
            )}
          </div>

          <div style={{ width: panelW, flex: "none", fontFamily: "var(--sans)", fontSize: 13, color: T.ink2 }}>
            <div style={LABEL}>At k = {fmt(k)}</div>
            <div
              style={{
                display: "grid",
                gridTemplateColumns: "auto 1fr auto",
                columnGap: 10,
                rowGap: 3,
                alignItems: "baseline",
                marginTop: 8,
              }}
            >
              <div style={row}>
                <span>centres</span>
                <span style={formula}>
                  {fmt(k)} × {fmtCost(PER_CENTRE)}
                </span>
                <span style={num}>{fmt(fixed)}</span>
              </div>
              <div style={row}>
                <span style={{ color: T.ochre }}>scan</span>
                <span style={formula}>
                  {nprobe} × {fmt(N / k, 1)} × {fmtCost(c)}
                </span>
                <span style={num}>{fmt(Math.round(scanned))}</span>
              </div>
              <div style={{ gridColumn: "1 / -1", borderTop: `1px solid ${T.line}`, margin: "2px 0 0" }} />
              <div style={row}>
                <span style={{ color: T.ink, fontWeight: 600 }}>total</span>
                <span />
                <span style={{ ...num, fontWeight: 500 }}>{fmt(Math.round(total))}</span>
              </div>
            </div>
            <div style={{ marginTop: 10, display: "flex", alignItems: "baseline", gap: 8 }}>
              <span style={{ ...MONO_HTML, fontSize: 24, color: T.ink }}>{times(total / OURS)}</span>
              <span style={{ color: T.ink3 }}>our query at L = 136</span>
            </div>

            <div style={{ ...LABEL, marginTop: 18 }}>Best k for {nprobe} cluster{nprobe === 1 ? "" : "s"} scanned</div>
            <div style={{ marginTop: 6, lineHeight: 1.6 }}>
              k = <span style={{ ...MONO_HTML, color: T.ink }}>{fmt(Math.round(kBest))}</span>, where both parts are
              equal: total <span style={{ ...MONO_HTML, color: T.ink }}>{fmt(Math.round(best))}</span>, still{" "}
              <span style={{ ...MONO_HTML, color: T.ink }}>{times(best / OURS)}</span> our query.
            </div>
          </div>
        </div>
      </div>
    </Figure>
  );
}
