import { useState, type CSSProperties, type ReactNode } from "react";
import { Figure } from "../components/Figure";
import { Seg, Spacer, Toggle } from "../components/controls";
import { BYTES_PER_FILE, DIST_PER_STEP, FILES, PER_QUERY, RESULTS, WIDTHS } from "../data/real";
import { fmt } from "../lib/format";
import { useInView, useWidth } from "../lib/hooks";
import { T } from "../lib/theme";
import {
  FILE_COLOR,
  MONO,
  MONO_HTML,
  STEP_COLOR,
  costOf,
  distUnits,
  easeOutCubic,
  linearTicks,
  niceCeil,
  relPos,
  scaleLinear,
  textW,
  tickLabel,
  tipAt,
  useAppear,
  useTweenArray,
} from "./charts.helpers";

const OPTIONS = WIDTHS.map((L) => ({ value: L, label: fmt(L) }));
const LATE = new Set([9000, 22000]);
const FINAL_COST: Record<number, number> = Object.fromEntries(RESULTS.map((r) => [r.L, r.cost]));

// Files in the order a query reads them; steps in the same order.
const FILE_KEYS = [
  "meta.bin",
  "nav_codes.u8",
  "adj_slots.bin",
  "stop model",
  "ref_sq2.u8",
  "sq8h.i8",
  "sq8rh.i8",
  "database .dat",
  "id_map.u32",
];
const STEP_KEYS = [
  "entry points + tables",
  "walk: navigation codes",
  "refine: residual codes",
  "rerank: int8",
  "rerank: int8 residual",
  "rerank: float32 rows",
];
const SHORT: Record<string, string> = {
  "database .dat": "database rows",
  "entry points + tables": "entry points",
  "walk: navigation codes": "walk",
  "refine: residual codes": "refine",
  "rerank: int8": "int8",
  "rerank: int8 residual": "int8 residual",
  "rerank: float32 rows": "float32",
};
const short = (k: string) => SHORT[k] ?? k;

function fileNote(key: string, L: number): ReactNode {
  if (key === "database .dat") return "The real float32 rows, 256 bytes each, read only for the last undecided candidates.";
  if (key === "stop model")
    return L < 640
      ? "stop_narrow_small.bin: 16 small trees that decide when a narrow walk can stop."
      : "stop_model.bin: 64 small trees that decide when a wide walk can stop.";
  return FILES.find((f) => f.name === key)?.when ?? "";
}

const STEP_NOTE: Record<string, string> = {
  "entry points + tables": "The codebook, the two scale vectors and the 32 entry codes, all inside meta.bin.",
  "walk: navigation codes": "Every code byte the walk reads is also compared with the query.",
  "refine: residual codes": "16-byte residual codes of the best candidates.",
  "rerank: int8": "64-byte int8 copies near the top-10 boundary.",
  "rerank: int8 residual": "64-byte int8 residuals for those still unsure.",
  "rerank: float32 rows": "256-byte float32 rows for the last few.",
};

type Part = { key: string; row: 0 | 1; v: number; x0: number; x1: number; color: string };

export default function BillFigure({ n }: { n: string }) {
  const [viewRef, inView] = useInView<HTMLDivElement>();
  const [boxRef, W] = useWidth<HTMLDivElement>(900);
  const [L, setL] = useState(136);
  const [share, setShare] = useState(false);
  const [hover, setHover] = useState<string | null>(null);
  const [tip, setTip] = useState<{ x: number; y: number } | null>(null);
  const appear = useAppear(inView, 1100, 150);

  const pq = PER_QUERY[L];
  const fileVals = FILE_KEYS.map((k) => BYTES_PER_FILE[L][k]);
  const stepDist = STEP_KEYS.map((k) => DIST_PER_STEP[L][k]);
  const stepVals = stepDist.map(distUnits);
  const bytesSum = fileVals.reduce((a, b) => a + b, 0);
  const distSum = stepDist.reduce((a, b) => a + b, 0);
  const cost = costOf(bytesSum, distSum);
  const scale = share ? 1 / cost : 1;
  const domain = share ? 1 : niceCeil(cost * 1.02, 4);
  const tv = useTweenArray([...fileVals.map((v) => v * scale), ...stepVals.map((v) => v * scale), domain], 650);
  const tDomain = tv[tv.length - 1];

  const wide = W >= 720;
  const sideW = wide ? 178 : W;
  const MW = wide ? W - sideW - 28 : W;
  const labW = MW >= 520 ? 128 : 0;
  const x0 = labW;
  const x1 = MW - 6;
  const rowH = 26;
  const top = labW ? 28 : 46;
  const r1y = top;
  const r2y = top + rowH + (labW ? 16 : 34);
  const axisY = r2y + rowH + 16;
  const H = axisY + 26;
  const grow = easeOutCubic(appear);
  const sx = scaleLinear(0, tDomain, x0, x1);
  const px = (v: number) => x0 + (sx(v) - x0) * grow;

  const segs: Part[] = [];
  let acc = 0;
  FILE_KEYS.forEach((k, i) => {
    segs.push({ key: k, row: 0, v: tv[i], x0: px(acc), x1: px(acc + tv[i]), color: FILE_COLOR[k] });
    acc += tv[i];
  });
  const bytesEnd = acc;
  STEP_KEYS.forEach((k, i) => {
    const v = tv[FILE_KEYS.length + i];
    segs.push({ key: k, row: 1, v, x0: px(acc), x1: px(acc + v), color: STEP_COLOR[k] });
    acc += v;
  });
  const totalX = px(acc);
  const ticks = linearTicks(0, domain, MW < 420 ? 3 : 5);
  const tickText = (t: number) => (share ? `${Math.round(t * 100)}%` : tickLabel(t));

  const valueText = (raw: number) => (share ? `${Math.round((raw / cost) * 100)}%` : fmt(raw));
  const rawOf = (k: string) => {
    const fi = FILE_KEYS.indexOf(k);
    if (fi >= 0) return fileVals[fi];
    return stepVals[STEP_KEYS.indexOf(k)];
  };

  const hovered = hover ? segs.find((s) => s.key === hover) : undefined;
  const late = LATE.has(L);

  const keyRow = (k: string, row: 0 | 1, raw: number, extra: ReactNode) => (
    <div
      key={k}
      onPointerEnter={() => {
        setHover(k);
        setTip(null);
      }}
      onPointerLeave={() => setHover(null)}
      style={{
        display: "grid",
        gridTemplateColumns: "10px minmax(0, 1fr) auto auto",
        columnGap: 8,
        alignItems: "baseline",
        padding: "1px 4px",
        borderRadius: 3,
        background: hover === k ? T.paper3 : "transparent",
        cursor: "default",
      }}
    >
      <span style={{ width: 9, height: 9, background: row === 0 ? FILE_COLOR[k] : STEP_COLOR[k], alignSelf: "center" }} />
      <span style={{ color: T.ink2, whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>{k}</span>
      <span style={{ ...MONO_HTML, fontSize: 12, color: T.ink3 }}>{extra}</span>
      <span style={{ ...MONO_HTML, fontSize: 12, color: T.ink, textAlign: "right", minWidth: "6.5ch" }}>{fmt(raw)}</span>
    </div>
  );

  const stat = (label: string, value: ReactNode) => (
    <div style={{ padding: "7px 0", borderBottom: `1px solid ${T.line}` }}>
      <div style={{ fontSize: 12, color: T.ink3 }}>{label}</div>
      <div style={{ ...MONO_HTML, fontSize: 17, color: T.ink, lineHeight: 1.3 }}>{value}</div>
    </div>
  );

  const lab: CSSProperties = { fontFamily: "var(--sans)" };

  return (
    <Figure
      n={n}
      title="The bill for one query"
      hint="hover a part"
      controls={
        <>
          <Seg label="width L" value={L} options={OPTIONS} onChange={setL} />
          <Spacer />
          <Toggle on={share} onChange={setShare}>
            share of total
          </Toggle>
        </>
      }
      caption={
        <>
          Top bar: the bytes one query reads, per file. Bottom bar: the distance work, converted with 100 / 256 and
          stacked on the end of the first, so together they reach the cost. Switch the width to see the navigation codes
          and neighbour lists grow while the rerank stays almost flat.
        </>
      }
    >
      <div ref={viewRef}>
        <div ref={boxRef} style={{ display: "flex", flexDirection: wide ? "row" : "column", gap: wide ? 28 : 12 }}>
          <div style={{ width: MW, flex: "none", fontFamily: "var(--sans)" }}>
            <div style={{ position: "relative" }}>
              <svg
                width={MW}
                height={H}
                style={{ display: "block", overflow: "visible" }}
                onPointerLeave={() => {
                  setHover(null);
                  setTip(null);
                }}
              >
                {ticks.map((t) => {
                  const tx = Math.round(sx(t)) + 0.5;
                  return (
                    <g key={t}>
                      <line x1={tx} x2={tx} y1={r1y - 6} y2={axisY} stroke={T.line} />
                      <text x={tx} y={axisY + 15} fontSize={10.5} fill={T.ink3} textAnchor="middle" style={MONO}>
                        {tickText(t)}
                      </text>
                    </g>
                  );
                })}
                <line x1={x0} x2={x1} y1={axisY + 0.5} y2={axisY + 0.5} stroke={T.ink4} />

                {labW > 0 ? (
                  <>
                    <text x={0} y={r1y + 11} fontSize={12.5} fill={T.ink2} style={lab}>
                      bytes read
                    </text>
                    <text x={0} y={r1y + 25} fontSize={11} fill={T.ink3} style={MONO}>
                      {fmt(bytesSum)}
                    </text>
                    <text x={0} y={r2y + 11} fontSize={12.5} fill={T.ink2} style={lab}>
                      distance work
                    </text>
                    <text x={0} y={r2y + 25} fontSize={11} fill={T.ink3} style={MONO}>
                      100 × {fmt(distSum)} / 256
                    </text>
                  </>
                ) : (
                  <>
                    <text x={0} y={r1y - 8} fontSize={12} fill={T.ink2}>
                      bytes read <tspan style={MONO} fill={T.ink3} fontSize={11}>{fmt(bytesSum)}</tspan>
                    </text>
                    <text x={0} y={r2y - 8} fontSize={12} fill={T.ink2}>
                      distance work{" "}
                      <tspan style={MONO} fill={T.ink3} fontSize={11}>
                        100 × {fmt(distSum)} / 256
                      </tspan>
                    </text>
                  </>
                )}

                {/* where the bytes end and the distance work starts */}
                <line x1={px(bytesEnd)} x2={px(bytesEnd)} y1={r1y + rowH} y2={r2y} stroke={T.ink4} strokeDasharray="2 2" />

                {segs.map((s) => {
                  const w = Math.max(0, s.x1 - s.x0);
                  const y = s.row === 0 ? r1y : r2y;
                  const on = hover === s.key;
                  const raw = rawOf(s.key);
                  const val = valueText(raw);
                  const full = `${short(s.key)} ${val}`;
                  const label = textW(full, 11.5) + 12 < w ? full : textW(val, 11.5, true) + 10 < w ? val : null;
                  return (
                    <g
                      key={s.key}
                      onPointerMove={(e) => {
                        const svg = e.currentTarget.ownerSVGElement;
                        if (!svg) return;
                        setHover(s.key);
                        setTip(relPos(e, svg));
                      }}
                    >
                      <rect
                        x={s.x0}
                        y={y}
                        width={w}
                        height={rowH}
                        fill={s.color}
                        opacity={hover != null && !on ? 0.4 : 1}
                        stroke={T.paper2}
                        strokeWidth={w > 3 ? 1 : 0}
                      />
                      {label && grow > 0.9 && (
                        <text
                          x={s.x0 + 6}
                          y={y + rowH / 2 + 4}
                          fontSize={11.5}
                          fill={T.paper2}
                          pointerEvents="none"
                          style={label === val ? MONO : undefined}
                        >
                          {label === full ? (
                            <>
                              {short(s.key)} <tspan style={MONO}>{val}</tspan>
                            </>
                          ) : (
                            val
                          )}
                        </text>
                      )}
                    </g>
                  );
                })}
                {hovered && (
                  <rect
                    x={hovered.x0 - 1.5}
                    y={(hovered.row === 0 ? r1y : r2y) - 1.5}
                    width={Math.max(3, hovered.x1 - hovered.x0 + 3)}
                    height={rowH + 3}
                    fill="none"
                    stroke={T.ink}
                    pointerEvents="none"
                  />
                )}

                {/* the total */}
                <line x1={totalX} x2={totalX} y1={r1y - 12} y2={r2y + rowH + 6} stroke={T.ink} strokeWidth={1.5} />
                <text
                  x={totalX + 6 + textW(`cost ${fmt(pq.cost)}`, 12, true) > MW ? totalX - 6 : totalX + 6}
                  y={r1y - 4}
                  fontSize={12}
                  fill={T.ink}
                  textAnchor={totalX + 6 + textW(`cost ${fmt(pq.cost)}`, 12, true) > MW ? "end" : "start"}
                  style={MONO}
                  opacity={grow}
                >
                  {share ? "100%" : `cost ${fmt(pq.cost)}`}
                </text>
              </svg>

              {hovered && tip && (
                <div style={tipAt(tip.x, tip.y + 16, MW, 250)}>
                  <div style={{ color: T.ink, fontWeight: 600 }}>{hovered.key}</div>
                  <div style={{ ...MONO_HTML, fontSize: 12, margin: "2px 0 4px", color: T.ink }}>
                    {hovered.row === 0 ? (
                      <>
                        {fmt(rawOf(hovered.key))} bytes · {((rawOf(hovered.key) / bytesSum) * 100).toFixed(1)}% of bytes read
                      </>
                    ) : (
                      <>
                        100 × {fmt(DIST_PER_STEP[L][hovered.key])} / 256 = {fmt(rawOf(hovered.key), 1)}
                      </>
                    )}
                    <br />
                    <span style={{ color: T.ink3 }}>{((rawOf(hovered.key) / cost) * 100).toFixed(1)}% of the cost</span>
                  </div>
                  <div>{hovered.row === 0 ? fileNote(hovered.key, L) : STEP_NOTE[hovered.key]}</div>
                </div>
              )}
            </div>

            <div style={{ ...MONO_HTML, fontSize: wide ? 13 : 12, color: T.ink2, margin: "6px 0 12px" }}>
              cost = {fmt(pq.bytesRead)} + 100 × {fmt(pq.distBytes)} / 256 ≈{" "}
              <b style={{ color: T.ink, fontWeight: 500 }}>{fmt(pq.cost)}</b>
            </div>

            <div
              style={{
                display: "grid",
                gridTemplateColumns: MW >= 560 ? "1fr 1fr" : "1fr",
                columnGap: 28,
                rowGap: 10,
                fontSize: 12.5,
                lineHeight: 1.65,
              }}
            >
              <div>
                <div style={{ color: T.ink3, fontSize: 11, letterSpacing: "0.08em", textTransform: "uppercase", margin: "0 0 2px 4px" }}>
                  Bytes read, per file
                </div>
                {FILE_KEYS.map((k, i) => keyRow(k, 0, fileVals[i], `${((fileVals[i] / bytesSum) * 100).toFixed(1)}%`))}
              </div>
              <div>
                <div style={{ color: T.ink3, fontSize: 11, letterSpacing: "0.08em", textTransform: "uppercase", margin: "0 0 2px 4px" }}>
                  Distance bytes per step, as cost
                </div>
                {STEP_KEYS.map((k, i) => keyRow(k, 1, stepVals[i], `${fmt(stepDist[i])} B`))}
              </div>
            </div>
          </div>

          <div style={{ width: sideW, flex: "none", fontFamily: "var(--sans)" }}>
            {wide && <div style={{ borderTop: `1px solid ${T.line}` }} />}
            <div style={wide ? undefined : { display: "grid", gridTemplateColumns: "1fr 1fr", columnGap: 16 }}>
              {stat("cost per query", fmt(pq.cost))}
              {stat("bytes read", fmt(pq.bytesRead))}
              {stat("distance bytes", fmt(pq.distBytes))}
            </div>
            <div
              style={{
                marginTop: 10,
                fontSize: 12,
                lineHeight: 1.5,
                color: late ? T.ink2 : T.ink3,
                borderLeft: `2px solid ${late ? T.ochre : T.line}`,
                paddingLeft: 8,
              }}
            >
              Means over 60 sets × 500 queries. At 9,000 and 22,000 this run is from
              before the final widening of the refine step: the final version costs {fmt(FINAL_COST[9000])} and{" "}
              {fmt(FINAL_COST[22000])} on q1234.
            </div>
          </div>
        </div>
      </div>
    </Figure>
  );
}
