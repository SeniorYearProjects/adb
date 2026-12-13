import { useState, type CSSProperties, type ReactNode } from "react";
import { Figure } from "../components/Figure";
import { Seg, Slider } from "../components/controls";
import { BRUTE_FORCE, DB, RESULTS } from "../data/real";
import { clamp, fmt } from "../lib/format";
import { useInView, useWidth } from "../lib/hooks";
import { T } from "../lib/theme";
import {
  MONO,
  MONO_HTML,
  fmtCost,
  fmtDb,
  logTicks,
  lookCost,
  relPos,
  scaleLog,
  stagger,
  textW,
  times,
  tipAt,
  useAppear,
  useTweenArray,
} from "./charts.helpers";

type Kind = 256 | 64 | 16;
const KINDS: readonly { value: Kind; label: string }[] = [
  { value: 256, label: "float32 rows (256 B)" },
  { value: 64, label: "int8 copies (64 B)" },
  { value: 16, label: "16-byte codes" },
];

const IVF_CENTRES = 32_768;
const Q136 = RESULTS[0];
const Q22000 = RESULTS[RESULTS.length - 1];

type Row = { key: string; label: string; sub: string; v: number; color: string; tip: ReactNode };

const ROWS: Row[] = [
  {
    key: "brute",
    label: "Brute force",
    sub: "all 20,000,000 float32 rows",
    v: BRUTE_FORCE.cost,
    color: T.red,
    tip: (
      <>
        Reads all 5.12 GB and compares the query with every row: 5,120,000,000 + 100 × 5,120,000,000 / 256. A recall
        target no run reaches is charged this.
      </>
    ),
  },
  {
    key: "ivf",
    label: "Inverted file, centres only",
    sub: "32,768 float32 centres, before any scan",
    v: IVF_CENTRES * lookCost(256),
    color: T.ink3,
    tip: <>An inverted file reads and compares every centre on every query: 32,768 × 356. Scanning the clusters comes on top.</>,
  },
  {
    key: "q22000",
    label: "Our query, L = 22,000",
    sub: `recall ${Q22000.recall.toFixed(4)}`,
    v: Q22000.cost,
    color: T.blue,
    tip: <>Our widest search, measured on the query set q1234 (500 queries).</>,
  },
  {
    key: "q136",
    label: "Our query, L = 136",
    sub: `recall ${Q136.recall.toFixed(4)}`,
    v: Q136.cost,
    color: T.blue,
    tip: <>Our cheapest search, measured on q1234: about 1,440 vectors judged by their codes and a few dozen read sharper.</>,
  },
  {
    key: "f32",
    label: "One float32 vector",
    sub: "256 + 100 × 256 / 256",
    v: lookCost(256),
    color: T.red,
    tip: <>Read 256 bytes and compare 256 bytes: 256 + 100 × 256 / 256 = 356.</>,
  },
  {
    key: "code",
    label: "One 16-byte code",
    sub: "16 + 100 × 16 / 256",
    v: lookCost(16),
    color: T.teal,
    tip: <>Read 16 bytes and compare 16 bytes: 16 + 6.25 = 22.25, sixteen times less than a full vector.</>,
  },
];

const LO = 10;
const HI = 1e10;
const LOG_MAX = Math.log10(DB.vectors);

// Slider position (log10) → a count with three significant digits.
function countAt(v: number): number {
  if (v >= LOG_MAX - 5e-4) return DB.vectors;
  const x = Math.pow(10, v);
  if (x < 100) return Math.max(1, Math.round(x));
  const p = Math.pow(10, Math.floor(Math.log10(x)) - 2);
  return Math.round(x / p) * p;
}

export default function CostFigure({ n }: { n: string }) {
  const [viewRef, inView] = useInView<HTMLDivElement>();
  const [boxRef, W] = useWidth<HTMLDivElement>(900);
  const [kind, setKind] = useState<Kind>(256);
  const [count, setCount] = useState(1_440);
  const [hover, setHover] = useState<{ i: number; x: number; y: number } | null>(null);
  const appear = useAppear(inView, 1300, 200);

  const bytesRead = count * kind;
  const distBytes = count * kind;
  const cost = count * lookCost(kind);
  const [markLog] = useTweenArray([Math.log10(cost)], 550);
  const ratio = cost / Q136.cost;

  const wide = W >= 640;
  const labW = wide ? 214 : 0;
  const x0 = labW + (wide ? 12 : 0);
  const x1 = W - 8;
  const top = 30;
  const rowH = wide ? 36 : 44;
  const barH = 11;
  const chartBottom = top + ROWS.length * rowH;
  const H = chartBottom + 40;
  const x = scaleLog(LO, HI, x0, x1);
  const ticks = logTicks(LO, HI, [1]);
  const barY = (i: number) => top + i * rowH + (wide ? (rowH - barH) / 2 : rowH - barH - 8);

  const mx = x(Math.pow(10, markLog));
  const markOp = clamp((appear - 0.55) / 0.35, 0, 1);
  const markLabel = `${fmt(count)} × ${fmtCost(lookCost(kind))} = ${fmt(cost, cost < 100 ? 2 : 0)}`;
  const markRight = mx + 8 + textW(markLabel, 11.5, true) <= W;

  const strong: CSSProperties = { color: T.ink, fontWeight: 500 };
  const key: CSSProperties = { color: T.ink3 };

  return (
    <Figure
      n={n}
      title="What a query costs"
      hint="hover the bars"
      controls={
        <>
          <Seg label="compare with" value={kind} options={KINDS} onChange={setKind} />
          <Slider
            label="vectors looked at"
            value={Math.log10(count)}
            min={0}
            max={LOG_MAX}
            step={0.001}
            onChange={(v) => setCount(countAt(v))}
            format={(v) => fmt(countAt(v))}
            width={170}
          />
        </>
      }
      caption={
        <>
          The bars are on a log scale: each grid line is 10 times the one before. Choose what every vector is compared
          as and how many are looked at; the red line shows that cost on the same scale. The default, 1,440, is how many
          vectors our walk scores at L = 136: as float32 rows they would cost 512,640, as 16-byte codes 32,040.
        </>
      }
    >
      <div ref={viewRef}>
        <div ref={boxRef}>
          <div
            style={{
              display: "flex",
              flexWrap: "wrap",
              justifyContent: "space-between",
              alignItems: "flex-end",
              gap: "10px 24px",
              paddingBottom: 12,
              marginBottom: 6,
              borderBottom: `1px solid ${T.line}`,
            }}
          >
            <div style={{ ...MONO_HTML, fontSize: wide ? 13 : 12, lineHeight: 1.85, color: T.ink2 }}>
              <div>
                <span style={key}>bytes_read</span> = {fmt(count)} × {kind} = <span style={strong}>{fmt(bytesRead)}</span>
              </div>
              <div>
                <span style={key}>dist_bytes</span> = {fmt(count)} × {kind} = <span style={strong}>{fmt(distBytes)}</span>
              </div>
              <div>
                <span style={key}>cost</span> = {fmt(bytesRead)} + 100 × {fmt(distBytes)} / 256 ={" "}
                <span style={{ ...strong, color: T.red }}>{fmt(cost, cost < 100 ? 2 : 0)}</span>
              </div>
            </div>
            <div style={{ textAlign: wide ? "right" : "left", fontFamily: "var(--sans)", fontSize: 12.5, color: T.ink3 }}>
              <div>
                10·log<sub>10</sub>(cost)
              </div>
              <div style={{ ...MONO_HTML, fontSize: 26, lineHeight: 1.15, color: T.ink }}>{fmtDb(cost)}</div>
              <div>
                {ratio >= 1 ? times(ratio) : `${ratio.toFixed(ratio < 0.1 ? 3 : 2)}×`} our query at L = 136
              </div>
            </div>
          </div>

          <div style={{ position: "relative" }}>
            <svg
              width={W}
              height={H}
              style={{ display: "block", overflow: "visible" }}
              onPointerMove={(e) => {
                const p = relPos(e, e.currentTarget);
                const i = Math.floor((p.y - top) / rowH);
                setHover(i >= 0 && i < ROWS.length ? { i, x: p.x, y: p.y } : null);
              }}
              onPointerLeave={() => setHover(null)}
            >
              {ticks.map((t) => {
                const tx = Math.round(x(t.v)) + 0.5;
                return (
                  <g key={t.v}>
                    {t.major && <line x1={tx} x2={tx} y1={top - 6} y2={chartBottom} stroke={T.line} />}
                    <line
                      x1={tx}
                      x2={tx}
                      y1={chartBottom}
                      y2={chartBottom + (t.major ? 5 : 3)}
                      stroke={t.major ? T.ink4 : T.line2}
                    />
                    {t.label && (
                      <text x={tx} y={chartBottom + 17} fontSize={10.5} fill={T.ink3} textAnchor="middle" style={MONO}>
                        {t.label}
                      </text>
                    )}
                  </g>
                );
              })}
              <line x1={x0} x2={x1} y1={chartBottom + 0.5} y2={chartBottom + 0.5} stroke={T.ink4} />
              <text x={x1} y={chartBottom + 34} fontSize={11} fill={T.ink3} textAnchor="end">
                cost per query (log scale)
              </text>

              {ROWS.map((r, i) => {
                const grow = stagger(appear, i, ROWS.length, 0.45);
                const xe = x0 + (x(r.v) - x0) * grow;
                const y = barY(i);
                const dim = hover != null && hover.i !== i;
                const val = fmtCost(r.v);
                const inside = xe + 6 + textW(val, 11.5, true) > W;
                const subFits = textW(r.label, 12) + textW(`  ${r.sub}`, 11) <= W;
                return (
                  <g key={r.key} opacity={dim ? 0.45 : 1} style={{ transition: "opacity 0.2s" }}>
                    {wide ? (
                      <>
                        <text x={0} y={top + i * rowH + rowH / 2 - 2} fontSize={12.5} fill={T.ink2}>
                          {r.label}
                        </text>
                        <text x={0} y={top + i * rowH + rowH / 2 + 12} fontSize={11} fill={T.ink3}>
                          {r.sub}
                        </text>
                      </>
                    ) : (
                      <text x={0} y={top + i * rowH + 13} fontSize={12} fill={T.ink2}>
                        {r.label}
                        {subFits && (
                          <tspan fill={T.ink3} fontSize={11}>
                            {"  "}
                            {r.sub}
                          </tspan>
                        )}
                      </text>
                    )}
                    <rect x={x0} y={y} width={Math.max(0, xe - x0)} height={barH} fill={r.color} />
                    <text
                      x={inside ? xe - 6 : xe + 6}
                      y={y + barH / 2 + 4}
                      fontSize={11.5}
                      fill={inside ? T.paper2 : T.ink}
                      textAnchor={inside ? "end" : "start"}
                      opacity={grow}
                      style={MONO}
                    >
                      {val}
                    </text>
                  </g>
                );
              })}

              <g opacity={markOp} pointerEvents="none">
                <line x1={mx} x2={mx} y1={top - 12} y2={chartBottom} stroke={T.red} strokeWidth={1.5} />
                <path d={`M${mx - 4.5},${top - 18}L${mx + 4.5},${top - 18}L${mx},${top - 12}Z`} fill={T.red} />
                <text
                  x={markRight ? mx + 8 : mx - 8}
                  y={top - 13}
                  fontSize={11.5}
                  fill={T.red}
                  textAnchor={markRight ? "start" : "end"}
                  style={MONO}
                >
                  {markLabel}
                </text>
              </g>
            </svg>

            {hover != null && (
              <div style={tipAt(hover.x, hover.y + 14, W, 260)}>
                <div style={{ color: T.ink, fontWeight: 600 }}>{ROWS[hover.i].label}</div>
                <div
                  style={{
                    ...MONO_HTML,
                    color: ROWS[hover.i].color === T.ink3 ? T.ink : ROWS[hover.i].color,
                    margin: "2px 0 4px",
                  }}
                >
                  {fmtCost(ROWS[hover.i].v)}
                  <span style={{ color: T.ink3 }}> · 10·log10 = {fmtDb(ROWS[hover.i].v)}</span>
                </div>
                <div>{ROWS[hover.i].tip}</div>
              </div>
            )}
          </div>
        </div>
      </div>
    </Figure>
  );
}
