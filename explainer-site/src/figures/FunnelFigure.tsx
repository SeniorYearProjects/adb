import { useState, type ReactNode } from "react";
import { Figure } from "../components/Figure";
import { Readout, Seg, Spacer } from "../components/controls";
import { BYTES_PER_FILE, DIST_PER_STEP, PER_QUERY, RERANK_STATS, RESULTS, WALK_STATS, WIDTHS } from "../data/real";
import { clamp, fmt } from "../lib/format";
import { useInView, useWidth } from "../lib/hooks";
import { T, alpha } from "../lib/theme";
import { MONO, MONO_HTML, costOf, fmtMean, stagger, textW, useAppear, useTweenArray } from "./charts.helpers";

const OPTIONS = WIDTHS.map((L) => ({ value: L, label: fmt(L) }));
const LATE = new Set([9000, 22000]);
const FINAL_COST: Record<number, number> = Object.fromEntries(RESULTS.map((r) => [r.L, r.cost]));

type Stage = { key: string; title: string; sub: string; count: number; each: number; color: string };
type Part = { key: string; label: string; bytes: number; dist: number; color: string };

function stagesFor(L: number): Stage[] {
  const w = WALK_STATS[L];
  const r = RERANK_STATS[L];
  return [
    { key: "walk", title: "walk", sub: "navigation codes", count: w.scored, each: w.codeBytesPerScored, color: T.teal },
    { key: "refine", title: "refine", sub: "residual codes", count: r.refine, each: 16, color: T.violet },
    { key: "int8", title: "int8", sub: "rerank: int8 copies", count: r.int8, each: 64, color: T.ochre },
    { key: "residual", title: "residual", sub: "rerank: int8 residuals", count: r.residual, each: 64, color: T.rust },
    { key: "float32", title: "float32", sub: "rerank: database rows", count: r.float32, each: 256, color: T.red },
  ];
}

function partsFor(L: number): Part[] {
  const b = BYTES_PER_FILE[L];
  const d = DIST_PER_STEP[L];
  return [
    { key: "start", label: "start", bytes: b["meta.bin"], dist: d["entry points + tables"], color: T.ink2 },
    {
      key: "walk",
      label: "walk",
      bytes: b["nav_codes.u8"] + b["adj_slots.bin"] + b["stop model"],
      dist: d["walk: navigation codes"],
      color: T.teal,
    },
    { key: "refine", label: "refine", bytes: b["ref_sq2.u8"], dist: d["refine: residual codes"], color: T.violet },
    { key: "int8", label: "int8", bytes: b["sq8h.i8"], dist: d["rerank: int8"], color: T.ochre },
    { key: "residual", label: "int8 residual", bytes: b["sq8rh.i8"], dist: d["rerank: int8 residual"], color: T.rust },
    { key: "float32", label: "float32 rows", bytes: b["database .dat"], dist: d["rerank: float32 rows"], color: T.red },
    { key: "answers", label: "id_map", bytes: b["id_map.u32"], dist: 0, color: T.green },
  ];
}

// The tallest block across all widths, so heights compare between widths.
const LOG_MAX = Math.log10(Math.max(...WIDTHS.map((L) => WALK_STATS[L].scored)) + 1);

function explain(key: string, L: number): { title: string; text: ReactNode } {
  const w = WALK_STATS[L];
  const r = RERANK_STATS[L];
  const b = BYTES_PER_FILE[L];
  switch (key) {
    case "start":
      return {
        title: "Start: meta.bin",
        text: (
          <>
            One read of 2,084 bytes brings the codebook, the scales and 32 entry points with their codes. Building the
            lookup table and scoring the entries counts 1,856 distance bytes.
          </>
        ),
      };
    case "walk":
      return {
        title: "Walk: navigation codes",
        text: (
          <>
            The walk opens {fmtMean(w.expanded)} vectors (their neighbour lists, {fmtMean(w.bytesPerList)} bytes each) and
            scores {fmt(w.scored, 1)} neighbours by their 16-byte navigation codes. Most are dropped after a few bytes: on
            average {fmtMean(w.codeBytesPerScored)} bytes each, and only {fmt(w.whole, 1)} are read whole.
          </>
        ),
      };
    case "refine":
      return {
        title: "Refine: residual codes",
        text: (
          <>
            The best candidates, at most 1.5 × L and only those within a margin of the 10th best score, get their 16-byte
            residual code, which stores what the navigation code got wrong: {fmtMean(r.refine)} per query.
          </>
        ),
      };
    case "int8":
      return {
        title: "Rerank: int8 copies",
        text: (
          <>
            Candidates too close to the top-10 boundary to call are read again as 64-byte int8 copies:{" "}
            {fmtMean(r.int8)} per query.
          </>
        ),
      };
    case "residual":
      return {
        title: "Rerank: int8 residuals",
        text: (
          <>
            Still unsure after the int8 copy: the 64-byte int8 residual bounds the error of every coordinate exactly.{" "}
            {fmtMean(r.residual)} per query.
          </>
        ),
      };
    case "float32":
      return {
        title: "Rerank: float32 rows",
        text: (
          <>
            The few still undecided are settled with the real 256-byte row from the database: {fmtMean(r.float32)} rows
            per query on average.
          </>
        ),
      };
    default:
      return {
        title: "The 10 answers",
        text: (
          <>
            Returned best first. Their IDs are turned back into database rows through id_map.u32, 4 bytes per final
            candidate ({fmt(b["id_map.u32"])} bytes per query); ties go to the lower row.
          </>
        ),
      };
  }
}

export default function FunnelFigure({ n }: { n: string }) {
  const [viewRef, inView] = useInView<HTMLDivElement>();
  const [boxRef, W] = useWidth<HTMLDivElement>(900);
  const [L, setL] = useState(136);
  const [hover, setHover] = useState<string | null>(null);
  const appear = useAppear(inView, 1400, 150);

  const stages = stagesFor(L);
  const parts = partsFor(L);
  const partCosts = parts.map((p) => costOf(p.bytes, p.dist));
  const total = PER_QUERY[L].cost;
  const tw = useTweenArray([...stages.map((s) => s.count), ...stages.map((s) => s.each), ...partCosts, total], 650);
  const tCount = tw.slice(0, 5);
  const tEach = tw.slice(5, 10);
  const tCost = tw.slice(10, 17);
  const tSum = tCost.reduce((a, b) => a + b, 0);
  const tTotal = tw[17];

  const narrow = W < 600;
  const cols = 6;
  const colW = W / cols;
  const top = narrow ? 26 : 42;
  const FH = narrow ? 130 : 168;
  const midY = top + FH / 2;
  const bw = narrow ? 9 : 12;
  const cx = (i: number) => (i + 0.5) * colW;
  const hOf = (count: number) => (FH * Math.log10(Math.max(0, count) + 1)) / LOG_MAX;
  const labelY = top + FH + 20;
  const barTop = labelY + (narrow ? 50 : 58);
  const barH = 14;
  const H = barTop + barH + 26;

  const active = hover ?? "walk";
  const info = explain(active, L);
  const activePart = parts.findIndex((p) => p.key === active);
  const aCost = activePart >= 0 ? partCosts[activePart] : 0;

  const grows = stages.map((_, i) => stagger(appear, i, cols, 0.5));
  const answersGrow = stagger(appear, cols - 1, cols, 0.5);
  const barGrow = clamp((appear - 0.35) / 0.65, 0, 1);
  const heights = tCount.map((c, i) => hOf(c) * grows[i]);

  let acc = 0;
  const segs = tCost.map((c, i) => {
    const x0 = (acc / tSum) * W * barGrow;
    acc += c;
    const x1 = (acc / tSum) * W * barGrow;
    return { x0, x1, part: parts[i] };
  });

  const colHit = (i: number) => (i < 5 ? stages[i].key : "answers");

  return (
    <Figure
      n={n}
      title="Where one query spends its work"
      hint="hover a stage"
      controls={
        <>
          <Seg label="width L" value={L} options={OPTIONS} onChange={setL} />
          <Spacer />
          <Readout>
            cost <b>{fmt(total)}</b> · walk <b>{Math.round((partCosts[1] / total) * 100)}%</b>
          </Readout>
        </>
      }
      caption={
        <>
          One query at the chosen width, from left to right: how many vectors each step looks at, and with how many
          bytes each. Block heights are on a log scale. The bar underneath splits the cost by step: at every width the
          walk on 16-byte codes takes most of it, and only a fraction of a float32 row is read per query.
        </>
      }
    >
      <div ref={viewRef}>
        <div ref={boxRef} style={{ position: "relative" }}>
          <svg width={W} height={H} style={{ display: "block", overflow: "visible" }} onPointerLeave={() => setHover(null)}>
            {/* column hit areas */}
            {Array.from({ length: cols }, (_, i) => (
              <rect
                key={i}
                x={i * colW}
                y={0}
                width={colW}
                height={barTop - 10}
                fill={active === colHit(i) && hover != null ? alpha(T.ink, 0.025) : "transparent"}
                onPointerEnter={() => setHover(colHit(i))}
              />
            ))}

            {/* trapezoids between consecutive stages */}
            {stages.slice(0, 4).map((s, i) => {
              const xa = cx(i) + bw / 2;
              const xb = cx(i + 1) - bw / 2;
              const ha = heights[i] / 2;
              const hb = heights[i + 1] / 2;
              return (
                <path
                  key={s.key}
                  d={`M${xa},${midY - ha}L${xb},${midY - hb}L${xb},${midY + hb}L${xa},${midY + ha}Z`}
                  fill={alpha(s.color, active === s.key || active === stages[i + 1].key ? 0.16 : 0.09)}
                  pointerEvents="none"
                />
              );
            })}
            <line
              x1={cx(4) + colW / 2 - 0.5}
              x2={cx(4) + colW / 2 - 0.5}
              y1={top + 6}
              y2={top + FH - 6}
              stroke={T.line}
              pointerEvents="none"
            />

            {stages.map((s, i) => {
              const h = heights[i];
              const on = active === s.key;
              return (
                <g key={s.key} pointerEvents="none">
                  <text x={cx(i)} y={narrow ? 12 : 14} fontSize={narrow ? 11 : 12.5} fill={on ? T.ink : T.ink2} textAnchor="middle" fontWeight={on ? 600 : 400}>
                    {s.title}
                  </text>
                  {!narrow && (
                    <text x={cx(i)} y={30} fontSize={11} fill={T.ink3} textAnchor="middle">
                      {s.sub}
                    </text>
                  )}
                  <rect x={cx(i) - bw / 2} y={midY - h / 2} width={bw} height={h} fill={s.color} />
                  {on && hover != null && (
                    <rect
                      x={cx(i) - bw / 2 - 3}
                      y={midY - h / 2 - 3}
                      width={bw + 6}
                      height={h + 6}
                      fill="none"
                      stroke={T.ink}
                      strokeWidth={1}
                    />
                  )}
                  <text x={cx(i)} y={labelY} fontSize={narrow ? 11.5 : 13} fill={T.ink} textAnchor="middle" style={MONO}>
                    {fmtMean(tCount[i])}
                  </text>
                  <text x={cx(i)} y={labelY + 15} fontSize={narrow ? 10 : 11} fill={T.ink3} textAnchor="middle" style={MONO}>
                    × {i === 0 ? tEach[i].toFixed(2) : fmt(tEach[i])} B
                  </text>
                  {i === 0 && !narrow && (
                    <text x={cx(i)} y={labelY + 30} fontSize={11} fill={T.ink3} textAnchor="middle">
                      + {fmtMean(WALK_STATS[L].expanded)} lists opened
                    </text>
                  )}
                </g>
              );
            })}

            {/* the answers */}
            {(() => {
              const h = hOf(10) * answersGrow;
              const on = active === "answers";
              return (
                <g pointerEvents="none">
                  <text x={cx(5)} y={narrow ? 12 : 14} fontSize={narrow ? 11 : 12.5} fill={on ? T.ink : T.ink2} textAnchor="middle" fontWeight={on ? 600 : 400}>
                    answers
                  </text>
                  {!narrow && (
                    <text x={cx(5)} y={30} fontSize={11} fill={T.ink3} textAnchor="middle">
                      best first
                    </text>
                  )}
                  {Array.from({ length: 10 }, (_, j) => (
                    <rect
                      key={j}
                      x={cx(5) - bw / 2}
                      y={midY - h / 2 + (j * h) / 10 + 0.5}
                      width={bw}
                      height={Math.max(0, h / 10 - 1)}
                      fill={T.red}
                    />
                  ))}
                  <text x={cx(5)} y={labelY} fontSize={narrow ? 11.5 : 13} fill={T.ink} textAnchor="middle" style={MONO}>
                    10
                  </text>
                  <text x={cx(5)} y={labelY + 15} fontSize={narrow ? 10 : 11} fill={T.ink3} textAnchor="middle">
                    rows
                  </text>
                </g>
              );
            })()}

            {/* cost by step */}
            <text x={0} y={barTop - 8} fontSize={11} fill={T.ink3} letterSpacing="0.08em">
              COST BY STEP
            </text>
            <text x={W} y={barTop - 8} fontSize={11.5} fill={T.ink2} textAnchor="end" style={MONO}>
              {fmt(tTotal)} per query
            </text>
            {segs.map(({ x0, x1, part }, i) => {
              const w = Math.max(0, x1 - x0);
              const on = active === part.key;
              const share = `${Math.round((tCost[i] / tSum) * 100)}%`;
              const label = `${part.label} ${share}`;
              const fits = textW(label, 11) + 10 < w;
              const fitsShare = textW(share, 11, true) + 8 < w;
              return (
                <g key={part.key} onPointerEnter={() => setHover(part.key)}>
                  <rect
                    x={x0}
                    y={barTop}
                    width={w}
                    height={barH}
                    fill={part.color}
                    opacity={hover != null && !on ? 0.45 : 1}
                    stroke={T.paper2}
                    strokeWidth={w > 2 ? 1 : 0}
                  />
                  {(fits || fitsShare) && barGrow > 0.95 && (
                    <text x={x0 + 5} y={barTop + barH / 2 + 4} fontSize={11} fill={T.paper2} pointerEvents="none">
                      {fits ? label : share}
                    </text>
                  )}
                </g>
              );
            })}
            {hover != null && activePart >= 0 && (
              <path
                d={`M${segs[activePart].x0 + (segs[activePart].x1 - segs[activePart].x0) / 2},${barTop + barH + 3}l-4,6h8z`}
                fill={T.ink}
                pointerEvents="none"
              />
            )}
          </svg>

          <div
            style={{
              display: "grid",
              gridTemplateColumns: narrow ? "1fr" : "minmax(0, 1fr) auto",
              gap: "4px 24px",
              alignItems: "start",
              minHeight: narrow ? 120 : 76,
              paddingTop: 10,
              borderTop: `1px solid ${T.line}`,
              fontFamily: "var(--sans)",
              fontSize: 13.5,
              lineHeight: 1.5,
              color: T.ink2,
            }}
          >
            <div>
              <div style={{ color: T.ink, fontWeight: 600, marginBottom: 2 }}>{info.title}</div>
              <div>{info.text}</div>
            </div>
            {activePart >= 0 && (
              <div style={{ ...MONO_HTML, fontSize: 12, lineHeight: 1.7, color: T.ink2, textAlign: narrow ? "left" : "right" }}>
                <div>
                  {fmt(parts[activePart].bytes)} bytes read
                  {parts[activePart].dist > 0 && <> + 100 × {fmt(parts[activePart].dist)} / 256</>}
                </div>
                <div>
                  = <b style={{ color: T.ink, fontWeight: 500 }}>{fmt(aCost)}</b>, {Math.round((aCost / total) * 1000) / 10}% of{" "}
                  {fmt(total)}
                </div>
              </div>
            )}
          </div>
          <div
            style={{
              marginTop: 8,
              fontFamily: "var(--sans)",
              fontSize: 12,
              color: LATE.has(L) ? T.ink2 : T.ink3,
              borderLeft: `2px solid ${LATE.has(L) ? T.ochre : T.line}`,
              paddingLeft: 8,
            }}
          >
            Means over 60 query sets × 500 queries. At 9,000 and 22,000 these were measured before the final widening of
            the refine step; the final version costs {fmt(FINAL_COST[9000])} and {fmt(FINAL_COST[22000])} on q1234.
          </div>
        </div>
      </div>
    </Figure>
  );
}
