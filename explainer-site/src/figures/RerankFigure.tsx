import { useEffect, useRef, useState, type ReactNode } from "react";
import { Figure } from "../components/Figure";
import { PlayButton, Readout, ResetButton, Seg, Spacer, StepButton } from "../components/controls";
import { BYTES_PER_FILE, PER_QUERY, RERANK_STATS } from "../data/real";
import { clamp, fmt, lerp } from "../lib/format";
import { useInView, useInterval, usePrefersReducedMotion, useTween, useWidth } from "../lib/hooks";
import { T, alpha, mix } from "../lib/theme";
import {
  ANSWER,
  DECIDED,
  DUP,
  LAST,
  LEVEL_MARGIN,
  N,
  NAV_HALF,
  REFINE_MARGIN,
  RERANK_MARGIN,
  INT8_MARGIN,
  FINE_BOUND,
  SIZE,
  TOP_K,
  TOY_READS,
  VIEWS,
  cands,
  ladder,
  type View,
} from "./RerankFigure.data";

const MONO = "var(--mono)";
const REAL_L = [136, 1000, 22000] as const;
type RealL = (typeof REAL_L)[number];
const DIST_SHARE = 100 / 256;

const SEG_LABEL = ["walk", "refine", "int8", "int8 res", "float32", "top 10"];
const TITLE = ["After the walk", "Refine", "Int8 copy", "Int8 residual", "float32 row", "Top 10"];
const SETTLED_BY = ["too far", "residual code", "int8 copy", "int8 residual", "float32 row"];
const LEVEL_SHORT = ["navigation", "+ residual", "int8", "int8 + residual", "float32"];
const MARGIN_TEXT = ["0.05", "0.010", "0.005", "0.0004", "0"];

type Tone = View["verdict"][number];
const TONE: Record<Tone, string> = { in: T.green, unsure: T.ochre, out: T.ink4, far: T.ink4, answer: T.red, rest: T.ink4 };
const OPACITY: Record<Tone, number> = { in: 1, unsure: 1, out: 0.9, far: 0.55, answer: 1, rest: 0.75 };

const [R1, R2, R3] = ladder.splits;
const TWIN_WIN = ladder.exact.taken[0];
const TWIN_LOSE = ladder.exact.left[0];
const answerRank = new Map(ANSWER.map((r, j) => [r.c, j]));

const score = (v: number, level: number) => v.toFixed(level >= 3 ? 5 : 4);

export default function RerankFigure({ n }: { n: string }) {
  const [wrapRef, W] = useWidth<HTMLDivElement>(900);
  const [viewRef, inView] = useInView<HTMLDivElement>({ margin: "0px 0px -20% 0px" });
  const reduced = usePrefersReducedMotion();
  const [stage, setStage] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [hover, setHover] = useState<number | null>(null);
  const [realL, setRealL] = useState<RealL>(136);
  const sf = useTween(stage, reduced ? 1 : 750);
  const started = useRef(false);

  useEffect(() => {
    if (!inView || started.current) return;
    started.current = true;
    if (reduced) setStage(LAST);
    else setPlaying(true);
  }, [inView, reduced]);

  useInterval(playing, 2400, () => {
    if (stage >= LAST) {
      setPlaying(false);
      return;
    }
    setStage(stage + 1);
    if (stage + 1 >= LAST) setPlaying(false);
  });

  const play = () => {
    if (playing) {
      setPlaying(false);
      return;
    }
    if (stage >= LAST) setStage(0);
    setPlaying(true);
  };
  const step = () => {
    setPlaying(false);
    setStage(Math.min(LAST, stage + 1));
  };
  const reset = () => {
    setPlaying(false);
    setStage(0);
  };
  const pick = (v: number) => {
    setPlaying(false);
    setStage(v);
  };

  // ---- layout ----
  const side = W >= 740;
  const colW = side ? clamp(Math.round(W * 0.36), 320, 360) : W;
  const plotW = side ? W - colW - 28 : W;
  const compact = plotW < 520;
  const rankW = compact ? 16 : 22;
  const statusW = plotW >= 540 ? 88 : 0;
  const x0 = rankW + 10;
  const x1 = plotW - (statusW ? statusW + 12 : 10);
  const headH = compact ? 36 : 50;
  const rowH = compact ? 9.5 : 10.5;
  const top = headH;
  const rowsBottom = top + N * rowH;
  const axisY = rowsBottom + 6;
  const H = axisY + 34;

  // ---- one continuous stage value drives every position ----
  const a = clamp(Math.floor(sf + 1e-6), 0, LAST);
  const b = Math.min(LAST, a + 1);
  const f = clamp(sf - a, 0, 1);
  const A = VIEWS[a];
  const B = VIEWS[b];
  const dom = lerpDomain(A.dom, B.dom, f);
  const sx = (v: number) => x0 + ((v - dom[0]) / (dom[1] - dom[0])) * (x1 - x0);
  const settled = Math.abs(sf - stage) < 0.03;
  const textStage = f < 0.5 ? a : b;
  const zoom = (VIEWS[0].dom[1] - VIEWS[0].dom[0]) / (VIEWS[stage].dom[1] - VIEWS[stage].dom[0]);

  let band: { lo: number; hi: number; op: number } | null = null;
  if (A.band && B.band) band = { lo: lerp(A.band.lo, B.band.lo, f), hi: lerp(A.band.hi, B.band.hi, f), op: 1 };
  else if (A.band) band = { lo: A.band.lo, hi: A.band.hi, op: 1 - f };
  else if (B.band) band = { lo: B.band.lo, hi: B.band.hi, op: f };

  const ticks = ticksFor(dom[0], dom[1], x1 - x0);
  const toyBytes = TABLE_TOY.reduce((s, l) => s + (l.at <= stage ? l.toy * l.each : 0), 0);

  return (
    <Figure
      n={n}
      title="Refine and rerank"
      hint="hover a row for its scores at every level"
      caption={
        <>
          36 candidates of one toy query. Each whisker is the error a score can have at its level; a whisker clear of the
          ochre band (10th score minus the error, to 11th score plus the error) is settled, green in or grey out, and one
          that touches it goes one rung down the ladder. Press <b>Step</b> or pick a rung: exact checks go only where the
          boundary is unsure, and in the real index the float32 rows are under half a percent of the cost.
        </>
      }
      controls={
        <>
          <StepButton onClick={step} disabled={stage >= LAST} />
          <PlayButton playing={playing} onToggle={play} />
          <ResetButton onClick={reset} />
          <Seg value={stage} options={SEG_LABEL.map((label, value) => ({ value, label }))} onChange={pick} />
          <Seg
            label="real index L"
            value={realL}
            options={REAL_L.map((value) => ({ value, label: fmt(value) }))}
            onChange={setRealL}
          />
          <Spacer />
          <Readout>
            this query: <b>{fmt(toyBytes)}</b> B read
          </Readout>
        </>
      }
    >
      <div ref={viewRef}>
        <div ref={wrapRef} style={{ display: "flex", flexDirection: side ? "row" : "column", gap: side ? 28 : 8 }}>
          <svg
            width={plotW}
            height={H}
            viewBox={`0 0 ${plotW} ${H}`}
            style={{ display: "block", overflow: "visible", flex: "none" }}
            onMouseLeave={() => setHover(null)}
            role="img"
            aria-label="Candidates on a score axis with error whiskers and the 10th/11th boundary band"
          >
            {/* header */}
            {!compact && (
              <text x={x0} y={14} fontSize={12} fill={T.ink2}>
                <tspan fontWeight={600} fill={T.ink}>
                  {stage === 0 ? "Step 0" : `Step ${stage} of ${LAST}`}
                </tspan>
                {" · "}
                {TITLE[stage]}
              </text>
            )}
            <Legend x={x0} y={compact ? 12 : 32} compact={compact} tiny={plotW < 400} />
            {statusW > 0 && (
              <text x={x1 + 12} y={32} fontSize={10.5} fill={T.ink3}>
                settled by
              </text>
            )}

            {/* the band: 10th score - error .. 11th score + error */}
            {band && <Band band={band} sx={sx} x0={x0} x1={x1} y0={top - 2} y1={rowsBottom + 2} />}
            {band && settled && VIEWS[stage].band && (
              <BandLabels view={VIEWS[stage]} stage={stage} sx={sx} x0={x0} x1={x1} y={top - 5} compact={compact} />
            )}

            {/* 10th | 11th row separator */}
            <line
              x1={4}
              x2={x1}
              y1={top + TOP_K * rowH}
              y2={top + TOP_K * rowH}
              stroke={T.line2}
              strokeWidth={0.75}
              strokeDasharray="2 3"
            />
            {Array.from({ length: N }, (_, j) => (
              <text
                key={j}
                x={rankW}
                y={top + (j + 0.5) * rowH + 3}
                textAnchor="end"
                fontSize={compact ? 8 : 8.5}
                fontFamily={MONO}
                fill={j < TOP_K ? T.ink3 : T.ink4}
              >
                {j + 1}
              </text>
            ))}

            {/* hovered row */}
            {hover !== null && (
              <rect
                x={rankW + 3}
                y={top + lerp(A.slot[hover], B.slot[hover], f) * rowH}
                width={plotW - rankW - 3}
                height={rowH}
                fill={alpha(T.ink, 0.06)}
              />
            )}

            {cands.map((_, c) => (
              <CandRow
                key={c}
                c={c}
                a={a}
                b={b}
                f={f}
                top={top}
                rowH={rowH}
                sx={sx}
                x0={x0}
                x1={x1}
                compact={compact}
                status={statusW > 0 ? statusText(c, textStage) : null}
                statusX={x1 + 12}
              />
            ))}

            {/* hover targets, on top */}
            {cands.map((_, c) => (
              <rect
                key={c}
                x={0}
                y={top + lerp(A.slot[c], B.slot[c], f) * rowH}
                width={plotW}
                height={rowH}
                fill="transparent"
                onMouseEnter={() => setHover(c)}
                onClick={() => setHover(c)}
              />
            ))}

            {/* score axis */}
            <line x1={x0} x2={x1} y1={axisY} y2={axisY} stroke={T.line2} />
            {ticks.map((t) => (
              <g key={t.label}>
                <line x1={sx(t.v)} x2={sx(t.v)} y1={axisY} y2={axisY + 4} stroke={T.line2} />
                <text x={sx(t.v)} y={axisY + 15} textAnchor="middle" fontSize={10} fontFamily={MONO} fill={T.ink3}>
                  {t.label}
                </text>
              </g>
            ))}
            <text x={x1} y={axisY + 30} textAnchor="end" fontSize={10.5} fill={T.ink3}>
              cosine score{zoom > 1.5 ? `, zoomed in ×${Math.round(zoom)}` : ""}
            </text>
          </svg>

          <div style={{ width: side ? colW : "100%", flex: "none", fontFamily: "var(--sans)" }}>
            <div style={{ minHeight: side ? 172 : 96, fontSize: 13, lineHeight: 1.5, color: T.ink2 }}>
              {(compact || side) && (
                <div style={{ color: T.ink, fontWeight: 500, marginBottom: 2 }}>
                  {hover !== null
                    ? `Candidate at rank ${VIEWS[stage].slot[hover] + 1}`
                    : `${stage === 0 ? "Step 0" : `Step ${stage} of ${LAST}`} · ${TITLE[stage]}`}
                </div>
              )}
              {hover !== null ? candText(hover, stage) : stageText(stage)}
            </div>
            <LadderTable stage={stage} L={realL} narrow={W < 420} />
          </div>
        </div>
      </div>
    </Figure>
  );
}

function lerpDomain(p: [number, number], q: [number, number], t: number): [number, number] {
  // zoom at a steady rate: centre linear, width geometric
  const c = lerp((p[0] + p[1]) / 2, (q[0] + q[1]) / 2, t);
  const w = Math.exp(lerp(Math.log(p[1] - p[0]), Math.log(q[1] - q[0]), t));
  return [c - w / 2, c + w / 2];
}

function ticksFor(lo: number, hi: number, px: number) {
  const steps = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1];
  const want = Math.max(2, Math.floor(px / 78));
  const stepV = steps.find((s) => (hi - lo) / s <= want) ?? 0.1;
  const dec = Math.max(2, Math.ceil(-Math.log10(stepV) - 1e-9));
  const out: { v: number; label: string }[] = [];
  const k0 = Math.ceil(lo / stepV - 1e-9);
  for (let k = k0; k * stepV <= hi + 1e-12; k++) out.push({ v: k * stepV, label: (k * stepV).toFixed(dec) });
  return out;
}

function Legend({ x, y, compact, tiny }: { x: number; y: number; compact: boolean; tiny: boolean }) {
  const items: [string, string][] = [
    [T.green, tiny ? "in" : "sure in"],
    [T.ochre, "unsure"],
    [T.ink4, tiny ? "out" : "sure out"],
  ];
  let cx = x;
  return (
    <g fontSize={compact ? 10 : 10.5} fill={T.ink3}>
      {items.map(([color, label]) => {
        const at = cx;
        cx += label.length * (compact ? 5.4 : 5.6) + (tiny ? 22 : 26);
        return (
          <g key={label}>
            <line x1={at} x2={at + 12} y1={y - 3.5} y2={y - 3.5} stroke={color} strokeWidth={1.25} />
            <circle cx={at + 6} cy={y - 3.5} r={2.6} fill={color} />
            <text x={at + 17} y={y}>
              {label}
            </text>
          </g>
        );
      })}
      <rect x={cx} y={y - 8.5} width={14} height={10} fill={alpha(T.ochre, 0.12)} stroke={alpha(T.ochre, 0.6)} strokeWidth={0.75} />
      <text x={cx + 19} y={y}>
        {compact ? "band: 10th/11th ± error" : "10th score − error … 11th score + error"}
      </text>
    </g>
  );
}

function Band(props: { band: { lo: number; hi: number; op: number }; sx: (v: number) => number; x0: number; x1: number; y0: number; y1: number }) {
  const { band, sx, x0, x1, y0, y1 } = props;
  const l = clamp(sx(Math.min(band.lo, band.hi)), x0, x1);
  const r = clamp(sx(Math.max(band.lo, band.hi)), x0, x1);
  const edge = alpha(T.ochre, 0.6 * band.op);
  if (r - l < 1.5) {
    const m = (l + r) / 2;
    return <line x1={m} x2={m} y1={y0} y2={y1} stroke={alpha(T.ochre, 0.8 * band.op)} strokeWidth={1.25} />;
  }
  return (
    <g pointerEvents="none">
      <rect x={l} y={y0} width={r - l} height={y1 - y0} fill={alpha(T.ochre, 0.1 * band.op)} />
      <line x1={l} x2={l} y1={y0} y2={y1} stroke={edge} strokeWidth={0.75} />
      <line x1={r} x2={r} y1={y0} y2={y1} stroke={edge} strokeWidth={0.75} />
    </g>
  );
}

function BandLabels(props: { view: View; stage: number; sx: (v: number) => number; x0: number; x1: number; y: number; compact: boolean }) {
  const { view, stage, sx, x0, x1, y, compact } = props;
  const bd = view.band!;
  const l = clamp(sx(Math.min(bd.lo, bd.hi)), x0, x1);
  const r = clamp(sx(Math.max(bd.lo, bd.hi)), x0, x1);
  const fs = compact ? 9 : 10;
  if (stage === 4) {
    return (
      <text x={(l + r) / 2} y={y} textAnchor="middle" fontSize={fs} fontFamily={MONO} fill={T.ochre}>
        10th = 11th = {bd.kth.toFixed(5)}
      </text>
    );
  }
  const e = MARGIN_TEXT[stage];
  const charW = fs * 0.6;
  // left label ends at the band's left edge, right label starts at its right edge;
  // pushed inside the axis when they would stick out, shortened when they collide
  const place = (left: string, right: string) => {
    const lw = left.length * charW;
    const rw = right.length * charW;
    const lx = Math.max(x0 + lw, l - 3);
    const rx = Math.min(x1 - rw, r + 3);
    return { left, right, lx, rx, ok: lx + 6 <= rx };
  };
  let p = place(`10th ${score(bd.kth, stage)} − ${e}`, `11th ${score(bd.next, stage)} + ${e}`);
  if (compact || !p.ok) p = place(`10th − ${e}`, `11th + ${e}`);
  if (!p.ok) {
    return (
      <text x={clamp((l + r) / 2, x0 + 50, x1 - 50)} y={y} textAnchor="middle" fontSize={fs} fontFamily={MONO} fill={T.ochre}>
        10th/11th ± {e}
      </text>
    );
  }
  return (
    <g fontSize={fs} fontFamily={MONO} fill={T.ochre}>
      <text x={p.lx} y={y} textAnchor="end">
        {p.left}
      </text>
      <text x={p.rx} y={y} textAnchor="start">
        {p.right}
      </text>
    </g>
  );
}

function CandRow(props: {
  c: number;
  a: number;
  b: number;
  f: number;
  top: number;
  rowH: number;
  sx: (v: number) => number;
  x0: number;
  x1: number;
  compact: boolean;
  status: { text: string; color: string } | null;
  statusX: number;
}) {
  const { c, a, b, f, top, rowH, sx, x0, x1, compact, status, statusX } = props;
  const A = VIEWS[a];
  const B = VIEWS[b];
  const cd = cands[c];
  const la = A.level[c];
  const lb = B.level[c];
  const e = lerp(cd.est[la], cd.est[lb], f);
  const m = lerp(LEVEL_MARGIN[la], LEVEL_MARGIN[lb], f);
  const y = top + (lerp(A.slot[c], B.slot[c], f) + 0.5) * rowH;
  const ta = A.verdict[c];
  const tb = B.verdict[c];
  const color = ta === tb || f <= 0 ? TONE[ta] : f >= 1 ? TONE[tb] : mix(TONE[ta], TONE[tb], f);
  const op = lerp(OPACITY[ta], OPACITY[tb], f);

  // the interval this candidate had one rung up, while it is being read
  const ghosts: { lo: number; hi: number; op: number }[] = [];
  const ghostOf = (s: number, w: number) => {
    const lp = VIEWS[s - 1].level[c];
    ghosts.push({ lo: cd.est[lp] - LEVEL_MARGIN[lp], hi: cd.est[lp] + LEVEL_MARGIN[lp], op: w });
  };
  if (a >= 1 && A.active[c] && f < 1) ghostOf(a, 1 - f);
  if (b !== a && B.active[c] && f > 0) ghostOf(b, f);

  const xl = sx(e - m);
  const xr = sx(e + m);
  const xd = sx(e);
  const gone = xr < x0 ? "left" : xl > x1 ? "right" : null;
  const capH = compact ? 2.5 : 3;
  const r = compact ? 2.2 : 2.6;
  const chevron = (dir: "left" | "right") =>
    dir === "left" ? `M${x0 + 4} ${y - 2.8} L${x0} ${y} L${x0 + 4} ${y + 2.8}` : `M${x1 - 4} ${y - 2.8} L${x1} ${y} L${x1 - 4} ${y + 2.8}`;

  return (
    <g pointerEvents="none" opacity={op}>
      {ghosts.map((g, j) => {
        const gl = clamp(sx(g.lo), x0, x1);
        const gr = clamp(sx(g.hi), x0, x1);
        return gr - gl > 0.5 ? (
          <rect key={j} x={gl} y={y - 2.5} width={gr - gl} height={5} fill={alpha(T.ochre, 0.16 * g.op)} />
        ) : null;
      })}
      {gone ? (
        <path d={chevron(gone)} fill="none" stroke={color} strokeWidth={1.2} />
      ) : (
        <>
          <line x1={clamp(xl, x0, x1)} x2={clamp(xr, x0, x1)} y1={y} y2={y} stroke={color} strokeWidth={1.2} />
          {xl >= x0 && xr - xl > 2 && <line x1={xl} x2={xl} y1={y - capH} y2={y + capH} stroke={color} strokeWidth={1} />}
          {xr <= x1 && xr - xl > 2 && <line x1={xr} x2={xr} y1={y - capH} y2={y + capH} stroke={color} strokeWidth={1} />}
          {xd >= x0 && xd <= x1 ? (
            <circle cx={xd} cy={y} r={r} fill={color} />
          ) : (
            <path d={chevron(xd < x0 ? "left" : "right")} fill="none" stroke={color} strokeWidth={1.2} />
          )}
        </>
      )}
      {status && (
        <text x={statusX} y={y + 3.2} fontSize={9.5} fontFamily={status.text.startsWith("row") ? MONO : undefined} fill={status.color}>
          {status.text}
        </text>
      )}
    </g>
  );
}

function statusText(c: number, t: number): { text: string; color: string } | null {
  const v = VIEWS[t];
  const tone = v.verdict[c];
  if (t === LAST) {
    if (tone === "answer") return { text: `row ${fmt(cands[c].row)}`, color: T.red };
    return { text: c === TWIN_LOSE ? "tie, higher row" : SETTLED_BY[DECIDED[c]], color: T.ink4 };
  }
  if (DECIDED[c] === 0) return { text: "too far", color: T.ink4 };
  if (t === 0) return null;
  if (DECIDED[c] <= t) {
    const text = DECIDED[c] === 4 ? (c === TWIN_WIN ? "tie, lower row" : "tie, higher row") : SETTLED_BY[DECIDED[c]];
    return { text, color: TONE[tone] === T.ink4 ? T.ink3 : TONE[tone] };
  }
  return { text: "unsure", color: T.ochre };
}

const num = (v: ReactNode) => <span style={{ fontFamily: MONO, color: T.ink }}>{v}</span>;

function stageText(t: number): ReactNode {
  const nav = VIEWS[0].band!;
  switch (t) {
    case 0:
      return (
        <>
          {N} candidates scored with the 16-byte navigation codes, which are rough. Step 3 refines only those within{" "}
          {REFINE_MARGIN.toFixed(2)} of the 10th best ({num(nav.kth.toFixed(4))}), that is, whose ±{NAV_HALF.toFixed(2)} whisker
          reaches the band: {num(ladder.refined.length)} of them. The {ladder.far.length} below are too far and are dropped.
        </>
      );
    case 1:
      return (
        <>
          The {ladder.refined.length} read their 16-byte residual code; score = navigation + residual, within ±
          {RERANK_MARGIN.toFixed(3)}. Sure in: ahead of the 11th ({num(R1.next.toFixed(4))}) by more than 2 × {RERANK_MARGIN.toFixed(3)}.
          Sure out: behind the 10th ({num(R1.kth.toFixed(4))}) by more than that. {num(R1.inside.length)} in,{" "}
          {num(R1.out.length)} out, {num(R1.unsure.length)} unsure. The {ladder.mapped.length} in or unsure get their
          database rows from id_map.u32 (4 bytes each).
        </>
      );
    case 2:
      return (
        <>
          The {R2.read.length} unsure read their 64-byte int8 copy, within ±{INT8_MARGIN.toFixed(3)}, for the {R2.k} places
          still open. {num(R2.inside.length)} more in, {num(R2.out.length)} out, {num(R2.unsure.length)} still unsure.
        </>
      );
    case 3:
      return (
        <>
          The {R3.read.length} read the 64-byte int8 residual. Every coordinate is now within half a step (scale / 254) of
          the real one, so this query's scores are within ±{FINE_BOUND.toFixed(4)}: a hard bound, not an estimate.{" "}
          {num(R3.inside.length)} more in, {num(R3.out.length)} out. The last {R3.unsure.length} have exactly the same score.
        </>
      );
    case 4:
      return (
        <>
          The {ladder.exact.read.length} read their 256-byte float32 row from the database: exact cosine{" "}
          {num(cands[TWIN_WIN].s.toFixed(5))} for both, the same vector stored twice. {ladder.exact.need} place is left; the
          tie goes to the lower row, {num(fmt(cands[TWIN_WIN].row))} over {fmt(cands[TWIN_LOSE].row)}.
        </>
      );
    default: {
      const by = [1, 2, 3, 4].map((s) => ANSWER.filter((r) => DECIDED[r.c] === s).length);
      return (
        <>
          The answer is these {TOP_K} database rows, by score, ties to the lower row. Settled by the residual code {by[0]},
          int8 copy {by[1]}, int8 residual {by[2]}, float32 row {by[3]}: of {N} candidates only {ladder.exact.read.length}{" "}
          needed the 256-byte row.
        </>
      );
    }
  }
}

function candText(c: number, t: number): ReactNode {
  const cd = cands[c];
  const reached = VIEWS[t].level[c];
  const deepest = VIEWS[LAST].level[c];
  const parts: ReactNode[] = [];
  for (let l = 0; l <= 4; l++) {
    if (l > deepest) break;
    const known = l <= reached;
    parts.push(
      <span key={l} style={{ whiteSpace: "nowrap" }}>
        {l > 0 && " → "}
        {LEVEL_SHORT[l]}{" "}
        {known ? (
          <>
            {num(score(cd.est[l], l))}
            {l < 4 && <span style={{ color: T.ink3 }}> ±{MARGIN_TEXT[l]}</span>}
          </>
        ) : (
          <span style={{ color: T.ink3 }}>not yet</span>
        )}
      </span>,
    );
  }
  const tone = VIEWS[t].verdict[c];
  const mapped = t >= 1 && ladder.mapped.includes(c);
  let verdict = "";
  if (tone === "answer") verdict = `answer #${(answerRank.get(c) ?? 0) + 1}`;
  else if (tone === "rest") verdict = "not in the answer";
  else if (tone === "far") verdict = "too far to refine";
  else if (tone === "in") verdict = "sure in";
  else if (tone === "out") verdict = t === 0 ? "too far to refine" : "sure out";
  else verdict = t === 0 ? "to be refined" : "unsure";
  const twin = (DUP as readonly number[]).includes(c);
  return (
    <>
      Index ID {num(fmt(cd.id))}
      {mapped ? (
        <>
          {" "}
          → database row {num(fmt(cd.row))}
        </>
      ) : null}
      : {verdict}. {parts}.
      {deepest < 4 && (
        <span style={{ color: T.ink3 }}>
          {" "}
          Its exact score ({cd.s.toFixed(4)}) is never computed.
        </span>
      )}
      {twin && <span style={{ color: T.ink3 }}> Same vector as ID {fmt(cands[c === DUP[0] ? DUP[1] : DUP[0]].id)}.</span>}
    </>
  );
}

const TABLE_TOY = [
  { name: "residual code", file: "ref_sq2.u8", color: T.violet, each: SIZE.residual, at: 1, toy: TOY_READS.refine, dist: true },
  { name: "ID → row", file: "id_map.u32", color: T.green, each: SIZE.idmap, at: 1, toy: TOY_READS.idmap, dist: false },
  { name: "int8 copy", file: "sq8h.i8", color: T.ochre, each: SIZE.int8, at: 2, toy: TOY_READS.int8, dist: true },
  { name: "int8 residual", file: "sq8rh.i8", color: T.rust, each: SIZE.int8res, at: 3, toy: TOY_READS.int8res, dist: true },
  { name: "float32 row", file: "database", color: T.red, each: SIZE.row, at: 4, toy: TOY_READS.row, dist: true },
];

function realLines(L: RealL) {
  const r = RERANK_STATS[L];
  const fb = BYTES_PER_FILE[L];
  const bytes = [fb["ref_sq2.u8"], fb["id_map.u32"], fb["sq8h.i8"], fb["sq8rh.i8"], fb["database .dat"]];
  const reads = [r.refine, fb["id_map.u32"] / SIZE.idmap, r.int8, r.residual, r.float32];
  return TABLE_TOY.map((l, j) => ({ reads: reads[j], bytes: bytes[j], cost: bytes[j] * (l.dist ? 1 + DIST_SHARE : 1) }));
}

function LadderTable({ stage, L, narrow }: { stage: number; L: RealL; narrow: boolean }) {
  const real = realLines(L);
  const total = PER_QUERY[L].cost;
  const cost = real.reduce((s, l) => s + l.cost, 0);
  const rowCost = real[4].cost;
  const toyTotal = TABLE_TOY.reduce((s, l) => s + (l.at <= stage ? l.toy * l.each : 0), 0);
  const cell = { padding: "3px 0 3px 10px", textAlign: "right" as const, fontFamily: MONO, whiteSpace: "nowrap" as const };
  const head = { ...cell, fontFamily: "var(--sans)", fontWeight: 400, color: T.ink3, fontSize: 11 };
  const fmtReads = (v: number) => (v < 1 ? v.toFixed(2) : fmt(v, 1));
  return (
    <div style={{ marginTop: 8, fontVariantNumeric: "tabular-nums", overflowX: "auto" }}>
      <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12, color: T.ink2 }}>
        <thead>
          <tr>
            <th />
            {!narrow && <th />}
            <th colSpan={2} style={{ ...head, whiteSpace: "normal", borderBottom: `1px solid ${T.line}` }}>
              this query
            </th>
            <th colSpan={2} style={{ ...head, whiteSpace: "normal", borderBottom: `1px solid ${T.line}` }}>
              real, per query, L = {fmt(L)}
            </th>
          </tr>
          <tr>
            <th style={{ ...head, textAlign: "left", paddingLeft: 0 }}>read</th>
            {!narrow && <th style={head}>each</th>}
            <th style={head}>reads</th>
            <th style={head}>bytes</th>
            <th style={head}>reads</th>
            <th style={head}>bytes</th>
          </tr>
        </thead>
        <tbody>
          {TABLE_TOY.map((l, j) => {
            const done = l.at <= stage;
            const now = l.at === stage;
            return (
              <tr key={l.file} style={{ background: now ? alpha(T.ink, 0.05) : "transparent", borderTop: `1px solid ${T.line}` }}>
                <td style={{ padding: "3px 0", whiteSpace: "nowrap", color: now ? T.ink : T.ink2 }}>
                  <span style={{ display: "inline-block", width: 8, height: 8, background: l.color, marginRight: 6, verticalAlign: 0 }} />
                  {l.name}
                </td>
                {!narrow && <td style={{ ...cell, color: T.ink3 }}>{l.each} B</td>}
                <td style={{ ...cell, color: done ? T.ink : T.ink4 }}>{done ? l.toy : "·"}</td>
                <td style={{ ...cell, color: done ? T.ink : T.ink4 }}>{done ? fmt(l.toy * l.each) : "·"}</td>
                <td style={cell}>{fmtReads(real[j].reads)}</td>
                <td style={cell}>{fmt(real[j].bytes)}</td>
              </tr>
            );
          })}
          <tr style={{ borderTop: `1px solid ${T.line2}` }}>
            <td style={{ padding: "3px 0", color: T.ink3 }}>total</td>
            {!narrow && <td />}
            <td />
            <td style={{ ...cell, color: T.ink }}>{fmt(toyTotal)}</td>
            <td />
            <td style={{ ...cell, color: T.ink }}>{fmt(real.reduce((s, l) => s + l.bytes, 0))}</td>
          </tr>
        </tbody>
      </table>
      <div style={{ marginTop: 6, fontSize: 12, lineHeight: 1.45, color: T.ink3 }}>
        Real cost of these reads at L = {fmt(L)}: <span style={{ fontFamily: MONO, color: T.ink2 }}>{fmt(cost)}</span> of{" "}
        {fmt(total)} per query ({((cost / total) * 100).toFixed(1)}%); the float32 rows{" "}
        <span style={{ fontFamily: MONO, color: T.ink2 }}>{fmt(rowCost)}</span> ({((rowCost / total) * 100).toFixed(2)}%). All but
        id_map also count as distance bytes.
      </div>
    </div>
  );
}
