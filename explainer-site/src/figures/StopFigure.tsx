import { useEffect, useMemo, useRef, useState, type PointerEvent as ReactPointerEvent, type ReactNode } from "react";
import { Figure } from "../components/Figure";
import { PlayButton, Readout, ResetButton, Seg, Slider, Spacer, StepButton } from "../components/controls";
import { STOP_MODELS } from "../data/real";
import { fmt } from "../lib/format";
import { useInView, useInterval, usePrefersReducedMotion, useWidth } from "../lib/hooks";
import { T, alpha } from "../lib/theme";
import {
  EVERY,
  INNER,
  MODEL,
  WIDTHS,
  checkAt,
  missAt,
  question,
  stopAt,
  walkFor,
  type Eval,
  type Walk,
  type Width,
} from "./StopFigure.data";

const MONO = "var(--mono)";
const f3 = (v: number) => (v < 0 ? "−" : "") + Math.abs(v).toFixed(3);
const signed = (v: number) => (v < 0 ? "−" : "+") + Math.abs(v).toFixed(3);
const leafColor = (v: number) => (v >= 0 ? T.green : T.red);
const TREES = MODEL.split.length;

export default function StopFigure({ n }: { n: string }) {
  const [wrapRef, W] = useWidth<HTMLDivElement>(900);
  const [viewRef, inView] = useInView<HTMLDivElement>({ margin: "0px 0px -20% 0px" });
  const reduced = usePrefersReducedMotion();
  const [width, setWidth] = useState<Width>(136);
  const [step, setStep] = useState(() => walkFor(136).learned ?? 0);
  const [playing, setPlaying] = useState(false);
  const [open, setOpen] = useState<number | null>(null);
  const [hot, setHot] = useState<number | null>(null);
  const pauseAt = useRef<number | null>(null);
  const started = useRef(false);

  const walk = walkFor(width);
  const end = walk.textbook;
  const s = Math.min(step, end);
  const check = checkAt(walk, s);
  const thr = stopAt(width);
  const stopNow = check.ev.total >= thr;
  // shared scales, so switching L keeps the axes still
  const domains = useMemo(() => {
    let lo = 0;
    let hi = Math.max(MODEL.bias, ...WIDTHS.map(stopAt));
    for (const L of WIDTHS)
      for (const c of walkFor(L).checks) {
        lo = Math.min(lo, c.ev.total);
        hi = Math.max(hi, c.ev.total);
      }
    const xMax = Math.max(...WIDTHS.map((L) => walkFor(L).textbook));
    return {
      total: [Math.floor((lo - 0.2) * 2) / 2, Math.ceil((hi + 0.2) * 2) / 2] as const,
      xMax: Math.ceil((xMax + 1) / EVERY) * EVERY,
    };
  }, []);

  useEffect(() => {
    if (!inView || started.current) return;
    started.current = true;
    if (reduced) return;
    setStep(0);
    pauseAt.current = walk.learned;
    setPlaying(true);
  }, [inView, reduced, walk]);

  useInterval(playing, 45, () => {
    const next = Math.min(end, s + 1);
    setStep(next);
    if (pauseAt.current !== null && next >= pauseAt.current) {
      pauseAt.current = null;
      setPlaying(false);
    } else if (next >= end) setPlaying(false);
  });

  const play = () => {
    if (playing) {
      setPlaying(false);
      return;
    }
    let from = s;
    if (s >= end) {
      from = 0;
      setStep(0);
    }
    pauseAt.current = walk.learned !== null && from < walk.learned ? walk.learned : null;
    setPlaying(true);
  };
  const nextCheck = () => {
    setPlaying(false);
    setStep(Math.min(end, (Math.floor(s / EVERY) + 1) * EVERY));
  };
  const reset = () => {
    setPlaying(false);
    setStep(0);
  };
  const pickWidth = (L: Width) => {
    setPlaying(false);
    setWidth(L);
    setStep(Math.min(s, walkFor(L).textbook));
  };
  const scrub = (v: number) => {
    setPlaying(false);
    setStep(Math.max(0, Math.min(end, Math.round(v))));
  };

  // ---- layout ----
  const stacked = W < 700;
  const gap = 28;
  const bW = stacked ? W : Math.round((W - gap) * 0.56);
  const cW = stacked ? W : W - gap - bW;
  const cellH = stacked ? 58 : 64;
  const bH = 4 * cellH;
  const detailList = bW < 520;

  const wide = STOP_MODELS.wide;
  const status = describe(hot ?? open, check.ev, check.x, check.step, thr, width);

  return (
    <Figure
      n={n}
      title="The learned stop"
      hint="drag along the timeline · click a tree"
      caption={
        <>
          The 16 trees and the stop thresholds are the real ones; the walk is simulated on a toy graph, so its scores are
          only illustrative. Press <b>Play</b> or drag along the timeline: every 8 steps the trees look at 16 numbers about
          the walk, and the walk ends at the first check whose total reaches the threshold for its width. Click a tree to
          read its questions.
        </>
      }
      controls={
        <>
          <PlayButton playing={playing} onToggle={play} />
          <StepButton onClick={nextCheck} disabled={s >= end}>
            Next check
          </StepButton>
          <ResetButton onClick={reset} />
          <Slider label="step" value={s} min={0} max={end} step={1} onChange={scrub} format={(v) => String(v)} />
          <Seg<Width>
            label="L"
            value={width}
            options={WIDTHS.map((L) => ({ value: L, label: String(L) }))}
            onChange={pickWidth}
          />
          <Spacer />
          <Readout>
            total <b>{f3(check.ev.total)}</b> {stopNow ? "≥" : "<"} <b>{thr.toFixed(3)}</b> · {stopNow ? "stop" : "keep walking"}
          </Readout>
        </>
      }
    >
      <div ref={viewRef}>
        <div ref={wrapRef}>
          <Timeline walk={walk} W={W} H={stacked ? 200 : 216} s={s} thr={thr} xMax={domains.xMax} tDom={domains.total} onScrub={scrub} />
          <div style={{ display: "flex", flexDirection: stacked ? "column" : "row", gap: stacked ? 18 : gap, marginTop: 14 }}>
            <div style={{ width: bW }}>
              <PanelHead
                label={open === null ? `16 trees at the check of step ${check.step}` : `Tree ${open + 1} of 16, check of step ${check.step}`}
                right={
                  open === null ? (
                    <span style={{ color: T.ink3 }}>click a tree</span>
                  ) : (
                    <button type="button" className="btn" style={{ padding: "2px 8px", fontSize: 12 }} onClick={() => setOpen(null)}>
                      All 16 trees
                    </button>
                  )
                }
              />
              {open === null ? (
                <TreeGrid ev={check.ev} W={bW} cellH={cellH} hot={hot} onHot={setHot} onOpen={setOpen} />
              ) : detailList ? (
                <TreeList t={open} ev={check.ev} x={check.x} />
              ) : (
                <TreeDetail t={open} ev={check.ev} x={check.x} W={bW} H={bH} />
              )}
            </div>
            <div style={{ width: cW }}>
              <PanelHead
                label="bias + 16 leaves = total"
                right={
                  <span style={{ color: T.green }}>
                    stop at ≥ <span style={{ fontFamily: MONO }}>{thr.toFixed(3)}</span> for L = {width}
                  </span>
                }
              />
              <SumPanel
                ev={check.ev}
                W={cW}
                H={stacked ? 17 * 11 + 70 : bH}
                thr={thr}
                dom={domains.total}
                hot={hot ?? open}
                onHot={setHot}
                onOpen={setOpen}
              />
            </div>
          </div>
          <div style={{ minHeight: 40, marginTop: 10, fontFamily: "var(--sans)", fontSize: 13, lineHeight: 1.5, color: T.ink2 }}>{status}</div>
          <div style={{ marginTop: 6, fontFamily: "var(--sans)", fontSize: 12, lineHeight: 1.5, color: T.ink3 }}>
            Real models: {TREES} trees of depth 3 in <Mono>{fmt(MODEL.bytes)}</Mono> bytes for narrow searches, checked every 8
            steps; {wide.split.length} trees in <Mono>{fmt(wide.bytes)}</Mono> bytes for L ≥ 640, checked every 32 steps. Stop
            when total ≥ log((1 − miss) / miss), miss = 0.15 × min(1, 200 / L)<sup>0.6</sup>: for L = {width}, miss ={" "}
            <Mono>{missAt(width).toFixed(3)}</Mono> → <Mono>{thr.toFixed(3)}</Mono>.
          </div>
        </div>
      </div>
    </Figure>
  );
}

const Mono = ({ children }: { children: ReactNode }) => <span style={{ fontFamily: MONO, color: T.ink2 }}>{children}</span>;

function PanelHead({ label, right }: { label: string; right: ReactNode }) {
  return (
    <div
      style={{
        display: "flex",
        alignItems: "center",
        justifyContent: "space-between",
        height: 22,
        marginBottom: 4,
        fontFamily: "var(--sans)",
        fontSize: 11,
        letterSpacing: "0.08em",
        textTransform: "uppercase",
        color: T.ink3,
      }}
    >
      <span>{label}</span>
      <span style={{ textTransform: "none", letterSpacing: 0 }}>{right}</span>
    </div>
  );
}

// ---- Panel A: the walk over time ----
function Timeline(props: {
  walk: Walk;
  W: number;
  H: number;
  s: number;
  thr: number;
  xMax: number;
  tDom: readonly [number, number];
  onScrub: (step: number) => void;
}) {
  const { walk, W, H, s, thr, xMax, tDom, onScrub } = props;
  const narrow = W < 560;
  const left = narrow ? 34 : 44;
  const right = narrow ? 40 : 56;
  const top = 18;
  const totalH = 54;
  const axisH = 18;
  const gapH = 12;
  const scoreH = H - top - totalH - axisH - gapH;
  const plotW = W - left - right;
  const sx = (step: number) => left + (step / xMax) * plotW;
  const Y0 = 0.55;
  const Y1 = 0.9;
  const sy = (v: number) => top + (1 - (Math.max(Y0, Math.min(Y1, v)) - Y0) / (Y1 - Y0)) * scoreH;
  const tTop = top + scoreH + gapH;
  const ty = (v: number) => tTop + (1 - (v - tDom[0]) / (tDom[1] - tDom[0])) * totalH;
  const end = walk.textbook;

  const line = (key: "s1" | "s10" | "s100", upto: number) => {
    let d = "";
    for (let i = 0; i <= Math.min(upto, walk.steps.length - 1); i++) {
      const v = walk.steps[i][key];
      if (v <= -1) continue;
      d += `${d ? "L" : "M"}${sx(i).toFixed(1)} ${sy(v).toFixed(1)}`;
    }
    return d;
  };
  const totalPath = (upto: number) => {
    let d = "";
    for (const c of walk.checks) {
      if (c.step > upto) break;
      const x = sx(c.step);
      const y = ty(c.ev.total);
      d += d ? `H${x.toFixed(1)}V${y.toFixed(1)}` : `M${x.toFixed(1)} ${y.toFixed(1)}`;
    }
    return d;
  };
  const changes: number[] = [];
  for (let i = 1; i < walk.steps.length && i <= s; i++) if (walk.steps[i].since10 === 0) changes.push(i);

  const lines = [
    { key: "s1" as const, label: "best", color: T.ink2, w: 1.25 },
    { key: "s10" as const, label: "10th", color: T.ochre, w: 2 },
    { key: "s100" as const, label: "100th", color: T.ink3, w: 1.25 },
  ];
  const last = walk.steps[Math.min(end, walk.steps.length - 1)];
  const learned = walk.learned;
  const pick = (e: ReactPointerEvent<SVGRectElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    onScrub(((e.clientX - r.left) / r.width) * xMax);
  };
  const ticks = [];
  const tickEvery = narrow ? 100 : 50;
  for (let v = 0; v <= xMax; v += tickEvery) ticks.push(v);

  return (
    <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} style={{ display: "block", overflow: "visible", touchAction: "none" }}>
      {/* score axis */}
      {[0.6, 0.7, 0.8, 0.9].map((v) => (
        <g key={v}>
          <line x1={left} x2={left + plotW} y1={sy(v)} y2={sy(v)} stroke={T.line} strokeWidth={0.75} />
          <text x={left - 6} y={sy(v) + 3.5} textAnchor="end" fontSize={9.5} fontFamily={MONO} fill={T.ink3}>
            {v.toFixed(1)}
          </text>
        </g>
      ))}
      <text x={left} y={top - 7} fontSize={11} fill={T.ink3} letterSpacing="0.08em">
        SCORES
      </text>
      {!narrow && (
        <g transform={`translate(${left + plotW} ${top - 10})`} fontSize={10.5} fill={T.ink3}>
          <circle cx={-148} cy={-3.5} r={2.2} fill={T.blue} />
          <text x={-142} y={0}>
            candidate opened at each step
          </text>
        </g>
      )}

      {/* popped: the candidate opened at each step */}
      {walk.steps.map((st, i) => (
        <circle key={i} cx={sx(i)} cy={sy(st.popped)} r={1.3} fill={alpha(T.blue, i <= s ? 0.55 : 0.14)} />
      ))}
      {/* top-10 changes */}
      {changes.map((i) => (
        <line key={i} x1={sx(i)} x2={sx(i)} y1={top} y2={top + 5} stroke={T.ochre} strokeWidth={1} />
      ))}
      {lines.map((l) => (
        <g key={l.key}>
          <path d={line(l.key, end)} fill="none" stroke={l.color} strokeOpacity={0.22} strokeWidth={l.w} />
          <path d={line(l.key, s)} fill="none" stroke={l.color} strokeWidth={l.w} strokeLinejoin="round" />
          <text x={sx(end) + 5} y={sy(last[l.key]) + 3.5} fontSize={10} fill={l.color}>
            {l.label}
          </text>
        </g>
      ))}

      {/* model total at each check */}
      <line x1={left} x2={left + plotW} y1={ty(0)} y2={ty(0)} stroke={T.line} strokeWidth={0.75} />
      <text x={left - 6} y={ty(0) + 3.5} textAnchor="end" fontSize={9.5} fontFamily={MONO} fill={T.ink3}>
        0
      </text>
      <text x={left - 6} y={tTop + 4} textAnchor="end" fontSize={10} fill={T.ink3}>
        total
      </text>
      <line x1={left} x2={left + plotW} y1={ty(thr)} y2={ty(thr)} stroke={T.green} strokeWidth={1} strokeDasharray="4 3" />
      <text x={left + plotW + 5} y={ty(thr) + 3.5} fontSize={9.5} fontFamily={MONO} fill={T.green}>
        {thr.toFixed(3)}
      </text>
      <path d={totalPath(end)} fill="none" stroke={T.ink3} strokeOpacity={0.25} strokeWidth={1} />
      <path d={totalPath(s)} fill="none" stroke={T.ink2} strokeWidth={1.25} />
      {walk.checks.map((c) => {
        const past = c.step <= s;
        const go = c.ev.total >= thr;
        return (
          <circle
            key={c.step}
            cx={sx(c.step)}
            cy={ty(c.ev.total)}
            r={2.4}
            fill={past ? (go ? T.green : T.paper2) : T.paper2}
            stroke={past ? (go ? T.green : T.ink2) : T.ink4}
            strokeWidth={1}
          />
        );
      })}

      {/* x axis: steps, with a tick at every check */}
      {walk.checks.map((c) => (
        <line key={c.step} x1={sx(c.step)} x2={sx(c.step)} y1={tTop + totalH + 2} y2={tTop + totalH + 5} stroke={T.line2} strokeWidth={1} />
      ))}
      {ticks.map((v) => (
        <text key={v} x={sx(v)} y={tTop + totalH + 16} textAnchor="middle" fontSize={9.5} fontFamily={MONO} fill={T.ink3}>
          {v}
        </text>
      ))}
      <text x={left + plotW + 5} y={tTop + totalH + 16} fontSize={10} fill={T.ink3}>
        step
      </text>

      {/* the two stops */}
      <line x1={sx(end)} x2={sx(end)} y1={top} y2={tTop + totalH} stroke={T.ink3} strokeWidth={1} strokeDasharray="3 3" />
      <text x={sx(end) - 4} y={tTop - 4} textAnchor="end" fontSize={10} fill={T.ink3}>
        textbook stop · {end}
      </text>
      {/* cursor */}
      <line x1={sx(s)} x2={sx(s)} y1={top} y2={tTop + totalH + 4} stroke={T.ink} strokeWidth={1} />
      <path d={`M${sx(s) - 4} ${tTop + totalH + 9} L${sx(s) + 4} ${tTop + totalH + 9} L${sx(s)} ${tTop + totalH + 3} Z`} fill={T.ink} />

      {learned !== null && (
        <g>
          <line x1={sx(learned)} x2={sx(learned)} y1={top - 4} y2={tTop + totalH} stroke={T.green} strokeWidth={1.25} />
          <text x={sx(learned) + 4} y={top - 7} fontSize={10.5} fontWeight={600} fill={T.green}>
            learned stop · {learned}
          </text>
        </g>
      )}

      <rect
        x={left}
        y={top}
        width={plotW}
        height={tTop + totalH + 10 - top}
        fill="transparent"
        style={{ cursor: "ew-resize" }}
        onPointerDown={(e) => {
          e.currentTarget.setPointerCapture(e.pointerId);
          pick(e);
        }}
        onPointerMove={(e) => {
          if (e.buttons & 1) pick(e);
        }}
      />
    </svg>
  );
}

// ---- Panel B: the 16 trees ----
const nodeX = (node: number, x0: number, w: number) => {
  const depth = Math.floor(Math.log2(node + 1));
  const p = node - (2 ** depth - 1);
  return x0 + ((p + 0.5) / 2 ** depth) * w;
};

function TreeGrid(props: {
  ev: Eval;
  W: number;
  cellH: number;
  hot: number | null;
  onHot: (t: number | null) => void;
  onOpen: (t: number) => void;
}) {
  const { ev, W, cellH, hot, onHot, onOpen } = props;
  const cw = W / 4;
  return (
    <svg width={W} height={4 * cellH} viewBox={`0 0 ${W} ${4 * cellH}`} style={{ display: "block" }} onMouseLeave={() => onHot(null)}>
      {Array.from({ length: TREES }, (_, t) => {
        const cx = (t % 4) * cw;
        const cy = Math.floor(t / 4) * cellH;
        const path = ev.paths[t];
        const on = new Set(path);
        const pad = 8;
        const tw = cw - 2 * pad;
        const ys = [cy + 12, cy + 23, cy + 34, cy + 45];
        const leaf = ev.leaves[t];
        const v = ev.values[t];
        const edges: ReactNode[] = [];
        const nodes: ReactNode[] = [];
        for (let node = 0; node < INNER; node++) {
          const d = Math.floor(Math.log2(node + 1));
          const x = nodeX(node, cx + pad, tw);
          for (const child of [2 * node + 1, 2 * node + 2]) {
            const xc = nodeX(child, cx + pad, tw);
            const active = on.has(node) && on.has(child);
            edges.push(
              <line
                key={`${node}-${child}`}
                x1={x}
                y1={ys[d]}
                x2={xc}
                y2={ys[d + 1]}
                stroke={active ? T.ink : T.line2}
                strokeWidth={active ? 1.5 : 0.75}
              />,
            );
          }
          nodes.push(
            <circle key={node} cx={x} cy={ys[d]} r={2.2} fill={on.has(node) ? T.ink : T.paper2} stroke={on.has(node) ? T.ink : T.line2} strokeWidth={1} />,
          );
        }
        const leaves = Array.from({ length: 8 }, (_, l) => {
          const node = INNER + l;
          const x = nodeX(node, cx + pad, tw);
          const lv = MODEL.value[t][l];
          const reached = l === leaf;
          const a = Math.min(1, 0.25 + Math.abs(lv) / 0.12);
          return (
            <rect
              key={l}
              x={x - (reached ? 3.5 : 2.5)}
              y={ys[3] - (reached ? 3.5 : 2.5)}
              width={reached ? 7 : 5}
              height={reached ? 7 : 5}
              fill={alpha(leafColor(lv), reached ? 1 : a * 0.35)}
            />
          );
        });
        return (
          <g key={t} style={{ cursor: "pointer" }} onMouseEnter={() => onHot(t)} onClick={() => onOpen(t)}>
            <rect x={cx + 1} y={cy + 1} width={cw - 2} height={cellH - 2} rx={3} fill={hot === t ? alpha(T.ink, 0.05) : "transparent"} />
            <text x={cx + 4} y={cy + 10} fontSize={9} fontFamily={MONO} fill={T.ink4}>
              {t + 1}
            </text>
            {edges}
            {nodes}
            {leaves}
            {cw >= 100 && (
              <text
                x={Math.max(cx + 20, Math.min(cx + cw - 20, nodeX(INNER + leaf, cx + pad, tw)))}
                y={ys[3] + 15}
                textAnchor="middle"
                fontSize={9.5}
                fontFamily={MONO}
                fill={leafColor(v)}
              >
                {signed(v)}
              </text>
            )}
          </g>
        );
      })}
    </svg>
  );
}

function wrap(text: string, max: number): string[] {
  const out: string[] = [];
  let cur = "";
  for (const w of text.split(" ")) {
    if (cur && (cur + " " + w).length > max) {
      out.push(cur);
      cur = w;
    } else cur = cur ? `${cur} ${w}` : w;
  }
  if (cur) out.push(cur);
  return out;
}

function TreeDetail(props: { t: number; ev: Eval; x: number[]; W: number; H: number }) {
  const { t, ev, x, W, H } = props;
  const path = ev.paths[t];
  const on = new Set(path);
  const gapX = 10;
  const boxH = 54;
  const levelY = [4, 4 + boxH + 22, 4 + 2 * (boxH + 22)];
  const leafY = levelY[2] + boxH + 20;
  const leafH = 22;
  const boxW = (d: number) => Math.min(210, (W - (2 ** d - 1) * gapX) / 2 ** d);
  const centre = (node: number) => nodeX(node, 0, W);
  const nodes: ReactNode[] = [];
  const edges: ReactNode[] = [];
  for (let node = 0; node < INNER; node++) {
    const d = Math.floor(Math.log2(node + 1));
    const bw = boxW(d);
    const cx = centre(node);
    const q = question(t, node);
    const active = on.has(node);
    const yes = active && path[d + 1] === 2 * node + 2;
    const lines = wrap(`${q.text} > ${q.cut}?`, Math.max(12, Math.floor((bw - 12) / 5.4))).slice(0, 3);
    nodes.push(
      <g key={node}>
        <rect
          x={cx - bw / 2}
          y={levelY[d]}
          width={bw}
          height={boxH}
          rx={3}
          fill={active ? T.paper2 : alpha(T.paper3, 0.35)}
          stroke={active ? T.ink2 : T.line}
          strokeWidth={active ? 1.25 : 1}
        />
        {lines.map((ln, i) => (
          <text key={i} x={cx} y={levelY[d] + 14 + i * 12} textAnchor="middle" fontSize={10.5} fill={active ? T.ink : T.ink3}>
            {ln}
          </text>
        ))}
        <text x={cx} y={levelY[d] + boxH - 6} textAnchor="middle" fontSize={10} fontFamily={MONO} fill={active ? T.ink2 : T.ink4}>
          now {q.now(x)}
          {active ? (yes ? " → yes" : " → no") : ""}
        </text>
      </g>,
    );
    for (const [child, label] of [
      [2 * node + 1, "no"],
      [2 * node + 2, "yes"],
    ] as const) {
      const isLeaf = child >= INNER;
      const x2 = centre(child);
      const y1 = levelY[d] + boxH;
      const y2 = isLeaf ? leafY : levelY[d + 1];
      const act = active && on.has(child);
      edges.push(
        <g key={`${node}-${child}`}>
          <line x1={cx} y1={y1} x2={x2} y2={y2} stroke={act ? T.ink : T.line2} strokeWidth={act ? 1.5 : 1} />
          <text
            x={(cx + x2) / 2 + (label === "no" ? -5 : 5)}
            y={(y1 + y2) / 2 + 3}
            textAnchor={label === "no" ? "end" : "start"}
            fontSize={9.5}
            fill={act ? T.ink2 : T.ink4}
          >
            {label}
          </text>
        </g>,
      );
    }
  }
  const lw = (W - 7 * 6) / 8;
  const leaves = Array.from({ length: 8 }, (_, l) => {
    const v = MODEL.value[t][l];
    const reached = l === ev.leaves[t];
    const cx = centre(INNER + l);
    return (
      <g key={l}>
        <rect
          x={cx - lw / 2}
          y={leafY}
          width={lw}
          height={leafH}
          rx={3}
          fill={reached ? alpha(leafColor(v), 0.14) : "transparent"}
          stroke={reached ? leafColor(v) : T.line}
          strokeWidth={reached ? 1.5 : 1}
        />
        <text
          x={cx}
          y={leafY + 15}
          textAnchor="middle"
          fontSize={10.5}
          fontFamily={MONO}
          fontWeight={reached ? 600 : 400}
          fill={reached ? leafColor(v) : alpha(leafColor(v), 0.6)}
        >
          {signed(v)}
        </text>
      </g>
    );
  });
  return (
    <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} style={{ display: "block" }}>
      {edges}
      {nodes}
      {leaves}
    </svg>
  );
}

function TreeList({ t, ev, x }: { t: number; ev: Eval; x: number[] }) {
  const path = ev.paths[t];
  const v = ev.values[t];
  return (
    <div style={{ fontFamily: "var(--sans)", fontSize: 13, lineHeight: 1.45, color: T.ink2 }}>
      {path.slice(0, -1).map((node, d) => {
        const q = question(t, node);
        const yes = path[d + 1] === 2 * node + 2;
        return (
          <div key={node} style={{ display: "grid", gridTemplateColumns: "22px 1fr", padding: "6px 0", borderBottom: `1px solid ${T.line}` }}>
            <span style={{ fontFamily: MONO, color: T.ink4, fontSize: 11 }}>Q{d + 1}</span>
            <span>
              {q.text} &gt; <Mono>{q.cut}</Mono>? <span style={{ color: T.ink3 }}>now</span> <Mono>{q.now(x)}</Mono>:{" "}
              <b style={{ color: T.ink, fontWeight: 600 }}>{yes ? "yes" : "no"}</b>
            </span>
          </div>
        );
      })}
      <div style={{ padding: "6px 0 0 22px" }}>
        leaf {ev.leaves[t] + 1} of 8: <span style={{ fontFamily: MONO, color: leafColor(v), fontWeight: 600 }}>{signed(v)}</span>
      </div>
    </div>
  );
}

// ---- Panel C: the sum ----
const LEAF_MAX = Math.max(...MODEL.value.flat().map(Math.abs));

function SumPanel(props: {
  ev: Eval;
  W: number;
  H: number;
  thr: number;
  dom: readonly [number, number];
  hot: number | null;
  onHot: (t: number | null) => void;
  onOpen: (t: number) => void;
}) {
  const { ev, W, H, thr, dom, hot, onHot, onOpen } = props;
  const labelW = 26;
  const meterH = 70;
  const rows = TREES + 1;
  const rh = (H - meterH) / rows;
  // the 16 leaf values, as bars from zero
  const mid = labelW + (W - labelW) / 2;
  const half = (W - labelW) / 2 - (W < 360 ? 40 : 50);
  const bx = (v: number) => mid + (v / LEAF_MAX) * half;
  let sum = 0;
  for (const v of ev.values) sum += v;
  const bars = ev.values.map((v, t) => {
    const y = t * rh;
    return (
      <g key={t} style={{ cursor: "pointer" }} onMouseEnter={() => onHot(t)} onClick={() => onOpen(t)}>
        <rect x={0} y={y} width={W} height={rh} fill={hot === t ? alpha(T.ink, 0.05) : "transparent"} />
        <text x={labelW - 8} y={y + rh / 2 + 3.5} textAnchor="end" fontSize={9.5} fontFamily={MONO} fill={hot === t ? T.ink : T.ink3}>
          {t + 1}
        </text>
        <rect x={Math.min(mid, bx(v))} y={y + 2} width={Math.max(1, Math.abs(bx(v) - mid))} height={Math.max(2, rh - 4)} fill={leafColor(v)} fillOpacity={0.85} />
        <text
          x={bx(v) + (v >= 0 ? 4 : -4)}
          y={y + rh / 2 + 3.5}
          textAnchor={v >= 0 ? "start" : "end"}
          fontSize={9}
          fontFamily={MONO}
          fill={leafColor(v)}
        >
          {signed(v)}
        </text>
      </g>
    );
  });

  // the meter: bias + sum of the leaves = total, against the threshold
  const m0 = labelW;
  const m1 = W - 10;
  const sx = (v: number) => m0 + ((v - dom[0]) / (dom[1] - dom[0])) * (m1 - m0);
  const total = ev.total;
  const stop = total >= thr;
  const top = rows * rh + 8;
  const arrowY = top + 24;
  const axisY = top + 40;
  const ticks: number[] = [];
  for (let v = Math.ceil(dom[0]); v <= dom[1]; v += 1) ticks.push(v);
  const dir = total >= MODEL.bias ? 1 : -1;
  const totalX = Math.max(m0 + 54, Math.min(m1 - 54, sx(total)));
  return (
    <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} style={{ display: "block", overflow: "visible" }} onMouseLeave={() => onHot(null)}>
      <line x1={mid} x2={mid} y1={0} y2={TREES * rh} stroke={T.line2} strokeWidth={1} />
      {bars}
      <text x={mid} y={TREES * rh + rh / 2 + 4} textAnchor="middle" fontSize={10} fill={T.ink2}>
        16 leaves add <tspan fontFamily={MONO} fill={leafColor(sum)}>{signed(sum)}</tspan>
      </text>

      <line x1={m0} x2={m1} y1={axisY} y2={axisY} stroke={T.line2} strokeWidth={1} />
      {ticks.map((v) => (
        <g key={v}>
          <line x1={sx(v)} x2={sx(v)} y1={axisY} y2={axisY + 4} stroke={T.line2} />
          {Math.abs(sx(v) - totalX) > 62 && (
            <text x={sx(v)} y={axisY + 15} textAnchor="middle" fontSize={9.5} fontFamily={MONO} fill={T.ink3}>
              {v < 0 ? `−${-v}` : v}
            </text>
          )}
        </g>
      ))}
      <line x1={sx(thr)} x2={sx(thr)} y1={top + 2} y2={axisY + 4} stroke={T.green} strokeWidth={1.25} strokeDasharray="4 3" />
      <text x={sx(thr) + 4} y={top + 10} fontSize={10} fill={T.green}>
        stop at {thr.toFixed(3)}
      </text>
      <line x1={sx(MODEL.bias)} x2={sx(MODEL.bias)} y1={arrowY - 5} y2={axisY} stroke={T.ink3} strokeWidth={1.25} />
      <text x={sx(MODEL.bias) - 4} y={top + 10} textAnchor="end" fontSize={10} fill={T.ink3}>
        bias {f3(MODEL.bias)}
      </text>
      <line x1={sx(MODEL.bias)} x2={sx(total) - dir * 5} y1={arrowY} y2={arrowY} stroke={leafColor(sum)} strokeWidth={1.5} />
      <path
        d={`M${sx(total)} ${arrowY} L${sx(total) - dir * 6} ${arrowY - 3.5} L${sx(total) - dir * 6} ${arrowY + 3.5} Z`}
        fill={leafColor(sum)}
      />
      <line x1={sx(total)} x2={sx(total)} y1={arrowY} y2={axisY} stroke={T.ink} strokeWidth={1} />
      <circle cx={sx(total)} cy={axisY} r={4.5} fill={stop ? T.green : T.paper2} stroke={stop ? T.green : T.ink} strokeWidth={1.5} />
      <text
        x={totalX}
        y={axisY + 17}
        textAnchor="middle"
        fontSize={10.5}
        fontWeight={600}
        fill={stop ? T.green : T.ink}
      >
        {f3(total)} {stop ? "stop here" : "keep walking"}
      </text>
    </svg>
  );
}

function describe(t: number | null, ev: Eval, x: number[], checkStep: number, thr: number, L: Width): ReactNode {
  const num = (v: ReactNode) => <span style={{ fontFamily: MONO, color: T.ink }}>{v}</span>;
  if (t !== null) {
    const path = ev.paths[t];
    const parts = path.slice(0, -1).map((node, d) => {
      const q = question(t, node);
      const yes = path[d + 1] === 2 * node + 2;
      return (
        <span key={node}>
          {d > 0 && " → "}
          {q.text} {num(q.now(x))} {yes ? ">" : "≤"} {num(q.cut)}
        </span>
      );
    });
    const v = ev.values[t];
    return (
      <>
        <b style={{ color: T.ink, fontWeight: 600 }}>Tree {t + 1}:</b> {parts} → leaf{" "}
        <span style={{ fontFamily: MONO, color: leafColor(v), fontWeight: 600 }}>{signed(v)}</span>.
      </>
    );
  }
  let sum = 0;
  for (const v of ev.values) sum += v;
  const stop = ev.total >= thr;
  return (
    <>
      Check at step {num(checkStep)}: bias {num(f3(MODEL.bias))} + the 16 leaves ({num(signed(sum))}) = {num(f3(ev.total))}{" "}
      {stop ? "≥" : "<"} {num(thr.toFixed(3))}, the threshold for L = {L}:{" "}
      <b style={{ color: stop ? T.green : T.ink, fontWeight: 600 }}>{stop ? "stop the walk here" : "keep walking"}</b>.
    </>
  );
}
