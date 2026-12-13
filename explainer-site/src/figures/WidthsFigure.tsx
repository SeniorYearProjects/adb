import { useEffect, useRef, useState, type CSSProperties } from "react";
import { Figure } from "../components/Figure";
import { Button, Spacer } from "../components/controls";
import { RESULTS, TARGETS } from "../data/real";
import { clamp, fmt } from "../lib/format";
import { useInView, usePrefersReducedMotion, useWidth } from "../lib/hooks";
import { T, alpha } from "../lib/theme";
import {
  MONO,
  MONO_HTML,
  PENALTY,
  db10,
  logTicks,
  relPos,
  scaleLinear,
  scaleLog,
  stagger,
  textW,
  useAppear,
  useTweenArray,
} from "./charts.helpers";

const X_LO = 25_000;
const X_HI = 800_000;
const Y_LO = 0.74;
const Y_HI = 1.0;

type Pick = { t: number; i: number; value: number };

// For each target: the cheapest enabled width that reaches it, or the penalty.
function assign(enabled: readonly boolean[]): Pick[] {
  return TARGETS.map((t) => {
    let best = -1;
    RESULTS.forEach((r, i) => {
      if (enabled[i] && r.recall >= t && (best < 0 || r.cost < RESULTS[best].cost)) best = i;
    });
    return { t, i: best, value: best >= 0 ? db10(RESULTS[best].cost) : PENALTY };
  });
}

const ALL_ON = RESULTS.map(() => true);
const DEFAULT = assign(ALL_ON);
const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;
const DEFAULT_SCORE = mean(DEFAULT.map((p) => p.value));

export default function WidthsFigure({ n }: { n: string }) {
  const [viewRef, inView] = useInView<HTMLDivElement>();
  const [boxRef, W] = useWidth<HTMLDivElement>(900);
  const reduced = usePrefersReducedMotion();
  const [enabled, setEnabled] = useState<boolean[]>(ALL_ON);
  const [hover, setHover] = useState<number | null>(null);
  const [auto, setAuto] = useState<number | null>(null);
  const touched = useRef(false);
  const appear = useAppear(inView, 1200, 100);

  const picks = assign(enabled);
  const score = mean(picks.map((p) => p.value));
  const [tScore] = useTweenArray([score], 500);
  const shown = hover ?? auto;

  // Walk through the seven targets once when the figure comes into view.
  useEffect(() => {
    if (!inView || reduced || touched.current) return;
    let k = -1;
    let id = 0;
    const step = () => {
      if (touched.current) return;
      k += 1;
      if (k < TARGETS.length) {
        setAuto(k);
        id = window.setTimeout(step, 750);
      } else {
        setAuto(null);
      }
    };
    id = window.setTimeout(step, 1300);
    return () => window.clearTimeout(id);
  }, [inView, reduced]);

  const userHover = (i: number | null) => {
    if (i != null && !touched.current) {
      touched.current = true;
      setAuto(null);
    }
    setHover(i);
  };

  const toggle = (i: number) => {
    touched.current = true;
    setAuto(null);
    setEnabled((e) => e.map((v, j) => (j === i ? !v : v)));
  };

  const wide = W >= 780;
  const tableW = wide ? 300 : W;
  const chartW = wide ? W - tableW - 26 : W;
  const H = wide ? 392 : 330;
  const m = { l: 44, r: 14, t: 34, b: 40 };
  const x = scaleLog(X_LO, X_HI, m.l, chartW - m.r);
  const y = scaleLinear(Y_LO, Y_HI, H - m.b, m.t);
  const xTicks = logTicks(X_LO, X_HI, [1, 2, 3, 5]);
  const dbTicks = Array.from({ length: 16 }, (_, i) => 44 + i).filter((d) => {
    const c = Math.pow(10, d / 10);
    return c >= X_LO && c <= X_HI;
  });

  const pts = RESULTS.map((r) => ({ ...r, px: x(r.cost), py: y(r.recall) }));
  const on = pts.filter((_, i) => enabled[i]);
  const linePath = on.map((p, i) => `${i ? "L" : "M"}${p.px},${p.py}`).join("");
  const allPath = pts.map((p, i) => `${i ? "L" : "M"}${p.px},${p.py}`).join("");

  const pick = shown != null ? picks[shown] : null;
  const chosen = pick && pick.i >= 0 ? pts[pick.i] : null;
  const lineOp = clamp((appear - 0.3) / 0.7, 0, 1);

  const cell: CSSProperties = { padding: "3px 6px", ...MONO_HTML, fontSize: 12.5, textAlign: "right" };
  const head: CSSProperties = { padding: "0 6px 5px", fontFamily: "var(--sans)", fontSize: 11.5, color: T.ink3, textAlign: "right", fontWeight: 400 };

  return (
    <Figure
      n={n}
      title="Seven widths, seven targets"
      hint="hover a target · switch widths off"
      controls={
        <>
          <span className="slider">
            <span>widths submitted</span>
          </span>
          {RESULTS.map((r, i) => (
            <button
              key={r.L}
              type="button"
              className="btn"
              aria-pressed={enabled[i]}
              onClick={() => toggle(i)}
              style={{
                padding: "4px 9px",
                fontFamily: "var(--mono)",
                fontSize: 12,
                fontVariantNumeric: "tabular-nums",
                color: enabled[i] ? T.ink : T.ink4,
                textDecoration: enabled[i] ? "none" : "line-through",
                borderStyle: enabled[i] ? "solid" : "dashed",
                background: enabled[i] ? T.paper2 : "transparent",
              }}
            >
              <span
                aria-hidden
                style={{
                  width: 7,
                  height: 7,
                  borderRadius: "50%",
                  background: enabled[i] ? T.blue : "transparent",
                  border: `1px solid ${enabled[i] ? T.blue : T.ink4}`,
                }}
              />
              {fmt(r.L)}
            </button>
          ))}
          <Spacer />
          <Button onClick={() => setEnabled(ALL_ON)} disabled={enabled.every(Boolean)}>
            All on
          </Button>
        </>
      }
      caption={
        <>
          Each dot is one width on q1234; the bar under it runs from its worst to its mean recall over 60 query sets.
          Hover a target to see which width serves it, and switch widths off to see the score change. 22,000 is
          insurance: on q1234 it never serves a target, but on a set where 9,000 falls short of 0.99 it is what keeps the
          98.52 penalty away.
        </>
      }
    >
      <div ref={viewRef}>
        <div ref={boxRef} style={{ display: "flex", flexDirection: wide ? "row" : "column", gap: wide ? 26 : 14 }}>
          <svg
            width={chartW}
            height={H}
            style={{ display: "block", flex: "none", overflow: "visible" }}
            onPointerMove={(e) => {
              const p = relPos(e, e.currentTarget);
              let best: number | null = null;
              let bd = 8;
              TARGETS.forEach((t, i) => {
                const d = Math.abs(y(t) - p.y);
                if (d < bd && p.x >= 0 && p.x <= chartW) {
                  bd = d;
                  best = i;
                }
              });
              userHover(best);
            }}
            onPointerLeave={() => setHover(null)}
          >
            {/* top axis: what the score counts */}
            {dbTicks.map((d) => {
              const tx = Math.round(x(Math.pow(10, d / 10))) + 0.5;
              const major = d % 5 === 0;
              return (
                <g key={d}>
                  <line x1={tx} x2={tx} y1={m.t - (major ? 5 : 3)} y2={m.t} stroke={major ? T.ink4 : T.line2} />
                  {major && (
                    <text x={tx} y={m.t - 9} fontSize={10.5} fill={T.ink3} textAnchor="middle" style={MONO}>
                      {d}
                    </text>
                  )}
                </g>
              );
            })}
            <line x1={m.l} x2={chartW - m.r} y1={m.t + 0.5} y2={m.t + 0.5} stroke={T.line} />
            <text x={chartW - m.r} y={m.t - 9} fontSize={11} fill={T.ink3} textAnchor="end">
              10·log10(cost)
            </text>

            {/* bottom axis: cost */}
            {xTicks.map((t) => {
              const tx = Math.round(x(t.v)) + 0.5;
              return (
                <g key={t.v}>
                  {t.label && <line x1={tx} x2={tx} y1={m.t} y2={H - m.b} stroke={T.line} strokeOpacity={0.6} />}
                  <line x1={tx} x2={tx} y1={H - m.b} y2={H - m.b + (t.label ? 5 : 3)} stroke={t.label ? T.ink4 : T.line2} />
                  {t.label && (
                    <text x={tx} y={H - m.b + 17} fontSize={10.5} fill={T.ink3} textAnchor="middle" style={MONO}>
                      {t.label}
                    </text>
                  )}
                </g>
              );
            })}
            <line x1={m.l} x2={chartW - m.r} y1={H - m.b + 0.5} y2={H - m.b + 0.5} stroke={T.ink4} />
            <text x={chartW - m.r} y={H - 4} fontSize={11} fill={T.ink3} textAnchor="end">
              cost per query on q1234 (log scale)
            </text>
            <text x={m.l - 40} y={10} fontSize={11} fill={T.ink3}>
              recall@10
            </text>

            {/* the seven targets */}
            {TARGETS.map((t, i) => {
              const ty = Math.round(y(t)) + 0.5;
              const active = shown === i;
              const miss = picks[i].i < 0;
              return (
                <g key={t}>
                  <line
                    x1={m.l}
                    x2={chartW - m.r}
                    y1={ty}
                    y2={ty}
                    stroke={miss ? T.red : active ? T.ink2 : T.ink4}
                    strokeDasharray={active || miss ? undefined : "3 3"}
                    strokeWidth={active ? 1.25 : 1}
                    opacity={miss && !active ? 0.6 : 1}
                  />
                  <text
                    x={m.l - 7}
                    y={ty + 3.5}
                    fontSize={10.5}
                    fill={miss ? T.red : active ? T.ink : T.ink3}
                    fontWeight={active ? 600 : 400}
                    textAnchor="end"
                    style={MONO}
                  >
                    {t.toFixed(2)}
                  </text>
                  {miss && (
                    <text x={chartW - m.r - 4} y={ty - 4} fontSize={11} fill={T.red} textAnchor="end">
                      no width reaches {t.toFixed(2)}: {PENALTY.toFixed(2)}
                    </text>
                  )}
                </g>
              );
            })}

            {/* the trade-off curve */}
            <path d={allPath} fill="none" stroke={T.ink4} strokeDasharray="2 3" opacity={lineOp} />
            <path d={linePath} fill="none" stroke={T.blue} strokeWidth={1.5} opacity={lineOp} />

            {pts.map((p, i) => {
              const g = stagger(appear, i, pts.length, 0.5);
              const en = enabled[i];
              const below = pick != null && p.recall < pick.t;
              const yMin = y(p.minRecall);
              const yMean = y(p.meanRecall);
              const faded = (pick != null && below) || !en;
              return (
                <g key={p.L} opacity={g * (faded ? 0.4 : 1)}>
                  <line x1={p.px} x2={p.px} y1={yMean} y2={yMin} stroke={alpha(en ? T.blue : T.ink3, 0.55)} strokeWidth={2} />
                  <line x1={p.px - 3} x2={p.px + 3} y1={yMin} y2={yMin} stroke={alpha(en ? T.blue : T.ink3, 0.55)} />
                  <line x1={p.px - 3} x2={p.px + 3} y1={yMean} y2={yMean} stroke={alpha(en ? T.blue : T.ink3, 0.55)} />
                  <circle
                    cx={p.px}
                    cy={p.py}
                    r={4.5}
                    fill={en ? T.blue : T.paper2}
                    stroke={en ? T.paper2 : T.ink4}
                    strokeWidth={1.5}
                  />
                  <text x={p.px + 8} y={p.py + 13} fontSize={11} fill={en ? T.ink2 : T.ink4} style={MONO}>
                    {fmt(p.L)}
                  </text>
                  {i === 0 && (
                    <text x={p.px + 8} y={yMin + 4} fontSize={10.5} fill={T.ink3}>
                      worst of 60 sets
                    </text>
                  )}
                </g>
              );
            })}

            {/* the width that serves the shown target */}
            {chosen && pick && (
              <g pointerEvents="none">
                <line x1={chosen.px} x2={chosen.px} y1={chosen.py + 8} y2={H - m.b} stroke={T.red} strokeDasharray="3 2" />
                <line x1={chosen.px} x2={chosen.px} y1={m.t} y2={chosen.py - 8} stroke={T.red} strokeDasharray="1 3" />
                <circle cx={chosen.px} cy={chosen.py} r={8} fill="none" stroke={T.red} strokeWidth={1.5} />
                {(() => {
                  const label = `${fmt(chosen.cost)} · ${pick.value.toFixed(2)}`;
                  const lw = textW(label, 11.5, true) + 10;
                  const lx = clamp(chosen.px - lw / 2, m.l, chartW - m.r - lw);
                  return (
                    <>
                      <rect x={lx} y={H - m.b - 22} width={lw} height={17} fill={T.paper2} />
                      <text x={lx + lw / 2} y={H - m.b - 9.5} fontSize={11.5} fill={T.red} textAnchor="middle" style={MONO}>
                        {label}
                      </text>
                    </>
                  );
                })()}
              </g>
            )}
          </svg>

          <div style={{ width: tableW, flex: "none", fontFamily: "var(--sans)" }}>
            <table style={{ width: "100%", borderCollapse: "collapse" }} onPointerLeave={() => setHover(null)}>
              <thead>
                <tr style={{ borderBottom: `1px solid ${T.line2}` }}>
                  <th style={{ ...head, textAlign: "left" }}>target</th>
                  <th style={head}>width</th>
                  <th style={head}>cost</th>
                  <th style={head}>10·log10</th>
                </tr>
              </thead>
              <tbody>
                {picks.map((p, i) => {
                  const changed = p.i !== DEFAULT[i].i;
                  const miss = p.i < 0;
                  const active = shown === i;
                  const color = miss ? T.red : changed ? T.ochre : T.ink;
                  return (
                    <tr
                      key={p.t}
                      onPointerEnter={() => userHover(i)}
                      style={{
                        background: active ? T.paper3 : "transparent",
                        borderBottom: `1px solid ${T.line}`,
                        transition: "background 0.15s",
                      }}
                    >
                      <td style={{ ...cell, textAlign: "left", color: T.ink2 }}>{p.t.toFixed(2)}</td>
                      <td style={{ ...cell, color }}>{miss ? "none" : fmt(RESULTS[p.i].L)}</td>
                      <td style={{ ...cell, color: miss ? T.red : T.ink2 }}>{miss ? "brute force" : fmt(RESULTS[p.i].cost)}</td>
                      <td style={{ ...cell, color }}>{p.value.toFixed(2)}</td>
                    </tr>
                  );
                })}
              </tbody>
              <tfoot>
                <tr>
                  <td colSpan={3} style={{ ...cell, textAlign: "left", fontFamily: "var(--sans)", fontSize: 13, color: T.ink2, paddingTop: 9 }}>
                    score, the mean of the seven
                  </td>
                  <td style={{ ...cell, fontSize: 17, color: T.ink, paddingTop: 7 }}>{tScore.toFixed(2)}</td>
                </tr>
                <tr>
                  <td colSpan={4} style={{ ...cell, fontFamily: "var(--sans)", fontSize: 12, color: T.ink3, textAlign: "right", paddingTop: 0 }}>
                    {Math.abs(score - DEFAULT_SCORE) < 0.005 ? (
                      <>lower is better · brute force is {PENALTY.toFixed(2)}</>
                    ) : (
                      <span style={{ color: score > DEFAULT_SCORE ? T.red : T.green }}>
                        {score > DEFAULT_SCORE ? "+" : "−"}
                        {Math.abs(score - DEFAULT_SCORE).toFixed(2)} against {DEFAULT_SCORE.toFixed(2)} with all seven
                      </span>
                    )}
                  </td>
                </tr>
              </tfoot>
            </table>
          </div>
        </div>
      </div>
    </Figure>
  );
}
