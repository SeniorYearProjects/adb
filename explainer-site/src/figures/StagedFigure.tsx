import { motion } from "motion/react";
import { useEffect, useRef, useState, type ReactNode } from "react";
import { Figure } from "../components/Figure";
import { PlayButton, Readout, ResetButton, Slider, Spacer, StepButton, Toggle } from "../components/controls";
import { WALK_STATS } from "../data/real";
import { fmt } from "../lib/format";
import { useInView, useInterval, usePrefersReducedMotion, useWidth } from "../lib/hooks";
import { T, alpha } from "../lib/theme";
import {
  AXIS,
  BAR_DEFAULT,
  BAR_MAX,
  BAR_MIN,
  PARENT_Z,
  RESIDUAL_SHARE,
  STEPS,
  bytesAfter,
  contrib,
  kids,
  parent,
  parentRest,
  parentScore,
  rank,
  restMean,
  restSd,
  rowState,
  spread,
  testAt,
  type Mode,
  type RowState,
} from "./StagedFigure.data";

const MONO = "var(--mono)";
const EASE = [0.22, 0.8, 0.24, 1] as const;
const MOVE = { duration: 0.45, ease: EASE };
const f3 = (v: number) => (v < 0 ? "−" : "") + Math.abs(v).toFixed(3);
const signed = (v: number) => (v < 0 ? "−" : "+") + Math.abs(v).toFixed(3);

type Hover = { row: number; col?: number } | null;

export default function StagedFigure({ n }: { n: string }) {
  const [wrapRef, W] = useWidth<HTMLDivElement>(900);
  const [viewRef, inView] = useInView<HTMLDivElement>({ margin: "0px 0px -20% 0px" });
  const reduced = usePrefersReducedMotion();
  const [mode, setMode] = useState<Mode>("plain");
  const [bar, setBar] = useState(BAR_DEFAULT);
  const [t, setT] = useState(STEPS.plain);
  const [playing, setPlaying] = useState(false);
  const [hover, setHover] = useState<Hover>(null);
  const started = useRef(false);
  const last = STEPS[mode];

  useEffect(() => {
    if (!inView || started.current) return;
    started.current = true;
    if (!reduced) {
      setT(0);
      setPlaying(true);
    }
  }, [inView, reduced]);

  useInterval(playing, mode === "plain" ? 850 : 560, () => {
    if (t >= last) {
      setPlaying(false);
      return;
    }
    setT(t + 1);
    if (t + 1 >= last) setPlaying(false);
  });

  const states = kids.map((kid) => rowState(kid, mode, bar, t));
  const used = states.reduce((s, st) => s + st.read, 0);
  const prevK = bytesAfter(mode, t - 1);
  const curK = bytesAfter(mode, t);

  // ---- layout ----
  const narrow = W < 620;
  const labelW = narrow ? 42 : 54;
  const gap = 2;
  const cell = narrow
    ? Math.max(8, Math.min(13, Math.floor((W - labelW - 15 * gap - 96) / 16)))
    : Math.max(9, Math.min(14, Math.floor((W * 0.25 - 15 * gap) / 16)));
  const cellsW = 16 * cell + 15 * gap;
  const statusW = narrow ? 0 : W >= 900 ? 182 : 140;
  const axisX0 = narrow ? labelW : labelW + cellsW + 28;
  const axisX1 = W - statusW - (narrow ? 10 : 16);
  const headH = 52;
  const rowH = narrow ? 40 : 28;
  const parentTop = headH + 4;
  const kidsTop = parentTop + rowH + 18;
  const axisY = kidsTop + 10 * rowH + 6;
  const H = axisY + 26;
  const sx = (s: number) => axisX0 + ((s - AXIS[0]) / (AXIS[1] - AXIS[0])) * (axisX1 - axisX0);
  const cellX = (j: number) => labelW + j * (cell + gap);
  const geom = (top: number) =>
    narrow
      ? { cellY: top + 4, axisLine: top + 4 + cell + 13, labelY: top + 4 + cell / 2 }
      : { cellY: top + (rowH - cell) / 2, axisLine: top + rowH / 2, labelY: top + rowH / 2 };

  const ticks: number[] = [];
  for (let v = Math.ceil(AXIS[0] * 10) / 10; v <= AXIS[1] + 1e-9; v += 0.1) ticks.push(Math.round(v * 10) / 10);

  // ---- controls ----
  const play = () => {
    if (playing) {
      setPlaying(false);
      return;
    }
    if (t >= last) setT(0);
    setPlaying(true);
  };
  const step = () => {
    setPlaying(false);
    setT(Math.min(last, t + 1));
  };
  const reset = () => {
    setPlaying(false);
    setT(0);
  };
  const switchMode = (on: boolean) => {
    setMode(on ? "parent" : "plain");
    setT(0);
    setPlaying(!reduced);
  };

  const info = describe(mode, t, bar, states, hover);
  const real = WALK_STATS[136];
  const short = cell < 12;
  const groups =
    mode === "plain"
      ? [
          { from: 0, to: 3, label: short ? "first 4" : "4 at once" },
          { from: 4, to: 11, label: short ? "then 1 by 1" : "then one at a time" },
          { from: 12, to: 15, label: "rest" },
        ]
      : [
          { from: 0, to: 14, label: short ? "1 by 1, tested after each" : "one at a time, tested after each" },
          { from: 15, to: 15, label: "last" },
        ];

  return (
    <Figure
      n={n}
      title="Reading a code a few bytes at a time"
      hint="hover a row or a byte for its numbers"
      caption={
        <>
          Ten new neighbours of one opened vector, scored against a toy 16-byte lookup table. Each row's whisker runs from
          the score of the bytes read so far to the most the unread bytes could plausibly add (their mean plus{" "}
          <i>z</i> standard deviations, a statistical bound, not a guarantee). When that end falls below the bar, the
          neighbour is dropped. Press <b>Step</b>, move the bar, then switch on the parent's code. Every byte read counts in
          both bytes_read and dist_bytes.
        </>
      }
      controls={
        <>
          <StepButton onClick={step} disabled={t >= last} />
          <PlayButton playing={playing} onToggle={play} />
          <ResetButton onClick={reset} />
          <Slider label="bar" value={bar} min={BAR_MIN} max={BAR_MAX} step={0.005} onChange={setBar} format={(v) => v.toFixed(3)} />
          <Toggle on={mode === "parent"} onChange={switchMode}>
            Use the parent's code
          </Toggle>
          <Spacer />
          <Readout>
            read <b>{used}</b> of 16 × 10 = 160 B · <b>{(used / 10).toFixed(1)}</b> B per neighbour
          </Readout>
        </>
      }
    >
      <div ref={viewRef}>
        <div ref={wrapRef} style={{ position: "relative" }} onMouseLeave={() => setHover(null)}>
          <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} style={{ display: "block", overflow: "visible" }}>
            {/* header: the rank order of the code bytes */}
            {groups.map((g) => {
              const x0 = cellX(g.from);
              const x1 = cellX(g.to) + cell;
              return (
                <g key={g.label}>
                  <path d={`M${x0} 13 V9 H${x1} V13`} fill="none" stroke={T.line2} strokeWidth={1} />
                  {x1 - x0 > 24 && (
                    <text x={(x0 + x1) / 2} y={5} textAnchor="middle" fontSize={10.5} fill={T.ink3}>
                      {g.label}
                    </text>
                  )}
                </g>
              );
            })}
            {rank.map((b, j) => {
              const h = (spread[b] / spread[rank[0]]) * 18;
              const fresh = j >= prevK && j < curK && t > 0;
              return (
                <g key={b}>
                  <rect x={cellX(j)} y={36 - h} width={cell} height={h} fill={alpha(T.teal, fresh ? 0.75 : 0.32)} />
                  <text
                    x={cellX(j) + cell / 2}
                    y={48}
                    textAnchor="middle"
                    fontSize={cell >= 12 ? 9.5 : cell >= 10 ? 8.5 : 7.5}
                    fontFamily={MONO}
                    fill={fresh ? T.teal : T.ink3}
                    fontWeight={fresh ? 600 : 400}
                  >
                    {b}
                  </text>
                </g>
              );
            })}
            {!narrow && (
              <>
                <text x={labelW - 8} y={30} textAnchor="end" fontSize={10.5} fill={T.ink3}>
                  spread
                </text>
                <text x={labelW - 8} y={48} textAnchor="end" fontSize={10.5} fill={T.ink3}>
                  byte
                </text>
                <text x={axisX0} y={20} fontSize={11} fill={T.ink3} letterSpacing="0.08em">
                  SCORE
                </text>
                <text x={axisX0} y={36} fontSize={11.5} fill={T.ink2}>
                  {stepTitle(mode, t)}
                </text>
                <g transform={`translate(${axisX1 + 14} 0)`} fontSize={10.5} fill={T.ink3}>
                  <circle cx={4} cy={17} r={3.5} fill={T.teal} />
                  <text x={14} y={20.5}>
                    {statusW >= 170 ? "score of the bytes read" : "bytes read"}
                  </text>
                  <line x1={0} x2={10} y1={33} y2={33} stroke={T.ochre} strokeWidth={1.5} />
                  <line x1={10} x2={10} y1={28} y2={38} stroke={T.ochre} strokeWidth={1.5} />
                  <text x={14} y={36.5}>
                    {statusW >= 170 ? "+ most the rest could add" : "+ rest, at most"}
                  </text>
                </g>
              </>
            )}

            {/* the parent: opened, its whole code known */}
            <ParentRow
              top={parentTop}
              geom={geom(parentTop)}
              labelW={labelW}
              cell={cell}
              cellX={cellX}
              sx={sx}
              axisX0={axisX0}
              axisX1={axisX1}
              active={mode === "parent"}
              narrow={narrow}
              onHover={(col) => setHover({ row: -1, col })}
            />

            {/* the bar: worst score in the candidate list */}
            <line x1={sx(bar)} x2={sx(bar)} y1={kidsTop - 4} y2={axisY} stroke={T.red} strokeWidth={1.25} />
            <text
              x={sx(bar) + (sx(bar) > axisX1 - 60 ? -5 : 5)}
              y={kidsTop - 6}
              textAnchor={sx(bar) > axisX1 - 60 ? "end" : "start"}
              fontSize={10.5}
              fontFamily={MONO}
              fill={T.red}
            >
              bar {bar.toFixed(3)}
            </text>

            {kids.map((kid, i) => (
              <KidRow
                key={i}
                i={i}
                top={kidsTop + i * rowH}
                rowH={rowH}
                W={W}
                geom={geom(kidsTop + i * rowH)}
                st={states[i]}
                kidScore={kid.score}
                bar={bar}
                mode={mode}
                labelW={labelW}
                cell={cell}
                cellX={cellX}
                sx={sx}
                axisX0={axisX0}
                axisX1={axisX1}
                statusW={statusW}
                hovered={hover?.row === i}
                onHover={(col) => setHover({ row: i, col })}
              />
            ))}

            {/* score axis */}
            <line x1={axisX0} x2={axisX1} y1={axisY} y2={axisY} stroke={T.line2} />
            {ticks.map((v) => (
              <g key={v}>
                <line x1={sx(v)} x2={sx(v)} y1={axisY} y2={axisY + 4} stroke={T.line2} />
                <text x={sx(v)} y={axisY + 16} textAnchor="middle" fontSize={10} fontFamily={MONO} fill={T.ink3}>
                  {v.toFixed(1)}
                </text>
              </g>
            ))}
          </svg>
        </div>
        <div style={{ minHeight: 42, marginTop: 6, fontFamily: "var(--sans)", fontSize: 13, lineHeight: 1.5, color: T.ink2 }}>
          {narrow && <div style={{ color: T.ink, fontWeight: 500 }}>{stepTitle(mode, t)}</div>}
          {info}
        </div>
        <div style={{ marginTop: 6, fontFamily: "var(--sans)", fontSize: 12, color: T.ink3, fontVariantNumeric: "tabular-nums" }}>
          Real index, L = 136, per query: <span style={{ fontFamily: MONO, color: T.ink2 }}>{fmt(real.scored, 1)}</span> neighbours
          scored, <span style={{ fontFamily: MONO, color: T.ink2 }}>{fmt(real.whole, 1)}</span> read whole,{" "}
          <span style={{ fontFamily: MONO, color: T.ink2 }}>{real.codeBytesPerScored.toFixed(2)}</span> code bytes per scored
          neighbour on average (16 if every code were read whole).
        </div>
      </div>
    </Figure>
  );
}

function stepTitle(mode: Mode, t: number) {
  const last = STEPS[mode];
  if (t <= 0) return `Step 0 of ${last}: nothing read yet`;
  if (t >= last) return `Step ${last} of ${last}: survivors read the rest`;
  const test = testAt(mode, t)!;
  return mode === "plain"
    ? `Step ${t} of ${last}: ${test.k} bytes read, z = ${test.z}`
    : `Step ${t} of ${last}: ${test.k} byte${test.k > 1 ? "s" : ""} read, bound from the parent`;
}

function describe(mode: Mode, t: number, bar: number, states: RowState[], hover: Hover): ReactNode {
  const num = (v: ReactNode) => <span style={{ fontFamily: MONO, color: T.ink }}>{v}</span>;
  if (hover && hover.col !== undefined) {
    const b = rank[hover.col];
    if (hover.row < 0) {
      const x = parent[b];
      return (
        <>
          Parent, byte {num(b)} (rank {hover.col + 1}) holds {num(x)}: adds{" "}
          <span style={{ fontFamily: MONO, color: T.ink }}>{signed(contrib[b][x])}</span> to its score of {f3(parentScore)}. Over
          its 256 values this byte averages {signed(contribMean(b))} and spreads ±{spread[b].toFixed(3)}.
        </>
      );
    }
    const st = states[hover.row];
    const x = kids[hover.row].code[b];
    const read = hover.col < st.read;
    return (
      <>
        Neighbour {hover.row + 1}, byte {num(b)} (rank {hover.col + 1}):{" "}
        {read ? (
          <>
            holds {num(x)}, adds <span style={{ fontFamily: MONO, color: T.ink }}>{signed(contrib[b][x])}</span>.
          </>
        ) : (
          <>not read{st.status === "dropped" ? ", and never will be" : " yet"}.</>
        )}{" "}
        Over its 256 values this byte averages {signed(contribMean(b))} and spreads ±{spread[b].toFixed(3)}.
      </>
    );
  }
  if (hover && hover.row >= 0) {
    const i = hover.row;
    const st = states[i];
    const kid = kids[i];
    const who = `Neighbour ${i + 1}`;
    if (st.status === "idle") return <>{who}: nothing read yet. Its whole code would score {f3(kid.score)}.</>;
    if (st.status === "whole")
      return (
        <>
          {who}: survived every test and read all 16 bytes. Exact score {num(f3(kid.score))},{" "}
          {kid.score >= bar ? "above the bar: it enters the candidate list." : "below the bar after all: it is not inserted."}
        </>
      );
    const test = st.test!;
    const unread = 16 - test.k;
    const rest =
      mode === "plain" ? (
        <>
          mean {signed(restMean[test.k])} + {test.z} × sd {restSd[test.k].toFixed(3)} = {signed(test.lift)}
        </>
      ) : (
        <>
          parent's score on them {signed(parentRest[test.k])} + {PARENT_Z} × {RESIDUAL_SHARE} × sd {restSd[test.k].toFixed(3)} ={" "}
          {signed(test.lift)}
        </>
      );
    const verdict = st.status === "dropped" ? <b style={{ color: T.ink }}>dropped</b> : "keep reading";
    const truth = st.status === "dropped" ? `Its whole code would have scored ${f3(kid.score)}; that is never computed.` : "";
    return (
      <>
        {who}, after {test.k} byte{test.k > 1 ? "s" : ""}: partial {num(f3(st.part))}; the {unread} unread bytes add at most about{" "}
        {rest}; total at most {num(f3(st.opt!))} {st.opt! < bar ? "<" : "≥"} bar {bar.toFixed(3)}: {verdict}. {truth}
      </>
    );
  }
  const last = STEPS[mode];
  const alive = states.filter((s) => s.status === "alive" || s.status === "whole").length;
  if (t <= 0)
    return mode === "plain" ? (
      <>
        The bytes are ranked by how much they vary for this query, most decisive first. A neighbour has to beat the bar, the
        worst score in the candidate list, to get in.
      </>
    ) : (
      <>
        The parent's whole code is already known, and its neighbours' codes are close to it. So the bound on the bytes not read
        yet is the parent's score on those bytes plus {PARENT_Z} × {RESIDUAL_SHARE} × their spread: a much shorter whisker,
        tested after every byte.
      </>
    );
  if (t >= last) {
    const inList = states.filter((s) => s.status === "whole" && s.part >= bar).length;
    const enters = inList === 1 ? "1 beats the bar and enters the list" : `${inList} beat the bar and enter the list`;
    return (
      <>
        {alive} of 10 survived every test and read all 16 bytes; {enters}. The other {10 - alive} were dropped early, after
        reading only part of their code.
      </>
    );
  }
  const test = testAt(mode, t)!;
  return mode === "plain" ? (
    <>
      Drop a neighbour when partial + mean(unread) + {test.z} × sd(unread) &lt; bar. For the {16 - test.k} unread bytes that is
      partial + {f3(test.lift)}. {alive} of 10 still alive.
    </>
  ) : (
    <>
      Drop a child when partial + (parent's score on the {16 - test.k} unread bytes) + {PARENT_Z} × {RESIDUAL_SHARE} × sd &lt; bar,
      here partial + {f3(test.lift)}. {alive} of 10 still alive.
    </>
  );
}

function contribMean(b: number) {
  let s = 0;
  for (const v of contrib[b]) s += v;
  return s / 256;
}

type Geom = { cellY: number; axisLine: number; labelY: number };

function ParentRow(props: {
  top: number;
  geom: Geom;
  labelW: number;
  cell: number;
  cellX: (j: number) => number;
  sx: (s: number) => number;
  axisX0: number;
  axisX1: number;
  active: boolean;
  narrow: boolean;
  onHover: (col: number) => void;
}) {
  const { geom, labelW, cell, cellX, sx, axisX0, axisX1, active, narrow, onHover } = props;
  const op = active ? 1 : 0.45;
  const px = sx(parentScore);
  const label = `${active ? "code known" : "opened"} · ${parentScore.toFixed(3)}`;
  const left = px + 7 + label.length * 6.4 > axisX1 + (narrow ? 8 : 150);
  return (
    <g style={{ opacity: op, transition: "opacity 400ms" }}>
      <text x={labelW - (narrow ? 5 : 8)} y={geom.labelY + 4} textAnchor="end" fontSize={narrow ? 10 : 11} fill={T.blue}>
        parent
      </text>
      {rank.map((b, j) => (
        <rect
          key={b}
          x={cellX(j)}
          y={geom.cellY}
          width={cell}
          height={cell}
          fill={alpha(T.blue, 0.78)}
          onMouseEnter={() => onHover(j)}
        />
      ))}
      <line x1={axisX0} x2={axisX1} y1={geom.axisLine} y2={geom.axisLine} stroke={T.line} strokeWidth={0.75} />
      <circle cx={px} cy={geom.axisLine} r={3.5} fill={T.blue} />
      <text
        x={left ? px - 7 : px + 7}
        y={geom.axisLine + 4}
        textAnchor={left ? "end" : "start"}
        fontSize={10.5}
        fontFamily={MONO}
        fill={T.blue}
      >
        {label}
      </text>
    </g>
  );
}

function KidRow(props: {
  i: number;
  top: number;
  rowH: number;
  W: number;
  geom: Geom;
  st: RowState;
  kidScore: number;
  bar: number;
  mode: Mode;
  labelW: number;
  cell: number;
  cellX: (j: number) => number;
  sx: (s: number) => number;
  axisX0: number;
  axisX1: number;
  statusW: number;
  hovered: boolean;
  onHover: (col?: number) => void;
}) {
  const { i, top, rowH, W, geom, st, kidScore, bar, mode, labelW, cell, cellX, sx, axisX0, axisX1, statusW, hovered, onHover } = props;
  const dropped = st.status === "dropped";
  const whole = st.status === "whole";
  const inList = whole && kidScore >= bar;
  const y = geom.axisLine;
  const clampX = (v: number) => Math.max(axisX0 - 6, Math.min(axisX1 + 6, sx(v)));
  const dotX = whole ? sx(kidScore) : sx(st.part);
  const optX = st.opt === null ? dotX : clampX(st.opt);
  const ink = dropped ? T.ink4 : T.ochre;
  const dotFill = dropped ? T.ink4 : whole ? (inList ? T.green : T.ink2) : T.teal;
  const showMarks = st.status !== "idle";

  const wideStatus = statusW >= 170;
  let status = "";
  let statusColor: string = T.ink3;
  const nBytes = `${st.read} byte${st.read === 1 ? "" : "s"}`;
  if (st.status === "alive") status = statusW ? `${nBytes} read` : `${st.read} B`;
  if (dropped) status = wideStatus ? `dropped after ${nBytes}` : `dropped at ${st.read} B`;
  if (whole) {
    status = wideStatus ? `16 bytes, ${inList ? "enters the list" : "below the bar"}` : `16 B · ${inList ? "in list" : "below bar"}`;
    statusColor = inList ? T.green : T.ink2;
  }
  const barX = sx(bar);
  const scoreRight = dotX + 46 < axisX1 + (statusW ? 10 : 0) && !(dotX < barX && dotX + 48 > barX);

  return (
    <g>
      <rect
        x={0}
        y={top}
        width={W}
        height={rowH}
        fill={hovered ? alpha(T.ink, 0.035) : "transparent"}
        onMouseEnter={() => onHover(undefined)}
      />
      <text
        x={labelW - 8}
        y={geom.labelY + 4}
        textAnchor="end"
        fontSize={11}
        fontFamily={MONO}
        fill={dropped ? T.ink4 : T.ink2}
        pointerEvents="none"
      >
        {i + 1}
      </text>
      {rank.map((b, j) => {
        const read = j < st.read;
        let fill = "transparent";
        let stroke: string = T.line2;
        if (read) {
          fill = dropped ? alpha(T.ink4, 0.7) : T.teal;
          stroke = "transparent";
        } else if (mode === "parent" && !dropped && st.status !== "whole") {
          fill = alpha(T.blue, 0.1);
          stroke = alpha(T.blue, 0.3);
        } else if (dropped) {
          stroke = T.line;
        }
        return (
          <rect
            key={b}
            x={cellX(j) + 0.5}
            y={geom.cellY + 0.5}
            width={cell - 1}
            height={cell - 1}
            style={{ fill, stroke, strokeWidth: 1, transition: "fill 300ms, stroke 300ms" }}
            onMouseEnter={() => onHover(j)}
          />
        );
      })}
      <g pointerEvents="none">
        <line x1={axisX0} x2={axisX1} y1={y} y2={y} stroke={T.line} strokeWidth={0.75} />
        {showMarks && !whole && (
          <>
            <motion.line
              initial={false}
              animate={{ x1: dotX, x2: optX, stroke: ink }}
              transition={MOVE}
              y1={y}
              y2={y}
              strokeWidth={1.5}
            />
            <motion.line
              initial={false}
              animate={{ x1: optX, x2: optX, stroke: ink }}
              transition={MOVE}
              y1={y - 5}
              y2={y + 5}
              strokeWidth={1.5}
            />
          </>
        )}
        {showMarks && (
          <motion.circle initial={false} animate={{ cx: dotX, fill: dotFill }} transition={MOVE} cy={y} r={whole ? 4 : 3.5} />
        )}
        {whole && (
          <text
            x={scoreRight ? dotX + 8 : dotX - 8}
            y={y + 3.5}
            textAnchor={scoreRight ? "start" : "end"}
            fontSize={10.5}
            fontFamily={MONO}
            fill={inList ? T.green : T.ink2}
          >
            {kidScore.toFixed(3)}
          </text>
        )}
        {showMarks && statusW > 0 && (
          <text x={axisX1 + 14} y={y + 4} fontSize={11} fill={statusColor}>
            {status}
          </text>
        )}
        {showMarks && statusW === 0 && (
          <text x={W - 4} y={geom.labelY + 4} textAnchor="end" fontSize={10} fill={statusColor}>
            {status}
          </text>
        )}
      </g>
    </g>
  );
}
