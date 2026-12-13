import { useEffect, useRef, useState, type CSSProperties } from "react";
import { Figure } from "../components/Figure";
import { PlayButton, Readout, Seg, Spacer } from "../components/controls";
import { useInView, usePrefersReducedMotion, useRaf, useWidth } from "../lib/hooks";
import { rng } from "../lib/rng";
import { T, alpha, diverge } from "../lib/theme";
import { toyAdc } from "./PQFigure.dims";

const PAIRS = 32;
const K = 16;
const STEP_S = 0.075;

const { q, book, lut } = toyAdc();
const MAX = Math.max(...lut.flat().map((v) => Math.abs(v)));

// Codes for three kinds of vectors: most pairs near the query's best centroids,
// anywhere, or near its worst ones.
function makeCode(seed: number, mode: "near" | "any" | "far"): number[] {
  const r = rng(seed);
  return lut.map((row) => {
    const order = row.map((_, k) => k).sort((a, b) => row[b] - row[a]);
    const pick = Math.floor(r() * 3);
    if (mode !== "any" && r() < 0.75) return mode === "near" ? order[pick] : order[K - 1 - pick];
    return Math.floor(r() * K);
  });
}

const EXAMPLES = [
  { label: "a close vector", code: makeCode(11, "near") },
  { label: "a random vector", code: makeCode(23, "any") },
  { label: "a far vector", code: makeCode(37, "far") },
];
const OPTIONS = EXAMPLES.map((e, i) => ({ value: i, label: e.label }));

// The same score without the table: decode the code into 64 numbers and multiply.
function longWay(code: number[]): number {
  let s = 0;
  code.forEach((c, j) => {
    s += q[2 * j] * book[j][c][0] + q[2 * j + 1] * book[j][c][1];
  });
  return s;
}

const MONO: CSSProperties = { fontFamily: "var(--mono)", fontVariantNumeric: "tabular-nums" };
const SANS: CSSProperties = { fontFamily: "var(--sans)" };
const f4 = (v: number) => (v < 0 ? "−" : "") + Math.abs(v).toFixed(4);
const f3 = (v: number) => (v < 0 ? "−" : "") + Math.abs(v).toFixed(3);

export default function AdcFigure({ n }: { n: string }) {
  const [viewRef, inView] = useInView<HTMLDivElement>();
  const [boxRef, W] = useWidth<HTMLDivElement>(900);
  const reduced = usePrefersReducedMotion();
  const [ex, setEx] = useState(0);
  const [code, setCode] = useState<number[]>(EXAMPLES[0].code);
  const [cursor, setCursor] = useState(PAIRS);
  const [running, setRunning] = useState(false);
  const [hover, setHover] = useState<{ j: number; k: number } | null>(null);
  const played = useRef(false);

  useRaf(running, (dt) => setCursor((c) => Math.min(PAIRS, c + dt / STEP_S)));
  useEffect(() => {
    if (running && cursor >= PAIRS) setRunning(false);
  }, [running, cursor]);
  useEffect(() => {
    if (!inView || played.current || reduced) return;
    played.current = true;
    setCursor(0);
    setRunning(true);
  }, [inView, reduced]);

  const play = () => {
    if (running) return setRunning(false);
    if (reduced) return setCursor(PAIRS);
    if (cursor >= PAIRS) setCursor(0);
    setRunning(true);
  };
  const pickExample = (i: number) => {
    setEx(i);
    setCode(EXAMPLES[i].code);
    if (reduced) return;
    setCursor(0);
    setRunning(true);
  };
  const setCell = (j: number, k: number) => {
    setRunning(false);
    setCursor(PAIRS);
    setEx(-1);
    setCode((c) => c.map((v, i) => (i === j ? k : v)));
  };

  const labelW = W >= 560 ? 88 : 0;
  const x0 = labelW;
  const cw = (W - labelW) / PAIRS;
  const ch = Math.max(8, Math.min(13, cw * 0.52));
  const topY = 16;
  const codeY = topY + K * ch + 14;
  const codeH = 20;
  const wfY = codeY + codeH + 22;
  const wfH = 112;
  const H = wfY + wfH + 4;
  const digits = cw >= 13;

  const vals = code.map((c, j) => lut[j][c]);
  const S = [0];
  vals.forEach((v) => S.push(S[S.length - 1] + v));
  const lo = Math.min(0, ...S);
  const hi = Math.max(0, ...S);
  const pad = (hi - lo) * 0.08 || 0.01;
  const y = (v: number) => wfY + wfH - ((v - lo + pad) / (hi - lo + 2 * pad)) * wfH;

  const done = Math.min(PAIRS, Math.floor(cursor));
  const frac = cursor - done;
  const animating = cursor < PAIRS;
  const sofar = done >= PAIRS ? S[PAIRS] : S[done] + vals[done] * frac;
  const final = S[PAIRS];
  const label = (text: string, yy: number, size = 12.5, color = T.ink2) => (
    <text x={0} y={yy} fontSize={size} fill={color} style={SANS}>
      {text}
    </text>
  );

  return (
    <Figure
      n={n}
      title="The lookup table"
      hint="hover a cell, click to change the code"
      controls={
        <>
          <PlayButton playing={running} onToggle={play} label={["Score it", "Pause"]} />
          <Seg label="code of" value={ex} options={OPTIONS} onChange={pickExample} />
          <Spacer />
          <Readout>{animating ? `${done} of 32 lookups` : "32 lookups, 31 additions"}</Readout>
        </>
      }
      caption={
        <>
          The table holds the query's dot product with all 16 centroids of all 32 pairs: 512 numbers, built once per
          query from the codebook. A navigation code names one cell in every column, and its score is those 32 cells
          added up, exactly what decoding the code and multiplying it with the query would give. At L = 136 the walk
          scores about 1,440 codes this way. The query and codebook here are made up, with the real shapes.
        </>
      }
    >
      <div ref={viewRef}>
        <div ref={boxRef}>
          <svg
            width={W}
            height={H}
            style={{ display: "block", overflow: "visible" }}
            onPointerLeave={() => setHover(null)}
          >
            {[0, 8, 16, 24, 31].map((j) => (
              <text key={j} x={x0 + (j + 0.5) * cw} y={topY - 5} fontSize={10} fill={T.ink3} textAnchor="middle" style={MONO}>
                {j}
              </text>
            ))}
            {labelW > 0 && (
              <>
                {label("lookup table", topY + 10)}
                {label("pairs across,", topY + 26, 10.5, T.ink3)}
                {label("centroids 0–15", topY + 39, 10.5, T.ink3)}
                {label("down", topY + 52, 10.5, T.ink3)}
                {label("code", codeY + 14)}
                {label("running sum", wfY + 12)}
                {label("one lookup", wfY + 28, 10.5, T.ink3)}
                {label("per pair", wfY + 41, 10.5, T.ink3)}
              </>
            )}

            {running && done < PAIRS && (
              <rect
                x={x0 + done * cw}
                y={topY - 2}
                width={cw}
                height={codeY + codeH - topY + 4}
                fill={alpha(T.ink, 0.08)}
                pointerEvents="none"
              />
            )}

            {lut.map((row, j) =>
              row.map((v, k) => (
                <rect
                  key={`${j}-${k}`}
                  x={x0 + j * cw + 0.5}
                  y={topY + k * ch + 0.5}
                  width={Math.max(0, cw - 1)}
                  height={Math.max(0, ch - 1)}
                  fill={diverge(v / MAX)}
                  style={{ cursor: "pointer" }}
                  onPointerEnter={() => setHover({ j, k })}
                  onClick={() => setCell(j, k)}
                />
              )),
            )}

            {code.map((c, j) => {
              const now = running && j === done;
              const ahead = animating && j > done;
              return (
                <rect
                  key={j}
                  x={x0 + j * cw + 0.5}
                  y={topY + c * ch + 0.5}
                  width={Math.max(0, cw - 1)}
                  height={Math.max(0, ch - 1)}
                  fill="none"
                  stroke={now ? T.red : ahead ? alpha(T.ink, 0.3) : T.ink}
                  strokeWidth={now ? 2.2 : 1.5}
                  pointerEvents="none"
                />
              );
            })}
            {hover && (
              <rect
                x={x0 + hover.j * cw}
                y={topY + hover.k * ch}
                width={cw}
                height={ch}
                fill="none"
                stroke={T.ochre}
                strokeWidth={2}
                pointerEvents="none"
              />
            )}

            {code.map((c, j) => {
              const lit = !animating || j < done || (running && j === done);
              return (
                <g key={j} onPointerEnter={() => setHover({ j, k: c })}>
                  <rect
                    x={x0 + j * cw + 0.5}
                    y={codeY}
                    width={Math.max(0, cw - 1)}
                    height={codeH}
                    rx={2}
                    fill={digits ? (lit ? T.paper2 : T.paper3) : diverge(lut[j][c] / MAX)}
                    stroke={j % 2 === 1 ? T.line2 : T.line}
                  />
                  {digits && (
                    <text
                      x={x0 + (j + 0.5) * cw}
                      y={codeY + 14}
                      fontSize={Math.min(11.5, cw * 0.46)}
                      fill={lit ? T.ink : T.ink4}
                      textAnchor="middle"
                      style={MONO}
                    >
                      {c}
                    </text>
                  )}
                </g>
              );
            })}

            <line x1={x0} x2={x0 + PAIRS * cw} y1={y(0)} y2={y(0)} stroke={T.ink4} />
            <text x={x0 + PAIRS * cw} y={y(0) + (final >= 0 ? 12 : -5)} fontSize={10} fill={T.ink3} textAnchor="end" style={MONO}>
              0
            </text>
            {vals.map((v, j) => {
              if (animating && j > done) return null;
              if (j === done && !running) return null;
              const a = S[j];
              const b = j < done ? S[j + 1] : a + v * frac;
              const bx = x0 + j * cw + cw * 0.16;
              return (
                <g key={j} pointerEvents="none">
                  <rect
                    x={bx}
                    y={Math.min(y(a), y(b))}
                    width={cw * 0.68}
                    height={Math.max(1, Math.abs(y(a) - y(b)))}
                    fill={v >= 0 ? T.blue : T.red}
                    opacity={hover && hover.j === j ? 1 : 0.82}
                  />
                  {j < PAIRS - 1 && j < done && (
                    <line x1={bx + cw * 0.68} x2={bx + cw} y1={y(b)} y2={y(b)} stroke={T.ink4} />
                  )}
                </g>
              );
            })}
            {!animating && (
              <g pointerEvents="none">
                <line
                  x1={x0}
                  x2={x0 + PAIRS * cw}
                  y1={y(final)}
                  y2={y(final)}
                  stroke={T.ink3}
                  strokeDasharray="3 3"
                />
                <text
                  x={x0 + 4}
                  y={y(final) + (final >= 0 ? -5 : 13)}
                  fontSize={11.5}
                  fill={T.ink}
                  style={MONO}
                >
                  score {f4(final)}
                </text>
              </g>
            )}
          </svg>

          <div
            style={{
              ...SANS,
              display: "flex",
              flexWrap: "wrap",
              gap: "8px 28px",
              marginTop: 12,
              alignItems: "baseline",
            }}
          >
            <div>
              <div style={{ fontSize: 12, color: T.ink3 }}>score from the table</div>
              <div style={{ ...MONO, fontSize: 20, color: T.ink }}>{f4(sofar)}</div>
            </div>
            <div>
              <div style={{ fontSize: 12, color: T.ink3 }}>the long way: decode 64 numbers, multiply each with the query</div>
              <div style={{ ...MONO, fontSize: 20, color: animating ? T.ink4 : T.ink }}>
                {animating ? "…" : f4(longWay(code))}
              </div>
            </div>
          </div>

          <div style={{ ...SANS, fontSize: 13, lineHeight: 1.5, color: T.ink2, marginTop: 8, minHeight: 40 }}>
            {hover ? (
              <>
                Pair {hover.j} is dimensions {2 * hover.j} and {2 * hover.j + 1}. Centroid {hover.k} there is (
                <span style={MONO}>
                  {f3(book[hover.j][hover.k][0])}, {f3(book[hover.j][hover.k][1])}
                </span>
                ), so the cell holds{" "}
                <span style={MONO}>
                  {f3(q[2 * hover.j])} × {f3(book[hover.j][hover.k][0])} + {f3(q[2 * hover.j + 1])} ×{" "}
                  {f3(book[hover.j][hover.k][1])} = {f4(lut[hover.j][hover.k])}
                </span>
                .{" "}
                {code[hover.j] === hover.k
                  ? "This is the cell the code picks in this column."
                  : "Click it to make the code pick this centroid instead."}
              </>
            ) : (
              <>
                Blue cells add to the score, red ones subtract. The outlined cell in each column is the one the code
                names; the bars below add them up one pair at a time.
              </>
            )}
          </div>
        </div>
      </div>
    </Figure>
  );
}
