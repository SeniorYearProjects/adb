import { useEffect, useRef, useState, type CSSProperties, type PointerEvent as ReactPointerEvent } from "react";
import { Figure } from "../components/Figure";
import { ResetButton, Spacer, Toggle } from "../components/controls";
import { DB } from "../data/real";
import { clamp, easeInOut, fmt } from "../lib/format";
import { svgPoint, useInView, usePrefersReducedMotion, useWidth } from "../lib/hooks";
import { gauss, rng } from "../lib/rng";
import { T, alpha } from "../lib/theme";
import { MONO, linearTicks, signed, stagger, textW, useAppear, useTweenArray } from "./charts.helpers";

const DIM = DB.dim;

// One example unit vector, seeded so it is the same on every visit, stored as float32.
const VEC: number[] = (() => {
  const r = rng(64_020);
  const v = Array.from({ length: DIM }, () => gauss(r));
  const len = Math.hypot(...v);
  return v.map((x) => Math.fround(x / len));
})();
const MAX_ABS = Math.max(...VEC.map(Math.abs));
const Y_MAX = Math.ceil(MAX_ABS * 10) / 10;

// The vector's 256 bytes as they sit in the database file (little-endian float32).
const BYTES: number[][] = VEC.map((x) => {
  const dv = new DataView(new ArrayBuffer(4));
  dv.setFloat32(0, x, true);
  return [0, 1, 2, 3].map((i) => dv.getUint8(i));
});
const hex2 = (b: number) => b.toString(16).toUpperCase().padStart(2, "0");

// The 2D dial: seven stored unit vectors (degrees) and where the query starts.
const STORED = [10, 47, 128, 165, 214, 262, 305];
const QUERY_START = 83;
const SWEEP_FROM = 150;

const rad = (d: number) => (d * Math.PI) / 180;
const norm360 = (d: number) => ((Math.round(d) % 360) + 360) % 360;
/** Signed shortest turn from angle a to angle b, in (−180, 180]. */
const turn = (a: number, b: number) => {
  const d = (((b - a) % 360) + 540) % 360 - 180;
  return d === -180 ? 180 : d;
};

const LABEL: CSSProperties = {
  fontFamily: "var(--sans)",
  fontSize: 11,
  fontWeight: 500,
  letterSpacing: "0.08em",
  textTransform: "uppercase",
  color: T.ink3,
  marginBottom: 6,
};

export default function VectorFigure({ n }: { n: string }) {
  const [viewRef, inView] = useInView<HTMLDivElement>();
  const [boxRef, W] = useWidth<HTMLDivElement>(900);
  const reduced = usePrefersReducedMotion();
  const [showBytes, setShowBytes] = useState(false);
  const [angle, setAngle] = useState(SWEEP_FROM);
  const touched = useRef(false);

  // Swing the query arrow into place once, so the ranking visibly follows it.
  useEffect(() => {
    if (!inView || touched.current) return;
    if (reduced) {
      setAngle(QUERY_START);
      return;
    }
    const ms = 1700;
    const t0 = performance.now() + 450;
    let raf = 0;
    const tick = (now: number) => {
      if (touched.current) return;
      const t = clamp((now - t0) / ms, 0, 1);
      setAngle(Math.round(SWEEP_FROM + (QUERY_START - SWEEP_FROM) * easeInOut(t)));
      if (t < 1) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [inView, reduced]);

  const moveQuery = (deg: number) => {
    touched.current = true;
    setAngle(norm360(deg));
  };

  const twoCol = W >= 700;
  const gap = 24;
  const aW = twoCol ? Math.round((W - gap) * 0.47) : W;
  const bW = twoCol ? W - aW - gap : W;

  return (
    <Figure
      n={n}
      title="A vector, and the angle between two"
      hint="hover the bars · drag the red arrow"
      controls={
        <>
          <Toggle on={showBytes} onChange={setShowBytes}>
            show bytes
          </Toggle>
          <Spacer />
          <ResetButton onClick={() => moveQuery(QUERY_START)}>Reset arrow</ResetButton>
        </>
      }
      caption={
        <>
          Left: one example unit vector, 64 numbers (made up, but shaped like a real one). Hover a bar for its value, or
          switch on <b>show bytes</b> to see the 256 bytes it takes on disk. Right: for unit vectors the dot product is
          the cosine of the angle between them; drag the red query and the three most similar stored vectors are
          ranked. In 64 dimensions it is the same sum with 64 products, and the search returns the 10 with the largest
          dot product.
        </>
      }
    >
      <div ref={viewRef}>
        <div ref={boxRef} style={{ display: "flex", flexDirection: twoCol ? "row" : "column", gap }}>
          <div style={{ width: aW, flex: "none" }}>
            <div style={LABEL}>One vector</div>
            <VectorStrip w={aW} showBytes={showBytes} inView={inView} />
          </div>
          <div
            style={{
              width: bW,
              flex: "none",
              ...(twoCol ? { borderLeft: `1px solid ${T.line}`, paddingLeft: gap } : { borderTop: `1px solid ${T.line}`, paddingTop: 16 }),
            }}
          >
            <div style={LABEL}>The angle between two</div>
            <AngleDial w={twoCol ? bW - gap - 1 : bW} angle={angle} onAngle={moveQuery} />
          </div>
        </div>
      </div>
    </Figure>
  );
}

// ---------------------------------------------------------------------------
// (a) the 64 numbers of one vector, or its 256 bytes

function VectorStrip({ w, showBytes, inView }: { w: number; showBytes: boolean; inView: boolean }) {
  const H = w < 420 ? 286 : 310;
  const svgRef = useRef<SVGSVGElement | null>(null);
  const [hover, setHover] = useState<number | null>(null);
  const appear = useAppear(inView, 1200, 150);
  const [m] = useTweenArray([showBytes ? 1 : 0], 1100, (t) => t);

  const left = 34;
  const right = 4;
  const top = 34;
  const plotW = Math.max(160, w - left - right);

  // bars
  const barBottom = H - 30;
  const hh = (barBottom - top) / 2;
  const y0 = top + hh;
  const slot = plotW / DIM;
  const bw = Math.max(1.5, Math.min(6, slot * 0.6));
  const yOf = (v: number) => y0 - (v / Y_MAX) * hh;

  // bytes: 16 rows of 16, like a hex dump; each row holds 4 numbers
  const cw = plotW / 16;
  const ch = Math.min(15.5, (H - top - 30) / 16);
  const hexSize = cw >= 22 ? 10 : 8.5;

  const onMove = (e: ReactPointerEvent<SVGSVGElement>) => {
    const svg = svgRef.current;
    if (!svg) return;
    const p = svgPoint(svg, e.clientX, e.clientY);
    let i: number | null = null;
    if (m < 0.5) {
      const k = Math.floor((p.x - left) / slot);
      if (k >= 0 && k < DIM && p.y >= top - 8 && p.y <= barBottom + 8) i = k;
    } else {
      const col = Math.floor((p.x - left) / cw);
      const row = Math.floor((p.y - top) / ch);
      if (col >= 0 && col < 16 && row >= 0 && row < 16) i = row * 4 + Math.floor(col / 4);
    }
    setHover(i);
  };

  let head: string;
  if (hover != null) {
    const dim = w < 400 ? "dim" : "dimension";
    head = `${dim} ${hover + 1}: ${signed(VEC[hover], 4)}`;
    if (m >= 0.5) head += `  ·  bytes ${hover * 4}–${hover * 4 + 3}: ${BYTES[hover].map(hex2).join(" ")}`;
  } else {
    head = m >= 0.5 ? "each number is a 4-byte float32" : "64 numbers; their squares add up to 1";
  }
  const headSize = textW(head, 12.5, true) > w ? 11 : 12.5;

  const yTicks = linearTicks(-Y_MAX, Y_MAX, 4);
  const dimTicks = [0, 15, 31, 47, 63];

  return (
    <svg
      ref={svgRef}
      width={w}
      height={H}
      style={{ display: "block", overflow: "visible", touchAction: "pan-y" }}
      onPointerMove={onMove}
      onPointerLeave={() => setHover(null)}
    >
      <text x={0} y={14} fontSize={headSize} fill={hover != null ? T.ink : T.ink3} style={MONO}>
        {head}
      </text>

      {/* value axis, faded out in byte view */}
      <g opacity={1 - m}>
        {yTicks.map((t) => (
          <g key={t}>
            <line
              x1={left}
              x2={left + plotW}
              y1={Math.round(yOf(t)) + 0.5}
              y2={Math.round(yOf(t)) + 0.5}
              stroke={t === 0 ? T.ink4 : T.line}
              strokeDasharray={t === 0 ? undefined : "2 3"}
            />
            <text x={left - 6} y={yOf(t) + 3.5} fontSize={10} fill={T.ink3} textAnchor="end" style={MONO}>
              {t === 0 ? "0" : signed(t, 1)}
            </text>
          </g>
        ))}
        {dimTicks.map((d) => (
          <text key={d} x={left + (d + 0.5) * slot} y={barBottom + 16} fontSize={10} fill={T.ink3} textAnchor="middle" style={MONO}>
            {d + 1}
          </text>
        ))}
        <text x={left + plotW} y={barBottom + 29} fontSize={11} fill={T.ink4} textAnchor="end">
          dimension
        </text>
        {hover != null && m < 0.5 && (
          <line
            x1={left + (hover + 0.5) * slot}
            x2={left + (hover + 0.5) * slot}
            y1={top - 4}
            y2={barBottom + 4}
            stroke={T.line2}
          />
        )}
      </g>

      {/* hex dump offsets, faded in */}
      <g opacity={m}>
        {Array.from({ length: 16 }, (_, r) => (
          <text key={r} x={left - 6} y={top + r * ch + ch / 2 + 3.2} fontSize={9} fill={T.ink4} textAnchor="end" style={MONO}>
            {(r * 16).toString(16).toUpperCase().padStart(3, "0")}
          </text>
        ))}
        <text x={left} y={H - 6} fontSize={w < 400 ? 10.5 : 12} fill={T.ink2} style={MONO}>
          256 bytes per vector × {fmt(DB.vectors)} = 5.12 GB
        </text>
      </g>

      {VEC.map((v, i) => {
        const p = stagger(m, i, DIM, 0.5);
        const grow = stagger(appear, i, DIM, 0.6);
        const color = v >= 0 ? T.blue : T.red;
        const bh = Math.abs(yOf(v) - y0) * grow;
        const bx = left + i * slot + (slot - bw) / 2;
        const by = v >= 0 ? y0 - bh : y0;
        const row = Math.floor(i / 4);
        const g = i % 4;
        const gx = left + g * 4 * cw + 1.5;
        const gy = top + row * ch + 1;
        const gw = 4 * cw - 3;
        const gh = ch - 2;
        const x = bx + (gx - bx) * p;
        const y = by + (gy - by) * p;
        const rw = bw + (gw - bw) * p;
        const rh = bh + (gh - bh) * p;
        const on = hover === i;
        const dim = hover != null && !on;
        const strength = Math.abs(v) / MAX_ABS;
        const fillA = 0.9 + (0.06 + 0.3 * strength - 0.9) * p;
        const textOp = clamp((p - 0.6) / 0.4, 0, 1);
        return (
          <g key={i}>
            <rect
              x={x}
              y={y}
              width={Math.max(0, rw)}
              height={Math.max(0, rh)}
              fill={alpha(color, dim && p < 0.5 ? fillA * 0.45 : fillA)}
              stroke={p > 0.02 ? (on ? T.ink : alpha(T.ink3, 0.4 * p)) : "none"}
              strokeWidth={on ? 1.2 : 1}
              rx={p > 0.5 ? 1.5 : 0}
            />
            {textOp > 0 && (
              <g opacity={textOp}>
                <path
                  d={[1, 2, 3].map((j) => `M${gx + j * cw - 1.5},${gy + 2}V${gy + gh - 2}`).join("")}
                  stroke={alpha(T.ink3, 0.3)}
                  fill="none"
                />
                {BYTES[i].map((b, j) => (
                  <text
                    key={j}
                    x={gx + (j + 0.5) * cw - 1.5}
                    y={gy + gh / 2 + hexSize * 0.36}
                    fontSize={hexSize}
                    fill={on ? T.ink : T.ink2}
                    textAnchor="middle"
                    style={MONO}
                  >
                    {hex2(b)}
                  </text>
                ))}
              </g>
            )}
          </g>
        );
      })}
    </svg>
  );
}

// ---------------------------------------------------------------------------
// (b) the angle between two unit vectors, in 2D

function AngleDial({ w, angle, onAngle }: { w: number; angle: number; onAngle: (deg: number) => void }) {
  const side = w >= 470;
  const R = side ? clamp(Math.round((w - 230) / 2 - 34), 78, 100) : clamp(Math.round(w / 2 - 60), 70, 88);
  const pad = 36;
  const size = 2 * R + 2 * pad;
  const cx = size / 2;
  const cy = size / 2;
  const svgRef = useRef<SVGSVGElement | null>(null);
  const dragging = useRef(false);

  const dots = STORED.map((s) => Math.cos(rad(turn(angle, s))));
  const order = STORED.map((_, i) => i).sort((a, b) => dots[b] - dots[a] || a - b);
  const rankOf = new Map(order.map((i, r) => [i, r]));
  const best = order[0];
  const theta = Math.abs(turn(angle, STORED[best]));
  const a = [Math.cos(rad(angle)), Math.sin(rad(angle))];
  const b = [Math.cos(rad(STORED[best])), Math.sin(rad(STORED[best]))];
  const dot = a[0] * b[0] + a[1] * b[1];

  const P = (deg: number, r: number) => [cx + r * Math.cos(rad(deg)), cy - r * Math.sin(rad(deg))] as const;

  const angleAt = (e: ReactPointerEvent<SVGSVGElement>) => {
    const svg = svgRef.current;
    if (!svg) return angle;
    const p = svgPoint(svg, e.clientX, e.clientY);
    return (Math.atan2(-(p.y - cy), p.x - cx) * 180) / Math.PI;
  };

  const arrow = (deg: number, color: string, width: number, head: number) => {
    const [tx, ty] = P(deg, R);
    const ux = Math.cos(rad(deg));
    const uy = -Math.sin(rad(deg));
    const bx = tx - head * ux;
    const by = ty - head * uy;
    const k = head * 0.42;
    return (
      <>
        <line x1={cx} y1={cy} x2={bx} y2={by} stroke={color} strokeWidth={width} strokeLinecap="round" />
        <path d={`M${tx},${ty}L${bx - uy * k},${by + ux * k}L${bx + uy * k},${by - ux * k}Z`} fill={color} />
      </>
    );
  };

  // angle arc between the query and the closest stored vector
  const d = turn(angle, STORED[best]);
  const ra = R * 0.3;
  const [ax0, ay0] = P(angle, ra);
  const [ax1, ay1] = P(angle + d, ra);
  const [lx, ly] = P(angle + d / 2, ra + 14);
  // where the closest vector's tip lands on the query direction: the dot product
  const [fx, fy] = P(angle, R * dot);
  const [btx, bty] = P(STORED[best], R);
  const sgn = d >= 0 ? 1 : -1;
  const offX = sgn * Math.sin(rad(angle)) * 14;
  const offY = sgn * Math.cos(rad(angle)) * 14;

  const n3 = (v: number) => signed(v, 3);
  const prod = (x: number, y: number) => {
    const f = (v: number) => (v < 0 ? `(${n3(v)})` : n3(v));
    return `${f(x)}\u00a0×\u00a0${f(y)}`;
  };

  const mono: CSSProperties = { fontFamily: "var(--mono)", fontVariantNumeric: "tabular-nums", fontSize: 12.5 };
  const rows = side ? order : order.slice(0, 3);

  return (
    <div style={{ display: "flex", flexDirection: side ? "row" : "column", alignItems: side ? "flex-start" : "center", gap: side ? 14 : 8 }}>
      <svg
        ref={svgRef}
        width={size}
        height={size}
        style={{ display: "block", flex: "none", cursor: "grab", touchAction: "none", overflow: "visible" }}
        onPointerDown={(e) => {
          dragging.current = true;
          e.currentTarget.setPointerCapture(e.pointerId);
          onAngle(angleAt(e));
        }}
        onPointerMove={(e) => {
          if (dragging.current) onAngle(angleAt(e));
        }}
        onPointerUp={(e) => {
          dragging.current = false;
          if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId);
        }}
        onPointerCancel={() => {
          dragging.current = false;
        }}
        role="slider"
        aria-label="query direction in degrees"
        aria-valuemin={0}
        aria-valuemax={359}
        aria-valuenow={angle}
        tabIndex={0}
        onKeyDown={(e) => {
          const step = e.shiftKey ? 10 : 1;
          if (e.key === "ArrowLeft" || e.key === "ArrowDown") {
            e.preventDefault();
            onAngle(angle - step);
          } else if (e.key === "ArrowRight" || e.key === "ArrowUp") {
            e.preventDefault();
            onAngle(angle + step);
          }
        }}
      >
        <line x1={cx - R - 10} x2={cx + R + 10} y1={cy + 0.5} y2={cy + 0.5} stroke={T.line} />
        <line x1={cx + 0.5} x2={cx + 0.5} y1={cy - R - 10} y2={cy + R + 10} stroke={T.line} />
        <circle cx={cx} cy={cy} r={R} fill="none" stroke={T.line2} />
        <text x={cx + R + 4} y={cy + 13} fontSize={10} fill={T.ink4} style={MONO}>
          1
        </text>

        {/* stored vectors, the three most similar in blue */}
        {STORED.map((s, i) => {
          const r = rankOf.get(i) ?? 9;
          const top3 = r < 3;
          const [tx, ty] = P(s, R + 15);
          return (
            <g key={s}>
              {arrow(s, top3 ? alpha(T.blue, r === 0 ? 1 : 0.7) : T.ink4, r === 0 ? 1.8 : 1.3, 7)}
              {top3 && (
                <text x={tx} y={ty + 4} fontSize={12} fontWeight={500} fill={T.blue} textAnchor="middle" style={MONO}>
                  {r + 1}
                </text>
              )}
            </g>
          );
        })}

        {/* projection of the closest vector onto the query: its length is a·b */}
        <line x1={btx} y1={bty} x2={fx} y2={fy} stroke={T.ink3} strokeDasharray="2 3" />
        <circle cx={fx} cy={fy} r={2.6} fill={T.blue} />
        <text x={fx + offX} y={fy + offY + 3.5} fontSize={10.5} fill={T.blue} textAnchor="middle" style={MONO}>
          {dot.toFixed(2)}
        </text>

        <path d={`M${ax0},${ay0}A${ra},${ra} 0 0 ${d >= 0 ? 0 : 1} ${ax1},${ay1}`} fill="none" stroke={T.ink2} />
        <text x={lx} y={ly + 4} fontSize={11.5} fill={T.ink2} textAnchor="middle">
          θ
        </text>

        {arrow(angle, T.red, 2, 9)}
        {(() => {
          const [hx, hy] = P(angle, R);
          const [qx, qy] = P(angle, theta < 14 ? R + 30 : R + 17);
          return (
            <>
              <circle cx={hx} cy={hy} r={11} fill={alpha(T.red, 0.12)} />
              <circle cx={hx} cy={hy} r={5.5} fill={T.red} stroke={T.paper2} strokeWidth={2} />
              <text x={qx} y={qy + 4.5} fontSize={13} fontStyle="italic" fill={T.red} textAnchor="middle">
                a
              </text>
            </>
          );
        })()}
      </svg>

      <div style={{ flex: 1, minWidth: 0, width: side ? undefined : "100%", fontFamily: "var(--sans)", fontSize: 13, color: T.ink2, lineHeight: 1.55 }}>
        <div style={{ marginBottom: 6 }}>
          Closest stored vector <span style={{ color: T.blue, fontStyle: "italic" }}>b</span>: θ = {theta}°, cos θ ={" "}
          <span style={{ ...mono, color: T.ink }}>{dot.toFixed(3)}</span>
        </div>
        <div style={{ ...mono, lineHeight: 1.75 }}>
          <div>
            <span style={{ color: T.red }}>a</span> = ({n3(a[0])}, {n3(a[1])})
          </div>
          <div>
            <span style={{ color: T.blue }}>b</span> = ({n3(b[0])}, {n3(b[1])})
          </div>
          <div style={{ marginTop: 4 }}>
            a·b = a<sub>1</sub>b<sub>1</sub> + a<sub>2</sub>b<sub>2</sub>
          </div>
          <div style={{ paddingLeft: "4ch", textIndent: "-2ch" }}>
            = {prod(a[0], b[0])} + {prod(a[1], b[1])}
          </div>
          <div style={{ paddingLeft: "2ch" }}>
            = <b style={{ color: T.ink, fontWeight: 500 }}>{dot.toFixed(3)}</b> = cos {theta}°
          </div>
        </div>
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "auto auto 1fr",
            columnGap: 14,
            marginTop: 10,
            paddingTop: 8,
            borderTop: `1px solid ${T.line}`,
            ...mono,
            fontSize: 12,
            lineHeight: 1.6,
          }}
        >
          <span style={{ color: T.ink3, fontFamily: "var(--sans)" }}>rank</span>
          <span style={{ color: T.ink3 }}>a·b</span>
          <span style={{ color: T.ink3, fontFamily: "var(--sans)" }}>angle</span>
          {rows.map((i, r) => (
            <RankRow key={i} rank={r} dot={dots[i]} deg={Math.abs(turn(angle, STORED[i]))} />
          ))}
        </div>
      </div>
    </div>
  );
}

function RankRow({ rank, dot, deg }: { rank: number; dot: number; deg: number }) {
  const color = rank < 3 ? T.blue : T.ink4;
  return (
    <>
      <span style={{ color }}>{rank + 1}</span>
      <span style={{ color: rank < 3 ? T.ink : T.ink3 }}>{signed(dot, 3)}</span>
      <span style={{ color: rank < 3 ? T.ink2 : T.ink3 }}>{deg}°</span>
    </>
  );
}
