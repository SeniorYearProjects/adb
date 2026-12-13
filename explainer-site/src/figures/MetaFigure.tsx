import { useEffect, useState, type CSSProperties, type MouseEvent, type ReactNode } from "react";
import { Figure } from "../components/Figure";
import { Button, Readout, Spacer, Toggle } from "../components/controls";
import { GAP_EXAMPLE, META_LAYOUT } from "../data/real";
import { clamp, fmt } from "../lib/format";
import { useCanvas, useInView, usePrefersReducedMotion, useRaf, useWidth } from "../lib/hooks";
import { rng } from "../lib/rng";
import { T, diverge, mix } from "../lib/theme";
import { MONO } from "./DiskFigure.files";
import { classHi, classLo } from "./GapFigure.classes";
import { RANK, SNAKE_PAIRS, VARIANCE, toyAdc } from "./PQFigure.dims";

const TOTAL = META_LAYOUT.reduce((s, m) => s + m.bytes, 0); // 2,084
const COLS = 64;
const ROWS = Math.ceil(TOTAL / COLS); // 33
const READ_SECONDS = 2.2;

const SEC_STYLE: CSSProperties = {
  fontFamily: "var(--sans)",
  fontSize: 11,
  letterSpacing: "0.08em",
  textTransform: "uppercase",
  color: T.ink3,
};

const COLOR: Record<string, string> = {
  magic: T.ink2,
  "entry count": T.ink3,
  "build counts": T.ink4,
  "gap code lengths": T.blue,
  "dimension order": mix(T.teal, T.paper2, 0.55),
  "navigation codebook": T.teal,
  "residual scale": T.violet,
  "int8 scale": T.ochre,
  "entry IDs": T.green,
  "entry codes": mix(T.teal, T.ink, 0.42),
};
const DIST = new Set(["navigation codebook", "residual scale", "int8 scale", "entry codes"]);

type Sec = { i: number; label: string; bytes: number; note: string; start: number; end: number; color: string; dist: boolean };

const SECS: Sec[] = META_LAYOUT.map((m, i) => {
  const start = META_LAYOUT.slice(0, i).reduce((s, q) => s + q.bytes, 0);
  return {
    i,
    label: m.label,
    bytes: m.bytes,
    note: m.note,
    start,
    end: start + m.bytes,
    color: COLOR[m.label] ?? T.ink3,
    dist: DIST.has(m.label),
  };
});
const SEC_OF = new Uint8Array(TOTAL);
SECS.forEach((s) => SEC_OF.fill(s.i, s.start, s.end));
const secIndex = (label: string) => Math.max(0, SECS.findIndex((s) => s.label === label));
const DIST_SECS = SECS.filter((s) => s.dist);
const DIST_BYTES = DIST_SECS.reduce((a, s) => a + s.bytes, 0); // 1,856
const READ_ONLY = TOTAL - DIST_BYTES; // 228

// ---------- example contents (toy values; the layout and sizes are the real ones)

const f16 = (x: number) => {
  if (x === 0) return 0;
  const m = 2 ** (Math.floor(Math.log2(Math.abs(x))) - 10);
  return Math.round(x / m) * m;
};
const hex2 = (v: number) => v.toString(16).padStart(2, "0");
const le = (v: number, n: number) => Array.from({ length: n }, (_, k) => Math.floor(v / 256 ** k) % 256);

const HEADER = [
  { label: "magic", bytes: le(0x32424d54, 4), value: "0x32424D54", type: "uint32" },
  { label: "entry count", bytes: le(32, 2), value: "32", type: "uint16" },
  { label: "build counts", bytes: [...le(256, 2), ...le(32768, 2)], value: "256 · 32,768", type: "2 × uint16" },
];

const R = rng(2084);
const SIG = VARIANCE.map((v) => Math.sqrt(v));
const RES_SCALE = SIG.map((s) => f16(s * (0.3 + 0.06 * (R() - 0.5))));
const I8_SCALE = SIG.map((s) => f16((s * 4.4 * (1 + 0.15 * (R() - 0.5))) / 127));
const ENTRY_IDS: number[] = (() => {
  const set = new Set<number>();
  while (set.size < 32) set.add(Math.floor(R() * 20_000_000));
  return [...set];
})();
const ENTRY_CODES = Array.from({ length: 32 }, () => Array.from({ length: 16 }, () => Math.floor(R() * 256)));
const BOOK = toyAdc().book.map((cents) => {
  const max = Math.max(...cents.flat().map((v) => Math.abs(v)));
  const scale = f16(max / 127);
  return { scale, q: cents.map(([a, b]) => [clamp(Math.round(a / scale), -127, 127), clamp(Math.round(b / scale), -127, 127)] as const) };
});
const MAX_BOOK_SCALE = Math.max(...BOOK.map((b) => b.scale));

function byteText(i: number): ReactNode {
  const s = SECS[SEC_OF[i]];
  const k = i - s.start;
  let what: string;
  switch (s.label) {
    case "entry count":
      what = "uint16 = 32";
      break;
    case "build counts":
      what = k < 2 ? "entries in the build, uint16 = 256" : "leaves in the build, uint16 = 32,768";
      break;
    case "gap code lengths":
      what = `class ${k}: label ${GAP_EXAMPLE.lengths[k]} bits`;
      break;
    case "dimension order":
      what = `pair ${k >> 1} takes dimension ${SNAKE_PAIRS[k >> 1][k & 1]}`;
      break;
    case "residual scale":
    case "int8 scale":
      what = `dimension ${k >> 1}, ${k & 1 ? "high" : "low"} byte of a float16`;
      break;
    case "entry IDs":
      what = `entry ${k >> 2}${k < 4 ? " (the root)" : ""}, byte ${k & 3} of its uint32 ID`;
      break;
    case "entry codes":
      what = `entry ${k >> 4}${k < 16 ? " (the root)" : ""}, code byte ${k & 15}`;
      break;
    default:
      what = `byte ${k} of ${fmt(s.bytes)}`;
  }
  return (
    <>
      byte <b>{fmt(i)}</b> <span style={{ color: T.ink3 }}>(0x{i.toString(16).padStart(3, "0")})</span> →{" "}
      <span style={{ color: s.color === T.ink4 ? T.ink3 : s.color }}>{s.label}</span>: {what}
    </>
  );
}

// a section's outline in the byte grid, like a text selection over rows
function tracePath(g: CanvasRenderingContext2D, s: Sec, ox: number, oy: number, p: number) {
  const r0 = Math.floor(s.start / COLS);
  const c0 = s.start % COLS;
  const r1 = Math.floor((s.end - 1) / COLS);
  const c1 = ((s.end - 1) % COLS) + 1;
  const X = (c: number) => ox + c * p - 0.5;
  const Y = (r: number) => oy + r * p - 0.5;
  g.beginPath();
  if (r0 === r1) {
    g.rect(X(c0), Y(r0), X(c1) - X(c0), p);
    return;
  }
  const pts: [number, number][] = [
    [c0, r0],
    [COLS, r0],
    [COLS, r1],
    [c1, r1],
    [c1, r1 + 1],
    [0, r1 + 1],
    [0, r0 + 1],
    [c0, r0 + 1],
  ];
  g.moveTo(X(pts[0][0]), Y(pts[0][1]));
  for (const [c, r] of pts.slice(1)) g.lineTo(X(c), Y(r));
  g.closePath();
}

// ---------- counters

function Counters({ width, pos }: { width: number; pos: number }) {
  const read = Math.floor(pos);
  const x0 = 148;
  const len = Math.max(60, width - x0 - 44);
  const k = len / TOTAL;
  let acc = 0;
  const segs = DIST_SECS.map((s) => {
    const seg = { s, x: x0 + acc * k, w: s.bytes * k, got: clamp(read - s.start, 0, s.bytes) };
    acc += s.bytes;
    return seg;
  });
  const dist = segs.reduce((a, g) => a + g.got, 0);
  const row = (y: number, name: string, v: number) => (
    <>
      <text x={0} y={y} fontSize={12} fill={T.ink2} style={MONO}>
        {name}
      </text>
      <text x={82} y={y} fontSize={12} fill={T.ink} style={MONO}>
        += {fmt(v)}
      </text>
    </>
  );
  return (
    <svg width={width} height={44} style={{ display: "block" }}>
      {row(14, "bytes_read", read)}
      <rect x={x0} y={6} width={len} height={9} fill={T.paper3} />
      <rect x={x0} y={6} width={read * k} height={9} fill={T.ink2} />
      <text x={x0 + len + 6} y={14} fontSize={10.5} fill={T.ink3} style={MONO}>
        {fmt(TOTAL)}
      </text>
      {row(36, "dist_bytes", dist)}
      {segs.map((g) => (
        <g key={g.s.label}>
          <rect x={g.x} y={28} width={Math.max(0, g.w - 1)} height={9} fill={T.paper3} />
          <rect x={g.x} y={28} width={Math.max(0, Math.min(g.got * k, g.w - 1))} height={9} fill={g.s.color} />
        </g>
      ))}
      <text x={x0 + DIST_BYTES * k + 6} y={36} fontSize={10.5} fill={T.ink3} style={MONO}>
        {fmt(DIST_BYTES)}
      </text>
    </svg>
  );
}

// ---------- detail views

type DetailProps = { sec: Sec; w: number; onInfo: (s: ReactNode | null) => void };

function HeaderDetail({ sec, w, onInfo }: DetailProps) {
  const cell = 24;
  const x0 = Math.min(104, Math.max(84, w - 4 * (cell + 1) - 110));
  return (
    <svg width={w} height={HEADER.length * 30} style={{ display: "block" }}>
      {HEADER.map((h, r) => {
        const on = h.label === sec.label;
        const y = r * 30;
        return (
          <g key={h.label} opacity={on ? 1 : 0.45} onMouseEnter={() => onInfo(`${h.label}: ${h.type}, little-endian: ${h.bytes.map(hex2).join(" ")} = ${h.value}`)}>
            <text x={0} y={y + 16} fontSize={12} fill={T.ink2}>
              {h.label}
            </text>
            {h.bytes.map((b, j) => (
              <g key={j}>
                <rect x={x0 + j * (cell + 1)} y={y + 2} width={cell} height={cell - 4} fill={COLOR[h.label]} />
                <text x={x0 + j * (cell + 1) + cell / 2} y={y + 15.5} textAnchor="middle" fontSize={10} fill={h.label === "build counts" ? T.ink : T.paper2} style={MONO}>
                  {hex2(b)}
                </text>
              </g>
            ))}
            <text x={x0 + 4 * (cell + 1) + 8} y={y + 16} fontSize={11.5} fill={T.ink} style={MONO}>
              {h.value}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

function GapDetail({ w, onInfo }: DetailProps) {
  const L = GAP_EXAMPLE.lengths;
  const cw = Math.floor(w / L.length);
  const top = 14;
  const hMax = 72;
  const H = top + hMax + 16;
  return (
    <svg width={cw * L.length} height={H} style={{ display: "block" }} onMouseLeave={() => onInfo(null)}>
      {L.map((len, c) => {
        const h = (len / 12) * hMax;
        const x = c * cw;
        return (
          <g
            key={c}
            onMouseEnter={() =>
              onInfo(c === 0 ? "class 0: not used (a gap is at least 1)" : `class ${c}: gaps ${fmt(classLo(c))}–${fmt(classHi(c))}, label ${len} bits`)
            }
          >
            <rect x={x} y={top} width={cw} height={hMax + 16} fill="transparent" />
            <rect x={x + 1} y={top + hMax - h} width={cw - 2} height={h} fill={c === 0 ? T.ink4 : T.blue} />
            <text x={x + cw / 2} y={top + hMax - h - 3} textAnchor="middle" fontSize={9} fill={T.ink2} style={MONO}>
              {len}
            </text>
            {c % 5 === 0 && (
              <text x={x + cw / 2} y={top + hMax + 12} textAnchor="middle" fontSize={9} fill={T.ink3} style={MONO}>
                {c}
              </text>
            )}
          </g>
        );
      })}
      <line x1={0} x2={cw * L.length} y1={top + hMax + 0.5} y2={top + hMax + 0.5} stroke={T.line2} />
    </svg>
  );
}

function OrderDetail({ w, onInfo }: DetailProps) {
  const per = 8;
  const gap = 6;
  const dw = Math.floor((w - (per - 1) * gap) / per);
  const half = (dw - 1) / 2;
  const h = 18;
  const rows = Math.ceil(SNAKE_PAIRS.length / per);
  return (
    <svg width={per * dw + (per - 1) * gap} height={rows * (h + 8)} style={{ display: "block" }} onMouseLeave={() => onInfo(null)}>
      {SNAKE_PAIRS.map(([a, b], j) => {
        const x = (j % per) * (dw + gap);
        const y = Math.floor(j / per) * (h + 8);
        return (
          <g
            key={j}
            onMouseEnter={() =>
              onInfo(`pair ${j} = dimensions ${a} and ${b}: variance ranks ${RANK[a] + 1} and ${RANK[b] + 1} of 64 (bytes ${2 * j} and ${2 * j + 1})`)
            }
          >
            {[a, b].map((d, k) => (
              <g key={k}>
                <rect x={x + k * (half + 1)} y={y} width={half} height={h} fill={mix(T.paper2, T.teal, 0.14 + 0.62 * (1 - RANK[d] / 63))} />
                <text x={x + k * (half + 1) + half / 2} y={y + h / 2 + 3.4} textAnchor="middle" fontSize={9.5} fill={RANK[d] < 24 ? T.paper2 : T.ink2} style={MONO}>
                  {d}
                </text>
              </g>
            ))}
          </g>
        );
      })}
    </svg>
  );
}

function CodebookDetail({ w, onInfo }: DetailProps) {
  const cw = Math.max(8, Math.floor((w - 8) / 17));
  const half = (cw - 1) / 2;
  const rh = 5;
  const top = 13;
  const sx = 16 * cw + 8;
  const H = top + 32 * rh;
  const onMove = (e: MouseEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const x = e.clientX - r.left;
    const j = Math.floor((e.clientY - r.top - top) / rh);
    if (j < 0 || j >= 32) return onInfo(null);
    const b = BOOK[j];
    if (x >= sx) return onInfo(`pair ${j}: scale ${b.scale.toPrecision(3)} (float16, 2 bytes)`);
    const c = Math.floor(x / cw);
    if (c < 0 || c >= 16) return onInfo(null);
    const [p0, p1] = b.q[c];
    onInfo(
      `pair ${j}, centroid ${c}: int8 (${p0}, ${p1}) × ${b.scale.toPrecision(3)} = (${(p0 * b.scale).toFixed(3)}, ${(p1 * b.scale).toFixed(3)})`,
    );
  };
  return (
    <svg width={sx + cw} height={H} style={{ display: "block" }} onMouseMove={onMove} onMouseLeave={() => onInfo(null)}>
      <text x={0} y={9} fontSize={10} fill={T.ink3}>
        centroids 0–15, two int8 each →
      </text>
      <text x={sx + cw} y={9} textAnchor="end" fontSize={10} fill={T.ink3}>
        scale
      </text>
      {BOOK.map((b, j) => (
        <g key={j}>
          {b.q.map(([p0, p1], c) => (
            <g key={c}>
              <rect x={c * cw} y={top + j * rh} width={half} height={rh - 1} fill={diverge(p0 / 127)} />
              <rect x={c * cw + half} y={top + j * rh} width={half} height={rh - 1} fill={diverge(p1 / 127)} />
            </g>
          ))}
          <rect x={sx} y={top + j * rh} width={cw} height={rh - 1} fill={mix(T.paper2, T.teal, 0.15 + (0.85 * b.scale) / MAX_BOOK_SCALE)} />
        </g>
      ))}
    </svg>
  );
}

function ScaleDetail({ sec, w, onInfo }: DetailProps) {
  const vals = sec.label === "int8 scale" ? I8_SCALE : RES_SCALE;
  const max = Math.max(...vals);
  const bw = Math.floor((w + 1) / 64);
  const hMax = 74;
  const top = 6;
  return (
    <svg width={64 * bw} height={top + hMax + 16} style={{ display: "block" }} onMouseLeave={() => onInfo(null)}>
      {vals.map((v, d) => {
        const h = Math.max(1, (v / max) * hMax);
        return (
          <g key={d} onMouseEnter={() => onInfo(`dimension ${d}: ${v.toPrecision(3)} (float16, bytes ${2 * d} and ${2 * d + 1})`)}>
            <rect x={d * bw} y={top} width={bw} height={hMax} fill="transparent" />
            <rect x={d * bw} y={top + hMax - h} width={bw - 1} height={h} fill={sec.color} />
          </g>
        );
      })}
      <line x1={0} x2={64 * bw} y1={top + hMax + 0.5} y2={top + hMax + 0.5} stroke={T.line2} />
      {[0, 16, 32, 48, 63].map((d) => (
        <text key={d} x={d * bw + bw / 2} y={top + hMax + 13} textAnchor="middle" fontSize={9} fill={T.ink3} style={MONO}>
          {d}
        </text>
      ))}
    </svg>
  );
}

function EntryIdsDetail({ w, onInfo }: DetailProps) {
  const cols = 4;
  const cw = Math.floor(w / cols);
  const rh = 17;
  return (
    <svg width={cols * cw} height={8 * rh} style={{ display: "block" }} onMouseLeave={() => onInfo(null)}>
      {ENTRY_IDS.map((id, k) => {
        const x = (k % cols) * cw;
        const y = Math.floor(k / cols) * rh;
        return (
          <g key={k} onMouseEnter={() => onInfo(`entry ${k}${k === 0 ? " (the root)" : ""}: index ID ${fmt(id)}, bytes ${4 * k}–${4 * k + 3}`)}>
            <rect x={x} y={y} width={cw - 4} height={rh - 2} fill={k === 0 ? mix(T.paper2, T.green, 0.22) : "transparent"} />
            <text x={x + 4} y={y + 11.5} fontSize={10.5} fill={k === 0 ? T.ink : T.ink2} style={MONO}>
              {fmt(id)}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

// each byte drawn as its two 4-bit sub-codes, even pair (low nibble) on the left
function EntryCodesDetail({ w, onInfo }: DetailProps) {
  const [row, setRow] = useState<number | null>(null);
  const cw = Math.floor((w - 1) / 16);
  const nw = (cw - 1) / 2;
  const rh = 6;
  const o = 1;
  const shade = (v: number) => mix(T.paper2, T.teal, 0.1 + (0.8 * v) / 15);
  return (
    <svg
      width={16 * cw + 1}
      height={32 * rh + 1}
      style={{ display: "block" }}
      onMouseMove={(e) => {
        const r = e.currentTarget.getBoundingClientRect();
        const k = clamp(Math.floor((e.clientY - r.top - o) / rh), 0, 31);
        setRow(k);
        onInfo(`entry ${k}${k === 0 ? " (the root)" : ""}: ${ENTRY_CODES[k].map(hex2).join(" ")}`);
      }}
      onMouseLeave={() => {
        setRow(null);
        onInfo(null);
      }}
    >
      {ENTRY_CODES.map((bytes, k) =>
        bytes.map((b, j) => (
          <g key={`${k}-${j}`}>
            <rect x={o + j * cw} y={o + k * rh} width={nw} height={rh - 1} fill={shade(b & 15)} />
            <rect x={o + j * cw + nw} y={o + k * rh} width={nw} height={rh - 1} fill={shade(b >> 4)} />
          </g>
        )),
      )}
      {row !== null && <rect x={o - 0.5} y={o + row * rh - 0.5} width={16 * cw} height={rh} fill="none" stroke={T.ink} />}
    </svg>
  );
}

const DETAIL: Record<string, (p: DetailProps) => ReactNode> = {
  magic: HeaderDetail,
  "entry count": HeaderDetail,
  "build counts": HeaderDetail,
  "gap code lengths": GapDetail,
  "dimension order": OrderDetail,
  "navigation codebook": CodebookDetail,
  "residual scale": ScaleDetail,
  "int8 scale": ScaleDetail,
  "entry IDs": EntryIdsDetail,
  "entry codes": EntryCodesDetail,
};

const HINT: Record<string, string> = {
  "gap code lengths": "Label length in bits for each of the 26 gap classes.",
  "dimension order": "The 32 pairs: each joins a high-variance dimension (dark) with a low-variance one.",
  "navigation codebook": "One row per pair: 16 centroids as int8 pairs (red < 0 < blue), then the pair's scale.",
  "residual scale": "One float16 per dimension.",
  "int8 scale": "One float16 per dimension.",
  "entry IDs": "The 32 entry points; the root comes first.",
  "entry codes": "32 rows of 16 bytes: the entries' navigation codes, scored as soon as the table is built.",
};

function SectionPanel({ sec, w, pinned }: { sec: Sec; w: number; pinned: boolean }) {
  const [info, setInfo] = useState<ReactNode | null>(null);
  const Detail = DETAIL[sec.label] ?? HeaderDetail;
  return (
    <div style={{ fontFamily: "var(--sans)" }}>
      <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
        <span style={{ width: 10, height: 10, background: sec.color, display: "inline-block" }} />
        <span style={{ ...SEC_STYLE, color: T.ink2 }}>{sec.label}</span>
        <span style={{ fontSize: 11.5, color: T.ink4, marginLeft: "auto" }}>{pinned ? "pinned" : "hover"}</span>
      </div>
      <div className="readout" style={{ display: "block", fontSize: 12, marginTop: 4 }}>
        bytes {fmt(sec.start)}–{fmt(sec.end - 1)} · <b>{fmt(sec.bytes)} B</b> ·{" "}
        <span style={{ color: sec.dist ? T.ink : T.ink3 }}>{sec.dist ? "counted in dist_bytes" : "read, not compared with the query"}</span>
      </div>
      <div style={{ fontSize: 13, color: T.ink2, marginTop: 4, lineHeight: 1.45 }}>{sec.note}</div>
      <div style={{ marginTop: 10 }}>
        <Detail sec={sec} w={w} onInfo={setInfo} />
      </div>
      <div className="readout" style={{ display: "block", fontSize: 11.5, marginTop: 7, minHeight: 34, lineHeight: 1.45 }}>
        {info ?? <span style={{ fontFamily: "var(--sans)", fontSize: 12.5, color: T.ink3 }}>{HINT[sec.label] ?? "Little-endian header fields."}</span>}
      </div>
    </div>
  );
}

// ---------- main

export default function MetaFigure({ n }: { n: string }) {
  const [wRef, W] = useWidth<HTMLDivElement>(960);
  const [viewRef, inView] = useInView<HTMLDivElement>({ margin: "0px 0px -15% 0px" });
  const reduced = usePrefersReducedMotion();
  const [pos, setPos] = useState(0);
  const [reading, setReading] = useState(false);
  const [pin, setPin] = useState(() => secIndex("navigation codebook"));
  const [hoverSec, setHoverSec] = useState<number | null>(null);
  const [hoverByte, setHoverByte] = useState<number | null>(null);
  const [distOnly, setDistOnly] = useState(false);

  const read = () => {
    if (reduced) {
      setPos(TOTAL);
      setReading(false);
      return;
    }
    setPos(0);
    setReading(true);
  };
  useEffect(() => {
    if (inView) read();
  }, [inView]); // eslint-disable-line react-hooks/exhaustive-deps

  useRaf(reading, (dt) => {
    const next = Math.min(TOTAL, pos + (dt * TOTAL) / READ_SECONDS);
    setPos(next);
    if (next >= TOTAL) setReading(false);
  });

  // ---- layout
  const wide = W >= 860;
  const sideW = wide ? 330 : Math.min(W, 420);
  const gutter = W >= 560 ? 38 : 0;
  const avail = (wide ? W - sideW - 30 : W) - gutter;
  const p = clamp(Math.floor((avail + 1) / COLS), 4, 10);
  const cs = p - 1;
  const gridW = COLS * p - 1;
  const gridH = ROWS * p - 1;
  const ox = gutter;
  const oy = 2;
  const cvW = gutter + gridW + 2;
  const cvH = gridH + 4;
  const leftW = gutter + gridW;
  const [cvRef, getCtx] = useCanvas(cvW, cvH);

  useEffect(() => {
    const g = getCtx();
    if (!g) return;
    g.clearRect(0, 0, cvW, cvH);
    const read = Math.floor(pos);
    for (let i = 0; i < TOTAL; i++) {
      const s = SECS[SEC_OF[i]];
      const x = ox + (i % COLS) * p;
      const y = oy + Math.floor(i / COLS) * p;
      if (i < read) {
        g.globalAlpha = distOnly && !s.dist ? 0.16 : hoverSec !== null && s.i !== hoverSec ? 0.4 : 1;
        g.fillStyle = s.color;
      } else {
        g.globalAlpha = 1;
        g.fillStyle = T.paper3;
      }
      g.fillRect(x, y, cs, cs);
    }
    g.globalAlpha = 1;
    if (reading && read < TOTAL) {
      const x = ox + (read % COLS) * p;
      const y = oy + Math.floor(read / COLS) * p;
      g.fillStyle = T.ink;
      g.fillRect(x - 1, y - 1, cs + 2, cs + 2);
      if (gutter) {
        g.beginPath();
        g.moveTo(gutter - 3, y + cs / 2);
        g.lineTo(gutter - 8, y + cs / 2 - 3.5);
        g.lineTo(gutter - 8, y + cs / 2 + 3.5);
        g.closePath();
        g.fill();
      }
    }
    tracePath(g, SECS[pin], ox, oy, p);
    g.strokeStyle = T.ink;
    g.lineWidth = 1.5;
    g.stroke();
    if (hoverSec !== null && hoverSec !== pin) {
      tracePath(g, SECS[hoverSec], ox, oy, p);
      g.strokeStyle = T.ink2;
      g.lineWidth = 1;
      g.stroke();
    }
    if (hoverByte !== null) {
      g.strokeStyle = T.ink;
      g.lineWidth = 1;
      g.strokeRect(ox + (hoverByte % COLS) * p - 0.5, oy + Math.floor(hoverByte / COLS) * p - 0.5, cs + 1, cs + 1);
    }
    if (gutter) {
      g.font = '9.5px "IBM Plex Mono", ui-monospace, monospace';
      g.fillStyle = T.ink3;
      g.textAlign = "right";
      g.textBaseline = "middle";
      for (let r = 0; r < ROWS; r += 4) {
        if (reading && Math.floor(read / COLS) === r) continue;
        g.fillText(fmt(r * COLS), gutter - 10, oy + r * p + cs / 2 + 0.5);
      }
    }
  }, [getCtx, cvW, cvH, pos, reading, pin, hoverSec, hoverByte, distOnly, p, cs, ox, gutter]);

  const byteAt = (e: MouseEvent<HTMLCanvasElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const c = Math.floor((e.clientX - r.left - ox) / p);
    const row = Math.floor((e.clientY - r.top - oy) / p);
    const i = row * COLS + c;
    return c < 0 || c >= COLS || row < 0 || i >= TOTAL ? null : i;
  };
  const onMove = (e: MouseEvent<HTMLCanvasElement>) => {
    const i = byteAt(e);
    setHoverByte(i);
    setHoverSec(i === null ? null : SEC_OF[i]);
  };
  const leave = () => {
    setHoverByte(null);
    setHoverSec(null);
  };

  const active = hoverSec ?? pin;
  const chip = (s: Sec) => {
    const on = s.i === active;
    return (
      <button
        key={s.label}
        type="button"
        onMouseEnter={() => setHoverSec(s.i)}
        onMouseLeave={() => setHoverSec(null)}
        onFocus={() => setHoverSec(s.i)}
        onBlur={() => setHoverSec(null)}
        onClick={() => setPin(s.i)}
        style={{
          appearance: "none",
          font: "inherit",
          fontSize: 12,
          display: "inline-flex",
          alignItems: "center",
          gap: 6,
          padding: "2px 7px",
          border: `1px solid ${on ? T.ink3 : T.line}`,
          borderRadius: 3,
          background: on ? T.paper3 : "transparent",
          color: T.ink2,
          cursor: "pointer",
          opacity: distOnly && !s.dist ? 0.4 : 1,
          transition: "opacity 0.25s, background 0.15s",
        }}
      >
        <span style={{ width: 9, height: 9, background: s.color, display: "inline-block" }} />
        {s.label}
        <span style={{ ...MONO, color: T.ink3 }}>{fmt(s.bytes)}</span>
      </button>
    );
  };
  const groupLabel: CSSProperties = { ...MONO, fontSize: 11.5, color: T.ink3, marginRight: 2 };

  const statusLine =
    hoverByte !== null ? (
      byteText(hoverByte)
    ) : (
      <span style={{ color: T.ink3 }}>64 bytes per row. Hover over a byte; click a section to pin it.</span>
    );

  return (
    <Figure
      n={n}
      title="meta.bin, all 2,084 bytes"
      hint="hover a byte · click a section"
      caption={
        <>
          All 2,084 bytes of <code>meta.bin</code>, 64 per row, coloured by section. A query reads the file once (bytes_read +=
          2,084), but only the codebook, the two scale vectors and the 32 entry codes take part in distances (dist_bytes += 1,856);
          the counts, gap code lengths, dimension order and entry IDs are read but never compared with the query. Click a section
          to see what it holds (example values).
        </>
      }
      controls={
        <>
          <Button primary onClick={read}>
            Read
          </Button>
          <Toggle on={distOnly} onChange={setDistOnly}>
            only dist_bytes
          </Toggle>
          <Spacer />
          <Readout>
            {reading ? (
              <>
                reading… <b>{fmt(Math.floor(pos))}</b> / {fmt(TOTAL)} B
              </>
            ) : (
              <>
                one read · <b>{fmt(TOTAL)} B</b>
              </>
            )}
          </Readout>
        </>
      }
    >
      <div ref={wRef}>
        <div ref={viewRef}>
          <div style={{ display: "flex", flexDirection: wide ? "row" : "column", gap: wide ? 30 : 16, alignItems: "flex-start" }}>
            <div style={{ width: leftW, maxWidth: "100%" }}>
              <Counters width={leftW} pos={pos} />
              <canvas
                ref={cvRef}
                style={{ display: "block", marginTop: 8, cursor: "pointer", touchAction: "manipulation" }}
                onMouseMove={onMove}
                onMouseLeave={leave}
                onClick={(e) => {
                  const i = byteAt(e);
                  if (i !== null) setPin(SEC_OF[i]);
                }}
              />
              <div className="readout" style={{ display: "block", marginTop: 6, minHeight: W < 560 ? 36 : 19, lineHeight: 1.5, paddingLeft: gutter }}>
                {statusLine}
              </div>
            </div>
            <div style={{ width: wide ? sideW : "100%", maxWidth: wide ? sideW : 460, paddingTop: wide ? 4 : 0 }}>
              <SectionPanel key={active} sec={SECS[active]} w={sideW} pinned={hoverSec === null} />
            </div>
          </div>
          <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 6, marginTop: 14 }}>
            <span style={groupLabel}>dist_bytes · {fmt(DIST_BYTES)} B:</span>
            {DIST_SECS.map(chip)}
          </div>
          <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 6, marginTop: 6 }}>
            <span style={groupLabel}>read only · {fmt(READ_ONLY)} B:</span>
            {SECS.filter((s) => !s.dist).map(chip)}
          </div>
        </div>
      </div>
    </Figure>
  );
}
