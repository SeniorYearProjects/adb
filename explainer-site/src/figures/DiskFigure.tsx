import { useEffect, useMemo, useRef, useState, type CSSProperties, type MouseEvent, type ReactNode } from "react";
import { Figure } from "../components/Figure";
import { Seg } from "../components/controls";
import { ADJ, BYTES_PER_FILE, FILES, GAP_EXAMPLE, PER_VECTOR, type IndexFile } from "../data/real";
import { bin, clamp, fmt } from "../lib/format";
import { useInView, usePrefersReducedMotion, useWidth } from "../lib/hooks";
import { encodeList } from "../lib/huffman";
import { gauss, rng } from "../lib/rng";
import { T, alpha, mix } from "../lib/theme";
import { MONO, fileColor, fileSize } from "./DiskFigure.files";

const VECTORS = 20_000_000;
const L_REF = 136;
const PERQ = BYTES_PER_FILE[L_REF];
const DB_ROW = 256;
const SQUARE = 10_000_000; // bytes per square in the whole-index view
const GRID_ROWS = 16;
const WORDS = 73; // 292 bytes drawn as 73 columns of 4

const SEC_SVG = { fontSize: 11, letterSpacing: "0.08em", fill: T.ink3 } as const;
const SEC: CSSProperties = {
  fontFamily: "var(--sans)",
  fontSize: 11,
  letterSpacing: "0.08em",
  textTransform: "uppercase",
  color: T.ink3,
};

type Part = { file: string; label: string; bytes: number; off: number; color: string; unit: string };

const UNIT: Record<string, string> = {
  "adj_slots.bin": "neighbour-list slots",
  "nav_codes.u8": "navigation codes",
  "ref_sq2.u8": "residual codes",
  "sq8h.i8": "int8 copies",
  "sq8rh.i8": "int8 residuals",
  "id_map.u32": "row numbers",
};

const PARTS: Part[] = PER_VECTOR.map((p, i) => ({
  file: p.file,
  label: p.label,
  bytes: p.bytes,
  off: PER_VECTOR.slice(0, i).reduce((s, q) => s + q.bytes, 0),
  color: fileColor(p.file),
  unit: UNIT[p.file] ?? "records",
}));
const RECORD = PARTS[PARTS.length - 1].off + PARTS[PARTS.length - 1].bytes; // 292
const BOUNDS = [0, ...PARTS.map((p) => p.off + p.bytes)];
const PART_OF = new Map(PARTS.map((p) => [p.file, p]));
const partAt = (b: number) => PARTS.find((p) => b >= p.off && b < p.off + p.bytes) ?? PARTS[0];
const INDEX_BYTES = RECORD * VECTORS;

// whole-index squares, column by column in the same order as the record
const SQ = PARTS.map((p) => (p.bytes * VECTORS) / SQUARE);
const SQ_START = SQ.map((_, i) => SQ.slice(0, i).reduce((a, b) => a + b, 0));
const SQ_TOTAL = SQ.reduce((a, b) => a + b, 0); // 584
const GRID_COLS = Math.ceil(SQ_TOTAL / GRID_ROWS); // 37
const partOfSquare = (k: number) => {
  let i = 0;
  while (i < PARTS.length - 1 && k >= SQ_START[i + 1]) i++;
  return i;
};

const DATABASE: IndexFile = {
  name: "database",
  bytes: VECTORS * DB_ROW,
  what: "The 20,000,000 vectors themselves: 64 float32 values per row, 256 bytes.",
  writer: "Not part of the index: it is the input the index is built from.",
  why: "Exact values, for the few candidates the int8 copies cannot settle.",
  when: "Step 4, rerank: the last unsure candidates, found through id_map.",
};
const FILE = new Map<string, IndexFile>([...FILES, DATABASE].map((f) => [f.name, f]));
const SMALL = ["stop_model.bin", "meta.bin", "stop_narrow_small.bin", "header.bin"];
const SMALL_BYTES = SMALL.reduce((s, f) => s + (FILE.get(f)?.bytes ?? 0), 0);
const BIG = [...PARTS].sort((a, b) => b.bytes - a.bytes).map((p) => p.file);

type StepN = 1 | 2 | 3 | 4;
type Step = "all" | StepN;
type View = "vector" | "index";

const STEP: Record<StepN, { title: string; files: string[]; main: string; parts: [string, number][] }> = {
  1: { title: "Step 1", files: ["meta.bin"], main: "meta.bin", parts: [["meta.bin", PERQ["meta.bin"]]] },
  2: {
    title: "Step 2, the graph walk,",
    files: ["adj_slots.bin", "nav_codes.u8", "stop_narrow_small.bin", "stop_model.bin"],
    main: "nav_codes.u8",
    parts: [
      ["neighbour lists", PERQ["adj_slots.bin"]],
      ["navigation codes", PERQ["nav_codes.u8"]],
      ["stop model", PERQ["stop model"]],
    ],
  },
  3: { title: "Step 3, refine,", files: ["ref_sq2.u8"], main: "ref_sq2.u8", parts: [["residual codes", PERQ["ref_sq2.u8"]]] },
  4: {
    title: "Step 4, rerank,",
    files: ["sq8h.i8", "sq8rh.i8", "id_map.u32", "database"],
    main: "sq8h.i8",
    parts: [
      ["int8 copies", PERQ["sq8h.i8"]],
      ["int8 residuals", PERQ["sq8rh.i8"]],
      ["row numbers", PERQ["id_map.u32"]],
      ["database rows", PERQ["database .dat"]],
    ],
  },
};
const QUERY_TOTAL = Object.values(PERQ).reduce((a, b) => a + b, 0);

const VIEW_OPTS: { value: View; label: string }[] = [
  { value: "vector", label: "Per vector" },
  { value: "index", label: "Whole index" },
];
const STEP_OPTS: { value: Step; label: string }[] = [
  { value: "all", label: "all" },
  { value: 1, label: "1" },
  { value: 2, label: "2" },
  { value: 3, label: "3" },
  { value: 4, label: "4" },
];

function perQuery(name: string): string {
  if (name === "header.bin") return "never read by a query";
  if (name === "meta.bin") return `${fmt(PERQ["meta.bin"])} B at every width`;
  if (name === "stop_model.bin") return `${fmt(BYTES_PER_FILE[1000]["stop model"])} B at L = 1,000; not read at L = ${L_REF}`;
  if (name === "database") return `${fmt(PERQ["database .dat"])} B at L = ${L_REF}, a quarter of one row on average`;
  const v = PERQ[name === "stop_narrow_small.bin" ? "stop model" : name];
  return v === undefined ? "" : `${fmt(v)} B at L = ${L_REF}`;
}

function sizeLine(name: string): string {
  const f = FILE.get(name);
  if (!f) return "";
  const part = PART_OF.get(name);
  if (part) return `${part.bytes} B per vector × 20,000,000 = ${fileSize(f.bytes)}`;
  if (name === "database") return `${DB_ROW} B per row × 20,000,000 = ${fileSize(f.bytes)}`;
  return `${fmt(f.bytes)} B`;
}

// ---------- example bytes for the details panel

type PCell = { text: string; tone: number; info: string; empty?: boolean };
type Preview = { cols: number; group: number; cells: PCell[]; note: string };

const hex2 = (v: number) => v.toString(16).padStart(2, "0");

function makePreviews(): Record<string, Preview> {
  let a = GAP_EXAMPLE.node;
  const up = GAP_EXAMPLE.gapsUp.map((g) => (a += g));
  let b = GAP_EXAMPLE.node;
  const down = GAP_EXAMPLE.gapsDown.map((g) => (b -= g));
  const enc = encodeList(GAP_EXAMPLE.node, [...up, ...down], GAP_EXAMPLE.lengths);
  const slot: PCell[] = [];
  for (let i = 0; i < ADJ.slotBytes; i++) {
    if (i === 0) {
      slot.push({ text: hex2(enc.bytes), tone: 1, info: `byte 0 = ${enc.bytes}: the list takes the next ${enc.bytes} bytes` });
    } else if (i <= enc.bytes) {
      const v = parseInt(enc.hex.slice(2 * (i - 1), 2 * i), 16);
      slot.push({ text: hex2(v), tone: 0.55, info: `byte ${i} = 0x${hex2(v)} = ${bin(v, 8)}: list bits` });
    } else {
      slot.push({ text: "00", tone: 0, empty: true, info: `byte ${i} = 0: unused (this list needs ${enc.bytes} of the 127)` });
    }
  }

  const r = rng(292);
  const codes = Array.from({ length: 32 }, () => Math.floor(r() * 16));
  const nav: PCell[] = Array.from({ length: 16 }, (_, j) => {
    const lo = codes[2 * j];
    const hi = codes[2 * j + 1];
    const v = lo | (hi << 4);
    return {
      text: hex2(v),
      tone: 0.8,
      info: `byte ${j} = 0x${hex2(v)}: pair ${2 * j} → ${bin(lo, 4)} (low half), pair ${2 * j + 1} → ${bin(hi, 4)}`,
    };
  });
  const ref: PCell[] = Array.from({ length: 64 }, (_, d) => {
    const v = Math.min(3, Math.floor(r() * 4));
    return { text: bin(v, 2), tone: 0.22 + 0.2 * v, info: `value ${d} of 64: ${bin(v, 2)}, in byte ${d >> 2}` };
  });
  const i8 = (vals: number[], what: string): PCell[] =>
    vals.map((v, d) => ({
      text: String(v),
      tone: 0.12 + (0.88 * Math.abs(v)) / 127,
      info: `byte ${d} = ${v} (0x${hex2(v & 255)}): ${what}`,
    }));
  const sq8h = i8(
    Array.from({ length: 64 }, () => clamp(Math.round(gauss(r) * 36), -127, 127)),
    "the value is about this many steps of its scale",
  );
  const sq8rh = i8(
    Array.from({ length: 64 }, () => Math.round((r() * 2 - 1) * 127)),
    "the int8 copy missed by about this many steps of scale / 254",
  );
  const row = 13_482_019;
  const id: PCell[] = [0, 1, 2, 3].map((k) => {
    const v = (row >>> (8 * k)) & 255;
    return { text: hex2(v), tone: 0.8, info: `byte ${k} = 0x${hex2(v)}: bits ${8 * k}–${8 * k + 7} of ${fmt(row)}` };
  });

  return {
    "adj_slots.bin": {
      cols: 32,
      group: 8,
      cells: slot,
      note: `The list of Fig. 4.1: byte 0 = ${enc.bytes}, then ${enc.bytes} bytes of list, then zeros. The average list uses ${ADJ.avgListBytes.toFixed(1)} bytes, the longest ${ADJ.longest}.`,
    },
    "nav_codes.u8": { cols: 16, group: 0, cells: nav, note: "Two 4-bit pair codes per byte, the even pair in the low half." },
    "ref_sq2.u8": { cols: 16, group: 4, cells: ref, note: "2 bits per dimension, 4 dimensions per byte." },
    "sq8h.i8": { cols: 16, group: 0, cells: sq8h, note: "One signed byte per dimension: round(value / scale)." },
    "sq8rh.i8": { cols: 16, group: 0, cells: sq8rh, note: "One signed byte per dimension, in steps of scale / 254." },
    "id_map.u32": { cols: 4, group: 0, cells: id, note: `A little-endian uint32: database row ${fmt(row)}.` },
  };
}

const PREVIEWS = makePreviews();

// ---------- helpers

// left edges and rows for labels centred at x, pushed to a lower row when they would overlap
function placeLabels(items: { x: number; w: number }[], W: number, maxRows = 3): { left: number; row: number }[] {
  const ends: number[] = [];
  return items.map(({ x, w }) => {
    const left = clamp(x - w / 2, 0, Math.max(0, W - w));
    let row = 0;
    while (row < maxRows - 1 && ends[row] !== undefined && left < ends[row] + 5) row++;
    ends[row] = left + w;
    return { left, row };
  });
}

// the longest text that fits in `w` pixels at `cw` pixels per character
const fit = (options: string[], w: number, cw: number) => options.find((s) => s.length * cw <= w) ?? "";

// false until one frame after `go`, so the cells fade in
function useShown(go: boolean, reduced: boolean) {
  const [shown, setShown] = useState(false);
  useEffect(() => {
    if (!go || shown) return;
    if (reduced) {
      setShown(true);
      return;
    }
    let id = requestAnimationFrame(() => {
      id = requestAnimationFrame(() => setShown(true));
    });
    return () => cancelAnimationFrame(id);
  }, [go, reduced, shown]);
  return shown;
}

type ViewProps = {
  W: number;
  reduced: boolean;
  active: string;
  lit: (name: string) => boolean;
  onHover: (name: string | null) => void;
  onPick: (name: string) => void;
  onInfo: (info: ReactNode | null) => void;
};

function Band(props: { x: number; y: number; w: number; h: number; color: string; on: boolean; text: string }) {
  const { x, y, w, h, color, on, text } = props;
  return (
    <>
      <rect x={x} y={y} width={Math.max(1, w)} height={h} fill={on ? color : alpha(color, 0.13)} style={{ transition: "fill 0.2s" }} />
      {text && (
        <text x={x + w / 2} y={y + h / 2 + 3.6} textAnchor="middle" fontSize={10} fill={on ? T.paper2 : mix(color, T.ink, 0.25)} style={MONO}>
          {text}
        </text>
      )}
    </>
  );
}

// ---------- per vector: 292 squares, one per byte

function byteInfo(b: number): ReactNode {
  const part = partAt(b);
  const k = b - part.off;
  const what: Record<string, string> = {
    "adj_slots.bin": k === 0 ? "the length of the list in bytes" : "list bits, or zero after the list ends",
    "nav_codes.u8": `the 4-bit codes of pairs ${2 * k} and ${2 * k + 1}`,
    "ref_sq2.u8": "4 dimensions × 2 bits",
    "sq8h.i8": "one dimension as int8",
    "sq8rh.i8": "one dimension's int8 residual",
    "id_map.u32": `bits ${8 * k}–${8 * k + 7} of the database row`,
  };
  return (
    <>
      byte <b>{b}</b> of {RECORD} → <span style={{ color: part.color }}>{part.file}</span> byte {k} of {part.bytes}:{" "}
      {what[part.file]}
    </>
  );
}

function BarView(props: ViewProps & { go: boolean }) {
  const { W, go, reduced, active, lit, onHover, onPick, onInfo } = props;
  const svgRef = useRef<SVGSVGElement | null>(null);
  const lastByte = useRef(-1);
  const shown = useShown(go, reduced);
  const pitch = clamp(Math.floor((W + 1) / WORDS), 4, 13);
  const cs = pitch - 1;
  const barW = WORDS * pitch - 1;
  const bandY = 24;
  const bandH = 17;
  const barY = bandY + bandH + 2;
  const barH = 4 * pitch - 1;
  const tickY = barY + barH + 2;
  const tx = (b: number) => (b === 0 ? 0.5 : b === RECORD ? barW - 0.5 : (b / 4) * pitch - 0.5);
  const ticks = placeLabels(
    BOUNDS.map((b) => ({ x: tx(b), w: String(b).length * 6.1 })),
    barW,
  );
  const tickRows = Math.max(...ticks.map((t) => t.row)) + 1;
  const ghostY = tickY + 16 + (tickRows - 1) * 12 + 9;
  const ghostW = (DB_ROW / 4) * pitch - 1;
  const H = ghostY + 15;
  const dbLit = lit("database");
  const ghostOn = active === "database";

  const cells = useMemo(
    () =>
      PARTS.map((part) => {
        const out: ReactNode[] = [];
        for (let b = part.off; b < part.off + part.bytes; b++) {
          const col = b >> 2;
          out.push(
            <rect
              key={b}
              x={col * pitch}
              y={barY + (b & 3) * pitch}
              width={cs}
              height={cs}
              fill={part.color}
              style={{ opacity: shown ? 1 : 0, transition: reduced ? undefined : `opacity 0.45s ease-out ${col * 9}ms` }}
            />,
          );
        }
        return out;
      }),
    [pitch, cs, barY, shown, reduced],
  );

  const byteAt = (e: MouseEvent) => {
    const r = svgRef.current?.getBoundingClientRect();
    const x = e.clientX - (r?.left ?? 0);
    const y = e.clientY - (r?.top ?? 0) - barY;
    return clamp(Math.floor(x / pitch), 0, WORDS - 1) * 4 + clamp(Math.floor(y / pitch), 0, 3);
  };
  const ghostText = fit(
    [
      "the vector in the database: 256 B of float32, not part of the index",
      "database row: 256 B of float32, not in the index",
      "database row · 256 B",
    ],
    ghostW - 12,
    5.6,
  );

  return (
    <svg ref={svgRef} width={W} height={H} style={{ display: "block", overflow: "visible" }}>
      <text x={0} y={11} {...SEC_SVG}>
        {`One vector · ${RECORD} bytes`.toUpperCase()}
      </text>
      <text x={barW} y={11} textAnchor="end" fontSize={11} fill={T.ink3}>
        {W >= 520 ? "1 square = 1 byte, 4 per column" : "1 square = 1 byte"}
      </text>

      {PARTS.map((part, i) => {
        const x0 = (part.off / 4) * pitch;
        const w = (part.bytes / 4) * pitch - 1;
        const on = part.file === active;
        const text = fit([`${part.file} · ${part.bytes} B`, part.file, `${part.bytes} B`, String(part.bytes)], w - 4, 6.05);
        return (
          <g
            key={part.file}
            opacity={lit(part.file) ? 1 : 0.2}
            style={{ transition: "opacity 0.3s", cursor: "pointer" }}
            onMouseEnter={() => onHover(part.file)}
            onMouseLeave={() => onHover(null)}
            onClick={() => onPick(part.file)}
          >
            <Band x={x0} y={bandY} w={w} h={bandH} color={part.color} on={on} text={text} />
            {cells[i]}
          </g>
        );
      })}
      {PART_OF.has(active) &&
        (() => {
          const part = PART_OF.get(active)!;
          const x0 = (part.off / 4) * pitch;
          const w = (part.bytes / 4) * pitch - 1;
          return (
            <rect
              x={x0 - 1.5}
              y={barY - 1.5}
              width={w + 3}
              height={barH + 3}
              fill="none"
              stroke={T.ink}
              strokeWidth={1.2}
              pointerEvents="none"
              opacity={lit(active) ? 1 : 0.35}
            />
          );
        })()}
      <rect
        x={0}
        y={barY}
        width={barW}
        height={barH}
        fill="transparent"
        style={{ cursor: "pointer" }}
        onMouseMove={(e) => {
          const b = byteAt(e);
          if (b === lastByte.current) return;
          lastByte.current = b;
          onHover(partAt(b).file);
          onInfo(byteInfo(b));
        }}
        onMouseLeave={() => {
          lastByte.current = -1;
          onHover(null);
          onInfo(null);
        }}
        onClick={(e) => onPick(partAt(byteAt(e)).file)}
      />

      {BOUNDS.map((b, i) => {
        const { left, row } = ticks[i];
        const x = tx(b);
        return (
          <g key={b}>
            <line x1={x} x2={x} y1={tickY} y2={tickY + 5 + row * 12} stroke={T.ink4} strokeWidth={1} />
            <text x={left} y={tickY + 15 + row * 12} fontSize={10} fill={T.ink3} style={MONO}>
              {b}
            </text>
          </g>
        );
      })}

      <g
        opacity={dbLit ? 1 : 0.4}
        style={{ cursor: "pointer", transition: "opacity 0.3s" }}
        onMouseEnter={() => onHover("database")}
        onMouseLeave={() => onHover(null)}
        onClick={() => onPick("database")}
      >
        <rect
          x={0.5}
          y={ghostY + 0.5}
          width={ghostW - 1}
          height={12}
          fill={alpha(T.red, ghostOn ? 0.16 : 0.05)}
          stroke={alpha(T.red, ghostOn ? 0.9 : 0.55)}
          strokeDasharray="3 2"
        />
        <text x={6} y={ghostY + 10} fontSize={10} fill={mix(T.red, T.ink, 0.3)}>
          {ghostText}
        </text>
      </g>
    </svg>
  );
}

// ---------- whole index: 584 squares of 10 MB

function IndexView(props: ViewProps) {
  const { W, reduced, active, lit, onHover, onPick, onInfo } = props;
  const svgRef = useRef<SVGSVGElement | null>(null);
  const lastSquare = useRef(-1);
  const shown = useShown(true, reduced);
  const wide = W >= 700;
  const sideW = 272;
  const avail = wide ? W - sideW - 32 : W;
  const p = clamp(Math.floor((avail + 1) / GRID_COLS), 6, 16);
  const cs = p - 1;
  const gw = GRID_COLS * p - 1;
  const gh = GRID_ROWS * p - 1;
  const bandY = 24;
  const bandH = 17;
  const gy = bandY + bandH + 2;
  const H = gy + gh + 2;

  const squares = useMemo(
    () =>
      PARTS.map((part, i) => {
        const out: ReactNode[] = [];
        for (let k = SQ_START[i]; k < SQ_START[i] + SQ[i]; k++) {
          const col = Math.floor(k / GRID_ROWS);
          out.push(
            <rect
              key={k}
              x={col * p}
              y={gy + (k % GRID_ROWS) * p}
              width={cs}
              height={cs}
              fill={part.color}
              style={{ opacity: shown ? 1 : 0, transition: reduced ? undefined : `opacity 0.4s ease-out ${col * 16}ms` }}
            />,
          );
        }
        return out;
      }),
    [p, cs, gy, shown, reduced],
  );

  const block = (i: number) => {
    const c0 = Math.floor(SQ_START[i] / GRID_ROWS);
    const ncols = Math.ceil(SQ[i] / GRID_ROWS);
    return { x: c0 * p, w: ncols * p - 1, h: Math.min(GRID_ROWS, SQ[i]) * p - 1 };
  };
  const squareAt = (e: MouseEvent) => {
    const r = svgRef.current?.getBoundingClientRect();
    const col = clamp(Math.floor((e.clientX - (r?.left ?? 0)) / p), 0, GRID_COLS - 1);
    const row = clamp(Math.floor((e.clientY - (r?.top ?? 0) - gy) / p), 0, GRID_ROWS - 1);
    return col * GRID_ROWS + row;
  };
  const activeIdx = PARTS.findIndex((q) => q.file === active);

  const list = (
    <div style={{ width: wide ? sideW : "100%", fontFamily: "var(--sans)" }}>
      {wide ? (
        <>
          <div style={SEC}>Index files · {fileSize(INDEX_BYTES)}</div>
          <div style={{ marginTop: 4 }}>
            {BIG.map((f) => (
              <FileButton key={f} name={f} size={fileSize(FILE.get(f)?.bytes ?? 0)} row active={active === f} lit={lit(f)} onHover={onHover} onPick={onPick} />
            ))}
          </div>
          <div style={{ ...SEC, marginTop: 12 }}>Small files · {fmt(SMALL_BYTES)} B</div>
          <div style={{ marginTop: 4 }}>
            {SMALL.map((f) => (
              <FileButton key={f} name={f} size={`${fmt(FILE.get(f)?.bytes ?? 0)} B`} row active={active === f} lit={lit(f)} onHover={onHover} onPick={onPick} />
            ))}
          </div>
          <div style={{ fontSize: 12, color: T.ink3, margin: "4px 6px 0", lineHeight: 1.4 }}>
            Together 1/{fmt(Math.round(SQUARE / SMALL_BYTES))} of one square, too small to draw.
          </div>
          <div style={{ ...SEC, marginTop: 12 }}>Not part of the index</div>
          <div style={{ marginTop: 4 }}>
            <FileButton name="database" size={fileSize(DATABASE.bytes)} row active={active === "database"} lit={lit("database")} onHover={onHover} onPick={onPick} />
          </div>
        </>
      ) : (
        <>
          <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
            {[...BIG, ...SMALL, "database"].map((f) => {
              const bytes = FILE.get(f)?.bytes ?? 0;
              return (
                <FileButton
                  key={f}
                  name={f}
                  size={SMALL.includes(f) ? `${fmt(bytes)} B` : fileSize(bytes)}
                  active={active === f}
                  lit={lit(f)}
                  onHover={onHover}
                  onPick={onPick}
                />
              );
            })}
          </div>
          <div style={{ fontSize: 12, color: T.ink3, marginTop: 8, lineHeight: 1.4 }}>
            The four small files together: {fmt(SMALL_BYTES)} B, 1/{fmt(Math.round(SQUARE / SMALL_BYTES))} of one square. The database
            is not part of the index.
          </div>
        </>
      )}
    </div>
  );

  return (
    <div style={{ display: "flex", flexDirection: wide ? "row" : "column", gap: wide ? 32 : 12, alignItems: "flex-start" }}>
      <svg ref={svgRef} width={gw} height={H} style={{ display: "block", overflow: "visible", flex: "none" }}>
        <text x={0} y={11} {...SEC_SVG}>
          {`The whole index · ${fileSize(INDEX_BYTES)}`.toUpperCase()}
        </text>
        <text x={gw} y={11} textAnchor="end" fontSize={11} fill={T.ink3}>
          1 square = 10 MB
        </text>
        {PARTS.map((part, i) => {
          const bk = block(i);
          const size = fileSize(part.bytes * VECTORS);
          const text = fit([`${part.file} · ${size}`, part.file, size], bk.w - 4, 6.05);
          return (
            <g
              key={part.file}
              opacity={lit(part.file) ? 1 : 0.2}
              style={{ transition: "opacity 0.3s", cursor: "pointer" }}
              onMouseEnter={() => onHover(part.file)}
              onMouseLeave={() => onHover(null)}
              onClick={() => onPick(part.file)}
            >
              <Band x={bk.x} y={bandY} w={bk.w} h={bandH} color={part.color} on={part.file === active} text={text} />
              {squares[i]}
            </g>
          );
        })}
        {activeIdx >= 0 &&
          (() => {
            const bk = block(activeIdx);
            return (
              <rect
                x={bk.x - 1.5}
                y={gy - 1.5}
                width={bk.w + 3}
                height={bk.h + 3}
                fill="none"
                stroke={T.ink}
                strokeWidth={1.2}
                pointerEvents="none"
                opacity={lit(active) ? 1 : 0.35}
              />
            );
          })()}
        <rect
          x={0}
          y={gy}
          width={gw}
          height={gh}
          fill="transparent"
          style={{ cursor: "pointer" }}
          onMouseMove={(e) => {
            const k = squareAt(e);
            if (k === lastSquare.current) return;
            lastSquare.current = k;
            if (k >= SQ_TOTAL) {
              onHover(null);
              onInfo(null);
              return;
            }
            const part = PARTS[partOfSquare(k)];
            onHover(part.file);
            onInfo(
              <>
                square <b>{k + 1}</b> of {SQ_TOTAL} → <span style={{ color: part.color }}>{part.file}</span>: 10,000,000 B ={" "}
                <b>{fmt(SQUARE / part.bytes)}</b> {part.unit}
              </>,
            );
          }}
          onMouseLeave={() => {
            lastSquare.current = -1;
            onHover(null);
            onInfo(null);
          }}
          onClick={(e) => {
            const k = squareAt(e);
            if (k < SQ_TOTAL) onPick(PARTS[partOfSquare(k)].file);
          }}
        />
      </svg>
      {list}
    </div>
  );
}

// ---------- shared bits

function FileButton(props: {
  name: string;
  size: string;
  row?: boolean;
  active: boolean;
  lit: boolean;
  onHover: (name: string | null) => void;
  onPick: (name: string) => void;
}) {
  const { name, size, row, active, lit, onHover, onPick } = props;
  const base: CSSProperties = {
    appearance: "none",
    font: "inherit",
    fontSize: 12,
    color: T.ink2,
    cursor: "pointer",
    opacity: lit ? 1 : 0.35,
    transition: "opacity 0.3s, background 0.15s, border-color 0.15s",
    background: active ? T.paper3 : "transparent",
  };
  const style: CSSProperties = row
    ? { ...base, display: "grid", gridTemplateColumns: "10px 1fr auto", alignItems: "center", gap: 8, width: "100%", padding: "3px 6px", border: 0, borderRadius: 3, textAlign: "left" }
    : { ...base, display: "inline-flex", alignItems: "center", gap: 6, padding: "3px 8px", border: `1px solid ${active ? T.ink3 : T.line}`, borderRadius: 3 };
  return (
    <button
      type="button"
      style={style}
      onMouseEnter={() => onHover(name)}
      onMouseLeave={() => onHover(null)}
      onFocus={() => onHover(name)}
      onBlur={() => onHover(null)}
      onClick={() => onPick(name)}
    >
      <span style={{ width: 9, height: 9, background: fileColor(name), display: "inline-block" }} />
      <span style={{ ...MONO, color: T.ink }}>{name === "database" ? "database rows" : name}</span>
      <span style={{ ...MONO, color: T.ink3, textAlign: "right" }}>{size}</span>
    </button>
  );
}

function PreviewView({ name, width }: { name: string; width: number }) {
  const [info, setInfo] = useState<string | null>(null);
  const pv = PREVIEWS[name];
  const color = fileColor(name);
  const gg = 3;
  const groups = pv.group ? pv.cols / pv.group - 1 : 0;
  const pitch = Math.max(5, Math.min(18, Math.floor((width + 1 - groups * gg) / pv.cols)));
  const cs = pitch - 1;
  const rows = Math.ceil(pv.cells.length / pv.cols);
  const xOf = (c: number) => c * pitch + (pv.group ? Math.floor(c / pv.group) * gg : 0);
  const w = xOf(pv.cols - 1) + cs;
  const h = rows * pitch - 1;
  const maxLen = Math.max(...pv.cells.map((c) => c.text.length));
  const font = Math.min(9.5, (cs - 3) / (maxLen * 0.62));
  return (
    <div>
      <div style={SEC}>
        Example bytes · {pv.cells.length === 64 && name === "ref_sq2.u8" ? "64 × 2 bits" : `${pv.cells.length} B`}
      </div>
      <svg width={w} height={h} style={{ display: "block", marginTop: 7 }} onMouseLeave={() => setInfo(null)}>
        {pv.cells.map((c, i) => {
          const x = xOf(i % pv.cols);
          const y = Math.floor(i / pv.cols) * pitch;
          return (
            <g key={i} onMouseEnter={() => setInfo(c.info)}>
              {c.empty ? (
                <rect x={x + 0.5} y={y + 0.5} width={cs - 1} height={cs - 1} fill={T.paper2} stroke={T.line2} />
              ) : (
                <rect x={x} y={y} width={cs} height={cs} fill={mix(T.paper2, color, c.tone)} />
              )}
              {font >= 6.5 && !c.empty && (
                <text x={x + cs / 2} y={y + cs / 2 + font * 0.36} textAnchor="middle" fontSize={font} fill={c.tone > 0.5 ? T.paper2 : T.ink2} style={MONO}>
                  {c.text}
                </text>
              )}
            </g>
          );
        })}
      </svg>
      <div className="readout" style={{ fontSize: 11.5, marginTop: 7, minHeight: 34, lineHeight: 1.45 }}>
        {info ?? <span style={{ fontFamily: "var(--sans)", fontSize: 12.5, color: T.ink3 }}>{pv.note}</span>}
      </div>
    </div>
  );
}

function Details({ name, W }: { name: string; W: number }) {
  const f = FILE.get(name);
  if (!f) return null;
  const part = PART_OF.get(name);
  const color = fileColor(name);
  const wide = W >= 700;
  const previewW = wide ? 300 : Math.min(W, 340);
  const rows: [string, ReactNode][] = [
    ["What", f.what],
    ["Why", f.why],
    ["Read", f.when],
    ["Per query", perQuery(name)],
  ];
  return (
    <div
      style={{
        display: "grid",
        gridTemplateColumns: wide && part ? `minmax(0, 1fr) ${previewW}px` : "minmax(0, 1fr)",
        gap: wide ? "0 36px" : "16px 0",
        minHeight: wide ? 178 : undefined,
        fontFamily: "var(--sans)",
      }}
    >
      <div>
        <div style={{ display: "flex", flexWrap: "wrap", alignItems: "baseline", gap: "2px 10px" }}>
          <span style={{ width: 10, height: 10, background: color, display: "inline-block", alignSelf: "center" }} />
          <span style={{ ...MONO, fontSize: 13.5, color: mix(color, T.ink, 0.2), fontWeight: 500 }}>
            {name === "database" ? "database rows (float32)" : name}
          </span>
          {part && <span style={{ fontSize: 13, color: T.ink2 }}>{part.label}</span>}
          <span style={{ ...MONO, fontSize: 12, color: T.ink3, marginLeft: wide ? "auto" : 0 }}>{sizeLine(name)}</span>
        </div>
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "78px minmax(0, 1fr)",
            gap: "5px 12px",
            marginTop: 10,
            fontSize: 13,
            lineHeight: 1.45,
            color: T.ink2,
          }}
        >
          {rows.map(([k, v]) => (
            <div key={k} style={{ display: "contents" }}>
              <span style={{ fontSize: 12, color: T.ink3, paddingTop: 1 }}>{k}</span>
              <span style={k === "Per query" ? { ...MONO, fontSize: 12.5 } : undefined}>{v}</span>
            </div>
          ))}
        </div>
      </div>
      {part && <PreviewView key={name} name={name} width={previewW} />}
    </div>
  );
}

// ---------- main

export default function DiskFigure({ n }: { n: string }) {
  const [wRef, W] = useWidth<HTMLDivElement>(960);
  const [viewRef, inView] = useInView<HTMLDivElement>({ margin: "0px 0px -15% 0px" });
  const reduced = usePrefersReducedMotion();
  const [view, setView] = useState<View>("vector");
  const [step, setStep] = useState<Step>("all");
  const [pin, setPin] = useState("adj_slots.bin");
  const [hover, setHover] = useState<string | null>(null);
  const [info, setInfo] = useState<ReactNode | null>(null);
  const active = hover ?? pin;
  const lit = (name: string) => step === "all" || STEP[step].files.includes(name);

  const pickStep = (s: Step) => {
    setStep(s);
    if (s !== "all") setPin(STEP[s].main);
  };
  const switchView = (v: View) => {
    setView(v);
    setHover(null);
    setInfo(null);
  };

  let status: ReactNode;
  if (info) status = info;
  else if (step === 1)
    status = (
      <>
        Step 1 reads <b>meta.bin</b> once: <b>{fmt(PERQ["meta.bin"])} B</b>, the same for every query
        {view === "vector" ? ", and none of the 292 bytes per vector." : "."}
      </>
    );
  else if (step !== "all") {
    const s = STEP[step];
    const sum = s.parts.reduce((a, [, v]) => a + v, 0);
    status = (
      <>
        {s.title} reads{" "}
        {s.parts.map(([k, v], i) => (
          <span key={k}>
            {i > 0 && " + "}
            {k} <b>{fmt(v)} B</b>
          </span>
        ))}
        {s.parts.length > 1 && (
          <>
            {" "}
            = <b>{fmt(sum)} B</b>
          </>
        )}{" "}
        per query at L = {L_REF}.
      </>
    );
  } else
    status = (
      <>
        One query at L = {L_REF} reads <b>{fmt(QUERY_TOTAL)} B</b> in all. Pick a step to see which files they come from.
      </>
    );

  const viewProps: ViewProps = { W, reduced, active, lit, onHover: setHover, onPick: setPin, onInfo: setInfo };

  return (
    <Figure
      n={n}
      title="292 bytes per vector"
      hint="hover or click a part"
      caption={
        <>
          Every vector costs {RECORD} bytes in six files: {fileSize(INDEX_BYTES)} for 20,000,000 vectors. Hover over or click a
          part to see what it holds, why it is there and when a query reads it; pick a query step to keep only what that step
          reads (bytes per query measured at L = {L_REF}, the cheapest width).
        </>
      }
      controls={
        <>
          <Seg value={view} onChange={switchView} options={VIEW_OPTS} />
          <Seg label="Read in step" value={step} onChange={pickStep} options={STEP_OPTS} />
        </>
      }
    >
      <div ref={wRef}>
        <div ref={viewRef}>
          {view === "vector" ? (
            <>
              <BarView {...viewProps} go={inView} />
              <div style={{ display: "flex", flexWrap: "wrap", gap: 6, marginTop: 10 }}>
                {PARTS.map((p) => (
                  <FileButton
                    key={p.file}
                    name={p.file}
                    size={`${p.bytes} B`}
                    active={active === p.file}
                    lit={lit(p.file)}
                    onHover={setHover}
                    onPick={setPin}
                  />
                ))}
              </div>
            </>
          ) : (
            <IndexView {...viewProps} />
          )}
          <div className="readout" style={{ display: "block", marginTop: 12, minHeight: W < 640 ? 38 : 19, lineHeight: 1.5 }}>
            {status}
          </div>
          <div style={{ height: 1, background: T.line, margin: "12px 0 14px" }} />
          <Details name={active} W={W} />
        </div>
      </div>
    </Figure>
  );
}
