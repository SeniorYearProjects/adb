import { memo, useCallback, useEffect, useMemo, useState, type ReactNode } from "react";
import { Figure } from "../components/Figure";
import { Button, PlayButton, Readout, Seg, Spacer } from "../components/controls";
import { ADJ, GAP_EXAMPLE } from "../data/real";
import { bin, clamp, fmt } from "../lib/format";
import { useInView, usePrefersReducedMotion, useRaf, useTween, useWidth } from "../lib/hooks";
import { decodeList, encodeList } from "../lib/huffman";
import { rng } from "../lib/rng";
import { T, alpha } from "../lib/theme";
import { MONO } from "./DiskFigure.files";
import { classColor, payloadColor } from "./GapFigure.classes";

const NODE = GAP_EXAMPLE.node;
const LENGTHS = GAP_EXAMPLE.lengths;
const SLOT = ADJ.slotBytes; // 128
const SLOT_DATA = SLOT - 1; // byte 0 holds the length
const RANDOM_SEED = 7;

type Field = {
  i: number;
  kind: "header" | "gap";
  start: number;
  len: number;
  labelLen: number;
  bits: string;
  name: string; // header: "degree" / "above"
  value: number; // header value or gap
  dir: "up" | "down" | null;
  id: number;
  prev: number;
  cls: number;
};

type ModeData = {
  fields: Field[];
  totalBits: number;
  nbytes: number;
  hex: string;
  ids: number[];
  decoded: number[];
  matches: number;
  dmax: number;
  drop: number;
  above: number;
  below: number;
};

function realIds(): number[] {
  let a = NODE;
  const up = GAP_EXAMPLE.gapsUp.map((g) => (a += g));
  let b = NODE;
  const down = GAP_EXAMPLE.gapsDown.map((g) => (b -= g));
  return [...up, ...down];
}

function randomIds(): number[] {
  const r = rng(RANDOM_SEED);
  const s = new Set<number>();
  while (s.size < 48) {
    const v = Math.floor(r() * 20_000_000);
    if (v !== NODE) s.add(v);
  }
  return [...s];
}

function build(nbrs: number[]): ModeData {
  const enc = encodeList(NODE, nbrs, LENGTHS);
  const fields: Field[] = [];
  let off = 0;
  let ku = 0;
  let kd = 0;
  enc.fields.forEach((f, i) => {
    if (f.kind === "header") {
      fields.push({
        i,
        kind: "header",
        start: off,
        len: f.bits.length,
        labelLen: f.bits.length,
        bits: f.bits,
        name: f.label,
        value: parseInt(f.bits, 2),
        dir: null,
        id: 0,
        prev: 0,
        cls: 0,
      });
      off += f.bits.length;
      return;
    }
    let prev: number;
    if (f.dir === "up") prev = ku ? enc.up[ku - 1] : NODE;
    else prev = kd ? enc.down[kd - 1] : NODE;
    if (f.dir === "up") ku++;
    else kd++;
    const bits = f.label + f.payload;
    fields.push({
      i,
      kind: "gap",
      start: off,
      len: bits.length,
      labelLen: f.label.length,
      bits,
      name: "gap",
      value: f.gap,
      dir: f.dir,
      id: f.id,
      prev,
      cls: f.cls,
    });
    off += bits.length;
  });
  const ids = [...enc.up, ...enc.down];
  const decoded = decodeList(enc.bits, NODE, LENGTHS);
  const matches = ids.filter((v, i) => decoded[i] === v).length;
  const dmax = Math.max(...ids.map((v) => Math.abs(v - NODE)));
  let drop = 0;
  if (enc.bytes > SLOT_DATA) {
    for (drop = 1; drop < nbrs.length; drop++) {
      if (encodeList(NODE, nbrs.slice(0, nbrs.length - drop), LENGTHS).bytes <= SLOT_DATA) break;
    }
  }
  return {
    fields,
    totalBits: enc.totalBits,
    nbytes: enc.bytes,
    hex: enc.hex,
    ids,
    decoded,
    matches,
    dmax,
    drop,
    above: enc.up.length,
    below: enc.down.length,
  };
}

let DATA: { real: ModeData; random: ModeData } | null = null;
function getData() {
  if (!DATA) DATA = { real: build(realIds()), random: build(randomIds()) };
  return DATA;
}

type Mode = "real" | "random";

// ---------- bit stream geometry

type Geo = {
  W: number;
  perRow: number;
  left: number;
  cw: number;
  pitchY: number;
  digits: boolean;
  font: number;
  rows: number;
  x: (bit: number) => number;
  y: (bit: number) => number;
};

function bitGeo(W: number, totalBits: number, nbytes: number): Geo {
  const perRow = W >= 640 ? 64 : 32;
  const left = W >= 640 ? 34 : 26;
  const groups = perRow / 8;
  const cw = Math.max(4, Math.floor((W - left - (perRow - 1) - (groups - 1) * 2) / perRow));
  const pitchY = cw + 4;
  const rows = Math.ceil((nbytes * 8) / perRow);
  const x = (bit: number) => {
    const c = bit % perRow;
    return left + c * (cw + 1) + Math.floor(c / 8) * 2;
  };
  const y = (bit: number) => Math.floor(bit / perRow) * pitchY;
  return { W, perRow, left, cw, pitchY, digits: cw >= 9, font: Math.min(10, cw - 2.5), rows, x, y };
}

// pieces of a run of bits [a, b) that sit on the same row
function rowPieces(geo: Geo, a: number, b: number): { x0: number; x1: number; y: number }[] {
  const out: { x0: number; x1: number; y: number }[] = [];
  let s = a;
  while (s < b) {
    const rowEnd = (Math.floor(s / geo.perRow) + 1) * geo.perRow;
    const e = Math.min(b, rowEnd);
    out.push({ x0: geo.x(s), x1: geo.x(e - 1) + geo.cw, y: geo.y(s) });
    s = e;
  }
  return out;
}

const fieldColor = (f: Field, inLabel: boolean) =>
  f.kind === "header" ? (f.name === "degree" ? T.ink2 : T.ink3) : inLabel ? classColor(f.cls) : payloadColor(f.cls);

const FieldCells = memo(function FieldCells(props: {
  f: Field;
  geo: Geo;
  written: number;
  state: "normal" | "dim" | "active";
  decoded: boolean;
  onEnter: (i: number) => void;
  onPick: (i: number) => void;
}) {
  const { f, geo, written, state, decoded, onEnter, onPick } = props;
  const cells: ReactNode[] = [];
  for (let b = 0; b < f.len; b++) {
    const g = f.start + b;
    const x = geo.x(g);
    const y = geo.y(g);
    if (b >= written) {
      cells.push(<rect key={b} x={x + 0.5} y={y + 0.5} width={geo.cw - 1} height={geo.cw - 1} fill="none" stroke={T.line} strokeWidth={1} />);
      continue;
    }
    const inLabel = b < f.labelLen;
    const fill = fieldColor(f, inLabel);
    const dark = f.kind === "header" || inLabel;
    cells.push(
      <g key={b}>
        <rect x={x} y={y} width={geo.cw} height={geo.cw} fill={fill} />
        {geo.digits && (
          <text x={x + geo.cw / 2} y={y + geo.cw / 2 + geo.font * 0.36} textAnchor="middle" fontSize={geo.font} fill={dark ? T.paper2 : T.ink2} style={MONO}>
            {f.bits[b]}
          </text>
        )}
      </g>,
    );
  }
  const pieces = rowPieces(geo, f.start, f.start + Math.min(written, f.len));
  const under = f.kind === "header" ? T.ink3 : decoded ? T.green : classColor(f.cls);
  return (
    <g
      opacity={state === "dim" ? 0.26 : 1}
      onMouseEnter={() => onEnter(f.i)}
      onClick={() => onPick(f.i)}
      style={{ cursor: "pointer", transition: "opacity 0.25s" }}
    >
      {cells}
      {pieces.map((p, k) => (
        <rect key={`u${k}`} x={p.x0 + 1.5} y={p.y + geo.cw + 1} width={Math.max(1, p.x1 - p.x0 - 3)} height={1.6} fill={under} />
      ))}
      {state === "active" &&
        pieces.map((p, k) => (
          <rect key={`o${k}`} x={p.x0 - 1.5} y={p.y - 1.5} width={p.x1 - p.x0 + 3} height={geo.cw + 3} fill="none" stroke={T.ink} strokeWidth={1.2} />
        ))}
    </g>
  );
});

// ---------- chips

type ChipItem =
  | { kind: "label"; text: string; x: number; y: number; w: number }
  | { kind: "chip"; f: Field; text: string; x: number; y: number; w: number };

function chipLayout(W: number, data: ModeData): { items: ChipItem[]; height: number } {
  const items: ChipItem[] = [];
  const H = 19;
  const lineH = 25;
  let x = 0;
  let y = 0;
  const place = (w: number) => {
    if (x > 0 && x + w > W) {
      x = 0;
      y += lineH;
    }
    const at = { x, y };
    x += w;
    return at;
  };
  const label = (text: string) => {
    const w = text.length * 7.6 + 10;
    const at = place(w);
    items.push({ kind: "label", text, x: at.x, y: at.y, w });
  };
  const chip = (f: Field, text: string) => {
    const w = text.length * 6.3 + 11;
    const at = place(w + 3);
    items.push({ kind: "chip", f, text, x: at.x, y: at.y, w });
  };
  const fs = data.fields;
  label("header");
  chip(fs[0], String(fs[0].value));
  chip(fs[1], String(fs[1].value));
  x += 8;
  label(`above · ${data.above}`);
  fs.filter((f) => f.dir === "up").forEach((f) => chip(f, fmt(f.value)));
  x = 0;
  y += lineH;
  label(`below · ${data.below}`);
  fs.filter((f) => f.dir === "down").forEach((f) => chip(f, fmt(f.value)));
  return { items, height: y + H + 2 };
}

// ---------- the explanation line for one field

function Breakdown({ f, sweep }: { f: Field; sweep: "encode" | "decode" | null }) {
  if (f.kind === "header") {
    return (
      <>
        header: <b>{f.name === "degree" ? `${f.value} neighbours` : `${f.value} above the node`}</b> ={" "}
        <span style={{ color: T.ink2, fontWeight: 500 }}>{f.bits}</span> (6 bits). Degree and count above, 12 bits in
        all.
      </>
    );
  }
  const digits = f.value.toString(2);
  const label = f.bits.slice(0, f.labelLen);
  const payload = f.bits.slice(f.labelLen);
  const cc = classColor(f.cls);
  const pc = payloadColor(f.cls);
  const sign = f.dir === "up" ? "+" : "−";
  if (sweep === "decode") {
    return (
      <>
        read label <span style={{ color: cc, fontWeight: 500 }}>{label}</span> → class {f.cls} → read {f.cls - 1} more bits{" "}
        <span style={{ color: T.ink2, background: alpha(pc, 0.6) }}>{payload || "(none)"}</span> → gap 1{payload} ={" "}
        <b>{fmt(f.value)}</b> → {fmt(f.prev)} {sign} {fmt(f.value)} = <b>{fmt(f.id)}</b>
      </>
    );
  }
  return (
    <>
      gap <b>{fmt(f.value)}</b> = <span style={{ color: T.ink4 }}>1</span>
      {digits.slice(1)} ({digits.length} digit{digits.length > 1 ? "s" : ""}) → class {f.cls} → label{" "}
      <span style={{ color: cc, fontWeight: 500 }}>{label}</span> ({label.length} bits) +{" "}
      <span style={{ color: T.ink2, background: alpha(pc, 0.6) }}>{payload || "nothing"}</span> ({payload.length} bit
      {payload.length === 1 ? "" : "s"}) = <b>{f.len} bits</b>
      <span style={{ color: T.ink3 }}>
        {" "}
        · neighbour {fmt(f.id)} = {fmt(f.prev)} {sign} {fmt(f.value)}
      </span>
    </>
  );
}

// ---------- main

export default function GapFigure({ n }: { n: string }) {
  const D = getData();
  const [mode, setMode] = useState<Mode>("real");
  const data = D[mode];
  const [wRef, W] = useWidth<HTMLDivElement>(960);
  const [viewRef, inView] = useInView<HTMLDivElement>({ margin: "0px 0px -20% 0px" });
  const reduced = usePrefersReducedMotion();

  const defaultSel = (m: Mode) => {
    const fs = D[m].fields;
    if (m === "real") return fs.findIndex((f) => f.kind === "gap" && f.value === 700);
    return 2;
  };
  const [sel, setSel] = useState(() => defaultSel("real"));
  const [hover, setHover] = useState<number | null>(null);
  const [hoverByte, setHoverByte] = useState<number | null>(null);
  // starts as an empty stream that writes itself once it scrolls into view
  const [sweep, setSweep] = useState<"encode" | "decode" | null>("encode");
  const [cur, setCur] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [decodedAll, setDecodedAll] = useState(false);

  const total = data.totalBits;
  const speed = total / clamp(total / 150, 3.2, 6);

  const startEncode = () => {
    setSweep("encode");
    setCur(0);
    setDecodedAll(false);
    setPlaying(true);
  };

  useEffect(() => {
    if (!inView) return;
    if (reduced) {
      setSweep(null);
      setPlaying(false);
    } else startEncode();
  }, [inView, reduced]); // eslint-disable-line react-hooks/exhaustive-deps

  useRaf(playing, (dt) => {
    const next = cur + dt * speed;
    if (next < total) {
      setCur(next);
      return;
    }
    setCur(total);
    setPlaying(false);
    if (sweep === "decode") setDecodedAll(true);
    setSweep(null);
  });

  const switchMode = (m: Mode) => {
    setMode(m);
    setSweep(null);
    setPlaying(false);
    setDecodedAll(false);
    setHover(null);
    setHoverByte(null);
    setSel(defaultSel(m));
  };

  // ---- what is written / decoded / highlighted
  const fields = data.fields;
  const writtenBits = sweep === "encode" ? Math.floor(cur) : total;
  const sweepField = sweep ? fields.find((f) => cur >= f.start && cur < f.start + f.len) ?? fields[fields.length - 1] : null;
  const decodedUpTo = sweep === "decode" ? cur : decodedAll ? total : -1; // fields ending at or before this are decoded
  const isDecoded = (f: Field) => decodedUpTo >= f.start + f.len;

  const byteFields = (b: number) => fields.filter((f) => f.start < (b + 1) * 8 && f.start + f.len > b * 8).map((f) => f.i);
  let active: Set<number>;
  let focus: Field;
  if (hoverByte !== null && hoverByte >= 1) {
    active = new Set(byteFields(hoverByte - 1));
    focus = fields[[...active][0] ?? sel];
  } else if (hover !== null) {
    active = new Set([hover]);
    focus = fields[hover];
  } else if (sweepField) {
    active = new Set([sweepField.i]);
    focus = sweepField;
  } else {
    active = new Set([sel]);
    focus = fields[sel];
  }
  const anyActive = active.size > 0;

  // ---- layout
  const narrow = W < 640;
  const geo = useMemo(() => bitGeo(W, data.totalBits, data.nbytes), [W, data]);
  const chips = useMemo(() => chipLayout(W, data), [W, data]);
  const dmaxT = useTween(data.dmax, 700);

  const onEnter = useCallback((i: number) => setHover(i), []);
  const onPick = useCallback((i: number) => setSel(i), []);

  // number line
  const lineH = 74;
  const axisY = 42;
  const xC = W / 2;
  const half = W / 2 - 14;
  const F = Math.log10(1 + dmaxT) * 1.03;
  const X = (d: number) => xC + ((Math.sign(d) * Math.log10(1 + Math.abs(d))) / F) * half;
  const decades = [1, 2, 3, 4, 5, 6, 7].filter((e) => e <= F - 0.15 && (!narrow || e % 2 === 0));
  const decadeLabel = (e: number) => (e >= 6 ? `${10 ** (e - 6)}M` : e >= 3 ? `${10 ** (e - 3)}k` : String(10 ** e));

  // slot grid
  const slotW = narrow ? W : Math.min(16 * 27, Math.round(W * 0.46));
  const sc = Math.floor((slotW - 15) / 16);
  const sh = Math.max(14, Math.min(19, sc - 6));
  const slotBytes = Math.max(SLOT, 1 + data.nbytes);
  const slotRows = Math.ceil(slotBytes / 16);
  const bytesWritten = sweep === "encode" ? Math.ceil(writtenBits / 8) : data.nbytes;
  const focusBytes = new Set<number>();
  active.forEach((i) => {
    const f = fields[i];
    for (let b = Math.floor(f.start / 8); b <= Math.floor((f.start + f.len - 1) / 8); b++) focusBytes.add(b + 1);
  });
  const overflow = data.nbytes > SLOT_DATA;

  // comparison bars
  const barMax = 200;
  const plainBytes = 48 * 4;

  const hexByte = (b: number) => data.hex.slice(2 * (b - 1), 2 * b);

  const bitsShown = Math.min(writtenBits, total);
  const counter =
    sweep === "encode" ? (
      <>
        <b>{fmt(bitsShown)}</b> bits → <b>{Math.ceil(bitsShown / 8)}</b> bytes
      </>
    ) : (
      <>
        <b>{fmt(total)}</b> bits → <b>{data.nbytes}</b> bytes
      </>
    );

  const decodeNote =
    sweep === "decode" ? (
      <span style={{ color: T.ink2 }}>
        decoding… {fields.filter((f) => f.kind === "gap" && isDecoded(f)).length} of 48 IDs read
      </span>
    ) : decodedAll ? (
      <span style={{ color: T.green }}>
        decoded {data.decoded.length} IDs: all {data.matches} match the list
      </span>
    ) : (
      <span style={{ color: T.ink3 }}>Decode reads the bits back with the same 26 label lengths.</span>
    );

  let slotByteInfo: ReactNode = null;
  if (hoverByte !== null) {
    if (hoverByte === 0) slotByteInfo = <>slot byte 0 = 0x{data.nbytes.toString(16).padStart(2, "0")} = {data.nbytes}: the list's length in bytes</>;
    else if (hoverByte <= data.nbytes) {
      const h = hexByte(hoverByte);
      slotByteInfo = (
        <>
          slot byte {hoverByte} = 0x{h} = {bin(parseInt(h, 16), 8)} · stream bits {(hoverByte - 1) * 8}–{hoverByte * 8 - 1}
          {hoverByte === data.nbytes && data.totalBits % 8 ? ` (last ${8 - (data.totalBits % 8)} bits are padding)` : ""}
        </>
      );
    } else slotByteInfo = <>slot byte {hoverByte}: unused, zero</>;
  }

  return (
    <Figure
      n={n}
      title="One neighbour list, bit by bit"
      hint="hover a gap, a bit or a byte"
      controls={
        <>
          <PlayButton
            playing={playing && sweep === "encode"}
            label={["Encode", "Pause"]}
            onToggle={() => {
              if (sweep === "encode" && playing) setPlaying(false);
              else if (sweep === "encode" && cur < total) setPlaying(true);
              else startEncode();
            }}
          />
          <Button
            onClick={() => {
              setSweep("decode");
              setCur(0);
              setDecodedAll(false);
              setPlaying(true);
            }}
          >
            Decode
          </Button>
          <Seg
            value={mode}
            onChange={switchMode}
            options={[
              { value: "real", label: "Renumbered IDs" },
              { value: "random", label: "Random IDs" },
            ]}
          />
          <Spacer />
          <Readout>{counter}</Readout>
        </>
      }
      caption={
        <>
          The real list of node 1,000,000 with 48 neighbours. Hover or click a gap to see its bits; press{" "}
          <b>Encode</b> to write the list again and <b>Decode</b> to read it back. Switch to <b>Random IDs</b> to see
          what the list would cost without the renumbering. Over the whole index the average list is 36.3 bytes, the
          longest 117; the slot is 128.
        </>
      }
    >
      <div ref={wRef} style={{ width: "100%" }} onMouseLeave={() => setHover(null)}>
        {/* (i) number line */}
        <svg width={W} height={lineH} style={{ display: "block", overflow: "visible" }}>
          <line x1={4} x2={W - 4} y1={axisY} y2={axisY} stroke={T.ink4} strokeWidth={1} />
          {decades.map((e) =>
            [-1, 1].map((s) => {
              const x = X(s * 10 ** e);
              return (
                <g key={`${e}${s}`}>
                  <line x1={x} x2={x} y1={axisY} y2={axisY + 4} stroke={T.ink4} />
                  <text x={x} y={axisY + 16} textAnchor="middle" fontSize={9.5} fill={T.ink3} style={MONO}>
                    {s > 0 ? "+" : "−"}
                    {decadeLabel(e)}
                  </text>
                </g>
              );
            }),
          )}
          <text x={4} y={axisY + 30} fontSize={10.5} fill={T.ink3}>
            ← lower IDs
          </text>
          <text x={W - 4} y={axisY + 30} fontSize={10.5} fill={T.ink3} textAnchor="end">
            higher IDs →
          </text>
          {/* the node */}
          <line x1={xC} x2={xC} y1={axisY - 18} y2={axisY + 8} stroke={T.ink} strokeWidth={2} />
          <text x={xC} y={axisY + 30} textAnchor="middle" fontSize={10.5} fill={T.ink} style={MONO}>
            {fmt(NODE)}
          </text>
          {/* neighbours */}
          {fields
            .filter((f) => f.kind === "gap")
            .map((f) => {
              const x = X(f.id - NODE);
              const on = active.has(f.i);
              const dec = isDecoded(f);
              const pending = sweep === "decode" && !dec;
              const col = on ? classColor(f.cls) : dec ? T.green : T.blue;
              return (
                <line
                  key={f.i}
                  x1={x}
                  x2={x}
                  y1={axisY - (on ? 24 : 13)}
                  y2={axisY - 1}
                  stroke={col}
                  strokeWidth={on ? 2 : 1.2}
                  opacity={pending ? 0.25 : on || !anyActive ? 1 : 0.75}
                  onMouseEnter={() => setHover(f.i)}
                  onClick={() => setSel(f.i)}
                  style={{ cursor: "pointer" }}
                />
              );
            })}
          {focus.kind === "gap" &&
            (() => {
              const x0 = X(focus.prev - NODE);
              const x1 = X(focus.id - NODE);
              const cc = classColor(focus.cls);
              const text = `${fmt(focus.id)} = ${fmt(focus.prev)} ${focus.dir === "up" ? "+" : "−"} ${fmt(focus.value)}`;
              const tw = text.length * 6;
              const tx = clamp(x1, tw / 2 + 2, W - tw / 2 - 2);
              return (
                <g pointerEvents="none">
                  <path d={`M${x0} ${axisY + 4}v3H${x1}v-3`} fill="none" stroke={cc} strokeWidth={1.4} />
                  <text x={tx} y={axisY - 30} textAnchor="middle" fontSize={10} fill={T.ink} style={MONO}>
                    {text}
                  </text>
                </g>
              );
            })()}
        </svg>

        {/* (ii) gap chips */}
        <svg width={W} height={chips.height} style={{ display: "block", marginTop: 10 }}>
          {chips.items.map((it, k) => {
            if (it.kind === "label") {
              return (
                <text key={k} x={it.x} y={it.y + 13} fontSize={10.5} letterSpacing="0.08em" fill={T.ink3}>
                  {it.text.toUpperCase()}
                </text>
              );
            }
            const f = it.f;
            const on = active.has(f.i);
            const notYet = sweep === "encode" && f.start >= writtenBits;
            const dec = isDecoded(f) && f.kind === "gap";
            const base = f.kind === "header" ? T.ink3 : classColor(f.cls);
            return (
              <g
                key={k}
                transform={`translate(${it.x} ${it.y})`}
                opacity={notYet ? 0.3 : 1}
                onMouseEnter={() => setHover(f.i)}
                onClick={() => setSel(f.i)}
                style={{ cursor: "pointer", transition: "opacity 0.2s" }}
              >
                <rect
                  width={it.w}
                  height={19}
                  rx={2}
                  fill={on ? base : alpha(base, 0.1)}
                  stroke={dec && !on ? T.green : on ? base : alpha(base, 0.5)}
                  strokeWidth={dec && !on ? 1.3 : 1}
                />
                <text x={it.w / 2} y={13.2} textAnchor="middle" fontSize={10.5} fill={on ? T.paper2 : T.ink} style={MONO}>
                  {it.text}
                </text>
              </g>
            );
          })}
        </svg>

        {/* breakdown */}
        <div className="mono" style={{ fontSize: 12.5, color: T.ink2, margin: "10px 0 12px", minHeight: 38, lineHeight: 1.55 }}>
          {slotByteInfo ?? <Breakdown f={focus} sweep={sweep === "decode" ? "decode" : null} />}
        </div>

        {/* (iii) bit stream */}
        <div ref={viewRef}>
          <div style={{ display: "flex", alignItems: "baseline", gap: 10, marginBottom: 6, flexWrap: "wrap" }}>
            <span style={{ fontFamily: "var(--sans)", fontSize: 11, letterSpacing: "0.08em", textTransform: "uppercase", color: T.ink3 }}>
              bit stream · {geo.perRow} bits per row
            </span>
            <span style={{ fontFamily: "var(--sans)", fontSize: 12, color: T.ink3 }}>
              <Swatch c={T.ink2} /> header <Swatch c={classColor(10)} /> label <Swatch c={payloadColor(10)} /> digits after
              the leading 1
            </span>
          </div>
          <svg width={W} height={geo.rows * geo.pitchY + 4} style={{ display: "block" }}>
            {Array.from({ length: geo.rows }, (_, r) => (
              <text key={r} x={geo.left - 8} y={r * geo.pitchY + geo.cw / 2 + 3.5} textAnchor="end" fontSize={9.5} fill={T.ink4} style={MONO}>
                {(r * geo.perRow) / 8}
              </text>
            ))}
            {fields.map((f) => (
              <FieldCells
                key={`${mode}${f.i}`}
                f={f}
                geo={geo}
                written={clamp(writtenBits - f.start, 0, f.len)}
                state={active.has(f.i) ? "active" : anyActive && (hover !== null || hoverByte !== null) ? "dim" : "normal"}
                decoded={isDecoded(f)}
                onEnter={onEnter}
                onPick={onPick}
              />
            ))}
            {/* padding to the byte boundary */}
            {writtenBits >= total &&
              Array.from({ length: data.nbytes * 8 - total }, (_, k) => {
                const g = total + k;
                return (
                  <rect
                    key={`p${k}`}
                    x={geo.x(g) + 0.5}
                    y={geo.y(g) + 0.5}
                    width={geo.cw - 1}
                    height={geo.cw - 1}
                    fill="none"
                    stroke={T.ink4}
                    strokeDasharray="2 1.5"
                  />
                );
              })}
            {sweep && (
              <rect
                x={geo.x(Math.min(Math.floor(cur), total - 1)) - 1.5}
                y={geo.y(Math.min(Math.floor(cur), total - 1)) - 2}
                width={2}
                height={geo.cw + 4}
                fill={T.red}
              />
            )}
          </svg>
        </div>

        {/* (iv) the slot + comparison */}
        <div style={{ display: "flex", flexDirection: narrow ? "column" : "row", gap: narrow ? 16 : 32, marginTop: 16 }}>
          <div style={{ flex: "none" }}>
            <div style={{ fontFamily: "var(--sans)", fontSize: 11, letterSpacing: "0.08em", textTransform: "uppercase", color: T.ink3, marginBottom: 6 }}>
              the 128-byte slot in adj_slots.bin
            </div>
            <svg width={16 * (sc + 1)} height={slotRows * (sh + 1) + (overflow ? 16 : 0)} style={{ display: "block" }} onMouseLeave={() => setHoverByte(null)}>
              {Array.from({ length: slotBytes }, (_, b) => {
                const x = (b % 16) * (sc + 1);
                const y = Math.floor(b / 16) * (sh + 1) + (b >= SLOT ? 14 : 0);
                const isLen = b === 0;
                const isData = b >= 1 && b <= data.nbytes;
                const over = b >= SLOT;
                const written = isLen ? sweep !== "encode" : isData && b <= bytesWritten;
                const focused = focusBytes.has(b) || hoverByte === b;
                let fill: string = T.paper3;
                let text = "00";
                let tcol: string = T.ink4;
                if (isLen) {
                  fill = written ? T.ink2 : T.paper3;
                  text = written ? data.nbytes.toString(16).padStart(2, "0") : "";
                  tcol = T.paper2;
                } else if (isData) {
                  fill = written ? (over ? "none" : alpha(T.blue, anyActive && !focused ? 0.45 : 0.9)) : T.paper3;
                  text = written ? hexByte(b) : "";
                  tcol = over ? T.red : T.paper2;
                }
                return (
                  <g key={b} onMouseEnter={() => setHoverByte(b)} style={{ cursor: "default" }}>
                    <rect
                      x={x + (over ? 0.5 : 0)}
                      y={y + (over ? 0.5 : 0)}
                      width={sc - (over ? 1 : 0)}
                      height={sh - (over ? 1 : 0)}
                      fill={fill}
                      stroke={over ? T.red : focused && (isData || isLen) ? T.ink : "none"}
                      strokeWidth={over ? 1 : 1.3}
                      strokeDasharray={over ? "2 2" : undefined}
                    />
                    {sc >= 17 && text && (
                      <text x={x + sc / 2} y={y + sh / 2 + 3.4} textAnchor="middle" fontSize={9.5} fill={tcol} style={MONO}>
                        {text}
                      </text>
                    )}
                  </g>
                );
              })}
              {overflow && (
                <text x={0} y={8 * (sh + 1) + 11} fontSize={10.5} fill={T.red}>
                  {data.nbytes - SLOT_DATA} bytes do not fit
                </text>
              )}
            </svg>
            <div style={{ fontFamily: "var(--sans)", fontSize: 12, color: T.ink3, marginTop: 6 }}>
              <Swatch c={T.ink2} /> byte 0 = length ({data.nbytes}) <Swatch c={T.blue} /> list{" "}
              <Swatch c={T.paper3} stroke={T.line2} /> zeros
            </div>
          </div>

          <div style={{ flex: 1, minWidth: 0, fontFamily: "var(--sans)" }}>
            <div style={{ fontSize: 11, letterSpacing: "0.08em", textTransform: "uppercase", color: T.ink3, marginBottom: 8 }}>
              size of this list
            </div>
            <Bars W={narrow ? W : Math.max(220, W - 16 * (sc + 1) - 32)} gapBytes={data.nbytes} plainBytes={plainBytes} max={barMax} />
            <div style={{ fontSize: 13, color: T.ink2, marginTop: 12, lineHeight: 1.5 }}>
              {mode === "real" ? (
                <>
                  Gaps of 1 take 2 bits; the far ones, like 2,000,000, take {fields.find((f) => f.value === 2_000_000)?.len ?? 0}.
                  The list fits with {SLOT_DATA - data.nbytes} bytes to spare.
                </>
              ) : (
                <>
                  Without renumbering the gaps are in the hundreds of thousands: {fmt(total)} bits, {data.nbytes} bytes.
                  That is more than the {SLOT_DATA} bytes a slot has, so the writer would drop the last {data.drop}{" "}
                  neighbours to make it fit.
                </>
              )}
            </div>
            <div className="mono" style={{ fontSize: 12.5, marginTop: 10 }}>
              {decodeNote}
            </div>
          </div>
        </div>
      </div>
    </Figure>
  );
}

function Swatch({ c, stroke }: { c: string; stroke?: string }) {
  return (
    <span
      style={{
        display: "inline-block",
        width: 9,
        height: 9,
        background: c,
        border: stroke ? `1px solid ${stroke}` : "none",
        margin: "0 4px 0 8px",
        verticalAlign: "-1px",
      }}
    />
  );
}

function Bars({ W, gapBytes, plainBytes, max }: { W: number; gapBytes: number; plainBytes: number; max: number }) {
  const left = 92;
  const right = 40;
  const span = Math.max(80, W - left - right);
  const X = (b: number) => left + (b / max) * span;
  const gw = useTween(gapBytes, 600);
  const over = gapBytes > SLOT_DATA;
  const rows = [
    { label: "plain uint32", v: plainBytes, shown: plainBytes, col: T.ink4 },
    { label: "gap-coded", v: gapBytes, shown: gw, col: over ? T.red : T.blue },
  ];
  const marks = [
    { v: ADJ.avgListBytes, label: "average 36.3", y: 0 },
    { v: ADJ.longest, label: "longest 117", y: 0 },
  ];
  const H = 104;
  return (
    <svg width={W} height={H} style={{ display: "block", overflow: "visible" }}>
      {rows.map((r, i) => {
        const y = 6 + i * 26;
        return (
          <g key={r.label}>
            <text x={0} y={y + 12} fontSize={12} fill={T.ink2}>
              {r.label}
            </text>
            <rect x={left} y={y} width={Math.max(0, X(r.shown) - left)} height={16} fill={r.col} />
            <text x={X(r.shown) + 6} y={y + 12} fontSize={11.5} fill={T.ink} style={MONO}>
              {Math.round(r.shown)} B
            </text>
          </g>
        );
      })}
      {/* slot capacity */}
      <line x1={X(SLOT_DATA)} x2={X(SLOT_DATA)} y1={0} y2={66} stroke={T.red} strokeWidth={1} strokeDasharray="3 3" />
      <text x={X(SLOT_DATA)} y={80} textAnchor="middle" fontSize={10.5} fill={T.red}>
        slot limit 127
      </text>
      {marks.map((m) => (
        <g key={m.label}>
          <line x1={X(m.v)} x2={X(m.v)} y1={58} y2={66} stroke={T.ink3} />
          <text x={X(m.v)} y={m.v === ADJ.longest ? 94 : 80} textAnchor="middle" fontSize={10.5} fill={T.ink3}>
            {m.label}
          </text>
        </g>
      ))}
      <line x1={left} x2={X(max)} y1={62} y2={62} stroke={T.line2} />
      <text x={left} y={80} textAnchor="middle" fontSize={10} fill={T.ink4} style={MONO}>
        0
      </text>
    </svg>
  );
}
