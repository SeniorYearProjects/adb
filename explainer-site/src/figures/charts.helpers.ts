// Shared helpers for the chart figures: scales and ticks, number formats,
// the cost formula, file colours and a few animation hooks.
import { useEffect, useId, useRef, useState, type CSSProperties } from "react";
import { BRUTE_FORCE, COST } from "../data/real";
import { fmt } from "../lib/format";
import { usePrefersReducedMotion } from "../lib/hooks";
import { T } from "../lib/theme";

// ---------- the cost formula ----------

/** cost = bytes_read + 100 × dist_bytes / 256 */
export const costOf = (bytesRead: number, distBytes: number) =>
  bytesRead + (COST.C * distBytes) / COST.fullVectorBytes;

/** The cost units of `distBytes` of distance work. */
export const distUnits = (distBytes: number) => (COST.C * distBytes) / COST.fullVectorBytes;

/** Looking at one vector or code of `b` bytes: read b bytes and compare b bytes. */
export const lookCost = (b: number) => costOf(b, b);

export const db10 = (cost: number) => 10 * Math.log10(cost);

/** What a recall target no run reaches is charged. */
export const PENALTY = BRUTE_FORCE.score;

// ---------- scales ----------

export type Scale = ((v: number) => number) & { invert: (px: number) => number };

export function scaleLinear(d0: number, d1: number, r0: number, r1: number): Scale {
  const k = (r1 - r0) / (d1 - d0 || 1);
  return Object.assign((v: number) => r0 + (v - d0) * k, { invert: (px: number) => d0 + (px - r0) / k });
}

export function scaleLog(d0: number, d1: number, r0: number, r1: number): Scale {
  const l0 = Math.log10(d0);
  const k = (r1 - r0) / (Math.log10(d1) - l0 || 1);
  return Object.assign((v: number) => r0 + (Math.log10(Math.max(v, 1e-12)) - l0) * k, {
    invert: (px: number) => Math.pow(10, l0 + (px - r0) / k),
  });
}

// ---------- ticks ----------

export type Tick = { v: number; major: boolean; label: string | null };

/** 1,000 → "1K", 2,500,000 → "2.5M", 10,000,000,000 → "10B". */
export function tickLabel(v: number): string {
  const f = (x: number) => {
    const r = Math.round(x * 10) / 10;
    return Number.isInteger(r) ? String(r) : r.toFixed(1);
  };
  if (v >= 1e9) return `${f(v / 1e9)}B`;
  if (v >= 1e6) return `${f(v / 1e6)}M`;
  if (v >= 1e3) return `${f(v / 1e3)}K`;
  return f(v);
}

/** Log-axis ticks: a major tick at every power of ten, minor ticks at 2–9 × 10^k.
 *  `labelAt` lists the leading digits that get a label. */
export function logTicks(lo: number, hi: number, labelAt: readonly number[] = [1]): Tick[] {
  const out: Tick[] = [];
  const e0 = Math.floor(Math.log10(lo));
  const e1 = Math.ceil(Math.log10(hi));
  for (let e = e0; e <= e1; e++) {
    for (let d = 1; d <= 9; d++) {
      const v = d * Math.pow(10, e);
      if (v < lo * (1 - 1e-9) || v > hi * (1 + 1e-9)) continue;
      out.push({ v, major: d === 1, label: labelAt.includes(d) ? tickLabel(v) : null });
    }
  }
  return out;
}

export function niceStep(span: number, count = 5): number {
  const raw = Math.max(span, 1e-12) / Math.max(1, count);
  const p = Math.pow(10, Math.floor(Math.log10(raw)));
  const m = raw / p;
  return (m >= 7.5 ? 10 : m >= 3.5 ? 5 : m >= 1.5 ? 2 : 1) * p;
}

export function linearTicks(lo: number, hi: number, count = 5): number[] {
  const step = niceStep(hi - lo, count);
  const out: number[] = [];
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-9; v += step) {
    out.push(Number(v.toFixed(10)));
  }
  return out;
}

/** The smallest "nice" number ≥ v (1, 2, 5 × 10^k steps). */
export function niceCeil(v: number, count = 5): number {
  const s = niceStep(v, count);
  return Math.ceil(v / s - 1e-9) * s;
}

// ---------- number formats ----------

/** 22.25 → "22.25", 356 → "356", 11665408 → "11,665,408". */
export function fmtCost(v: number): string {
  if (v < 100 && Math.abs(v - Math.round(v)) > 1e-6) return fmt(v, 2);
  return fmt(Math.round(v));
}

/** Means over many queries: 1,439.6 · 26.2 · 0.27 (whole numbers stay whole). */
export function fmtMean(v: number): string {
  if (Number.isInteger(v)) return fmt(v);
  return v < 1 ? fmt(v, 2) : fmt(v, 1);
}

/** 10·log10(cost) with two decimals. */
export const fmtDb = (cost: number) => db10(cost).toFixed(2);

/** Large numbers in words: 3,184,161 → "3.18 million", 7.12e9 → "7.12 billion". */
export function words(v: number): string {
  if (v >= 1e9) return `${fmt(v / 1e9, v >= 1e10 ? 1 : 2)} billion`;
  if (v >= 1e6) return `${fmt(v / 1e6, v >= 1e8 ? 0 : v >= 1e7 ? 1 : 2)} million`;
  return fmt(Math.round(v));
}

/** A ratio such as 400× or 23.8×. */
export function times(v: number): string {
  if (v >= 100) return `${fmt(Math.round(v))}×`;
  if (v >= 10) return `${fmt(v, 0)}×`;
  return `${fmt(v, 1)}×`;
}

/** Signed with a real minus sign: −0.0831. */
export const signed = (v: number, digits = 3) => `${v < 0 ? "−" : ""}${Math.abs(v).toFixed(digits)}`;

/** Rough rendered width of a label (IBM Plex Mono is 0.6 em per glyph). */
export const textW = (s: string, size: number, mono = false) => s.length * size * (mono ? 0.6 : 0.55);

// ---------- colours with a fixed meaning ----------

export const FILE_COLOR: Record<string, string> = {
  "nav_codes.u8": T.teal,
  "adj_slots.bin": T.blue,
  "ref_sq2.u8": T.violet,
  "sq8h.i8": T.ochre,
  "sq8rh.i8": T.rust,
  "meta.bin": T.ink2,
  "stop model": T.ink3,
  "id_map.u32": T.green,
  "database .dat": T.red,
};

export const STEP_COLOR: Record<string, string> = {
  "entry points + tables": T.ink2,
  "walk: navigation codes": T.teal,
  "refine: residual codes": T.violet,
  "rerank: int8": T.ochre,
  "rerank: int8 residual": T.rust,
  "rerank: float32 rows": T.red,
};

// ---------- text and tooltip styles ----------

/** For SVG <text> holding numbers, bytes or bits (beats the global `svg text` rule). */
export const MONO: CSSProperties = { fontFamily: "var(--mono)", fontVariantNumeric: "tabular-nums" };

/** For HTML holding numbers. */
export const MONO_HTML: CSSProperties = {
  fontFamily: "var(--mono)",
  fontVariantNumeric: "tabular-nums",
  fontSize: 12.5,
};

export const TIP: CSSProperties = {
  position: "absolute",
  pointerEvents: "none",
  zIndex: 4,
  background: T.paper2,
  border: `1px solid ${T.line2}`,
  borderRadius: 4,
  padding: "8px 10px",
  fontFamily: "var(--sans)",
  fontSize: 12.5,
  lineHeight: 1.45,
  color: T.ink2,
};

/** A tooltip box next to (x, y) that stays inside a container `boxW` wide. */
export function tipAt(x: number, y: number, boxW: number, w = 250): CSSProperties {
  const left = x + 14 + w <= boxW ? x + 14 : Math.max(0, Math.min(boxW - w, x - 14 - w));
  return { ...TIP, left, top: Math.max(0, y), width: w };
}

/** Pointer position relative to an element's box. */
export function relPos(e: { clientX: number; clientY: number }, el: Element) {
  const r = el.getBoundingClientRect();
  return { x: e.clientX - r.left, y: e.clientY - r.top };
}

// ---------- animation ----------

export const easeOutCubic = (t: number) => 1 - Math.pow(1 - t, 3);
const clamp01 = (t: number) => Math.min(1, Math.max(0, t));

/** Eases every number of `target` from where it is now whenever `target` changes. */
export function useTweenArray(target: readonly number[], ms = 600, ease: (t: number) => number = easeOutCubic): number[] {
  const reduced = usePrefersReducedMotion();
  const [vals, setVals] = useState<number[]>(() => [...target]);
  const cur = useRef<number[]>([...target]);
  const easeRef = useRef(ease);
  easeRef.current = ease;
  const key = target.join("|");
  useEffect(() => {
    const to = [...target];
    const from = cur.current;
    if (from.length === to.length && to.every((v, i) => v === from[i])) return;
    if (reduced || from.length !== to.length) {
      cur.current = to;
      setVals(to);
      return;
    }
    const t0 = performance.now();
    let raf = 0;
    const tick = (now: number) => {
      const t = clamp01((now - t0) / ms);
      const e = easeRef.current(t);
      const next = to.map((v, i) => from[i] + (v - from[i]) * e);
      cur.current = next;
      setVals(next);
      if (t < 1) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
    // `key` stands for the contents of `target`
  }, [key, ms, reduced]);
  return vals;
}

/** Linear progress 0 → 1 over `ms`, once `start` turns true (1 at once with reduced motion). */
export function useAppear(start: boolean, ms = 900, delay = 0): number {
  const reduced = usePrefersReducedMotion();
  const [p, setP] = useState(0);
  const done = useRef(false);
  useEffect(() => {
    if (!start || done.current) return;
    if (reduced) {
      done.current = true;
      setP(1);
      return;
    }
    const t0 = performance.now() + delay;
    let raf = 0;
    const tick = (now: number) => {
      const t = clamp01((now - t0) / ms);
      setP(t);
      if (t < 1) raf = requestAnimationFrame(tick);
      else done.current = true;
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [start, reduced, ms, delay]);
  return p;
}

/** Eased progress of item i of n when one progress value p (0..1) is spread over the items. */
export function stagger(p: number, i: number, n: number, spread = 0.5): number {
  if (n <= 1) return easeOutCubic(clamp01(p));
  const t = (p - (spread * i) / (n - 1)) / (1 - spread);
  return easeOutCubic(clamp01(t));
}

/** An id usable in url(#…) references. */
export function useSvgId(prefix: string): string {
  const id = useId();
  return `${prefix}-${id.replace(/[^a-zA-Z0-9_-]/g, "")}`;
}
