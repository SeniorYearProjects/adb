import { T } from "../lib/theme";

// Colours of the 26 gap classes (class = number of binary digits of a gap),
// shared by the gap-coding and Huffman figures. Small, common gaps are teal,
// mid-size ones blue, large ones violet and the rare huge ones grey.

function hex(n: number) {
  return Math.round(n).toString(16).padStart(2, "0");
}

export function hexMix(a: string, b: string, t: number): string {
  const x = parseInt(a.slice(1), 16);
  const y = parseInt(b.slice(1), 16);
  const ch = (s: number) => ((x >> s) & 255) * (1 - t) + ((y >> s) & 255) * t;
  return `#${hex(ch(16))}${hex(ch(8))}${hex(ch(0))}`;
}

const STOPS: [number, string][] = [
  [1, T.teal],
  [7, T.blue],
  [14, T.violet],
  [25, T.ink2],
];

export function classColor(c: number): string {
  if (c <= STOPS[0][0]) return STOPS[0][1];
  for (let i = 1; i < STOPS.length; i++) {
    const [c1, col1] = STOPS[i];
    const [c0, col0] = STOPS[i - 1];
    if (c <= c1) return hexMix(col0, col1, (c - c0) / (c1 - c0));
  }
  return STOPS[STOPS.length - 1][1];
}

// Payload bits: the class colour, lighter.
export const payloadColor = (c: number) => hexMix(classColor(c), T.paper2, 0.62);

export const HEADER_COLOR = T.ink3;

// Range of gaps a class covers: 2^(c-1) .. 2^c - 1.
export const classLo = (c: number) => 2 ** (c - 1);
export const classHi = (c: number) => 2 ** c - 1;

// "1", "2", "512", "1k", "16k", "1M" (lower end of a class, compact)
export function compactPow(v: number): string {
  if (v >= 1 << 20) return `${Math.round(v / (1 << 20))}M`;
  if (v >= 1 << 10) return `${Math.round(v / (1 << 10))}k`;
  return String(v);
}
