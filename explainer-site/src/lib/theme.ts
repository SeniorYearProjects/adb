// Colours for SVG and canvas drawing (same values as the CSS variables).
export const T = {
  paper: "#f4efe5",
  paper2: "#fbf8f2",
  paper3: "#ece5d6",
  ink: "#1c1913",
  ink2: "#4b4438",
  ink3: "#857c6c",
  ink4: "#b7ad9b",
  line: "#ddd3bf",
  line2: "#cbbfa6",
  red: "#d1432b",
  blue: "#2747b0",
  ochre: "#c2851b",
  green: "#2b7a55",
  teal: "#14808a",
  violet: "#6a4cb0",
  rust: "#a5512a",
};

export type ColorName = keyof typeof T;

// with alpha: alpha("#2747b0", 0.3)
export function alpha(hex: string, a: number): string {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
}

// mix two hex colours, t in [0, 1]
export function mix(a: string, b: string, t: number): string {
  const x = parseInt(a.slice(1), 16);
  const y = parseInt(b.slice(1), 16);
  const ch = (s: number) => Math.round(((x >> s) & 255) * (1 - t) + ((y >> s) & 255) * t);
  return `rgb(${ch(16)},${ch(8)},${ch(0)})`;
}

// a calm sequential ramp (paper -> blue -> ink) for heatmaps, t in [0, 1]
export function ramp(t: number): string {
  const c = Math.max(0, Math.min(1, t));
  return c < 0.6 ? mix("#f3ecdd", T.blue, c / 0.6) : mix(T.blue, "#14204f", (c - 0.6) / 0.4);
}

// diverging ramp (red <- paper -> blue), t in [-1, 1]
export function diverge(t: number): string {
  const c = Math.max(-1, Math.min(1, t));
  return c < 0 ? mix("#f6efe2", T.red, -c) : mix("#f6efe2", T.blue, c);
}
