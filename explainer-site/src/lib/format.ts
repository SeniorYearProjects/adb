export const fmt = (n: number, digits = 0): string =>
  n.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });

export function bytes(n: number): string {
  if (n >= 1e9) return `${fmt(n / 1e9, 2)} GB`;
  if (n >= 1e6) return `${fmt(n / 1e6, n >= 1e8 ? 0 : 1)} MB`;
  if (n >= 1e4) return `${fmt(n / 1e3, 1)} KB`;
  return `${fmt(n)} B`;
}

export function compact(n: number): string {
  if (n >= 1e9) return `${fmt(n / 1e9, n >= 1e10 ? 0 : 2)} billion`;
  if (n >= 1e6) return `${fmt(n / 1e6, n >= 1e7 ? 0 : 1)} million`;
  return fmt(n);
}

export const pct = (x: number, digits = 1) => `${(x * 100).toFixed(digits)}%`;

export const clamp = (x: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, x));

export const lerp = (a: number, b: number, t: number) => a + (b - a) * t;

export const easeInOut = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);

export const easeOut = (t: number) => 1 - Math.pow(1 - t, 3);

export const bin = (v: number, width: number) => v.toString(2).padStart(width, "0");
