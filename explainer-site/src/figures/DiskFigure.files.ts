import { T } from "../lib/theme";

// Fixed per-file colours, shared by the on-disk figures.
export const FILE_COLOR: Record<string, string> = {
  "adj_slots.bin": T.blue,
  "nav_codes.u8": T.teal,
  "ref_sq2.u8": T.violet,
  "sq8h.i8": T.ochre,
  "sq8rh.i8": T.rust,
  "id_map.u32": T.green,
  "meta.bin": T.ink2,
  "stop_model.bin": T.ink3,
  "stop_narrow_small.bin": T.ink3,
  "header.bin": T.ink4,
  database: T.red,
};

export const fileColor = (name: string) => FILE_COLOR[name] ?? T.ink3;

// "2.56 GB", "320 MB", "80 MB", "2,084 B"
export function fileSize(n: number): string {
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)} GB`;
  if (n >= 1e6) return `${Math.round(n / 1e6).toLocaleString("en-US")} MB`;
  return `${n.toLocaleString("en-US")} B`;
}

export const MONO = { fontFamily: "var(--mono)", fontVariantNumeric: "tabular-nums" } as const;
