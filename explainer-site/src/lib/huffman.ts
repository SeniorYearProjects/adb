// Ports of gap_code_lengths, canonical_codes and encode_lists
// (vecsearch/index_files.py and vecsearch/codes.py), with a trace for drawing.

export const GAP_CLASSES = 26;
export const GAP_CODE_MAX = 12;

export type HuffNode = { count: number; classes: number[] };
export type HuffMerge = { a: HuffNode; b: HuffNode; merged: HuffNode };
export type HuffAttempt = { counts: number[]; merges: HuffMerge[]; lengths: number[]; longest: number };

// Python compares (count, [classes]) tuples: count first, then the lists.
function less(x: HuffNode, y: HuffNode): boolean {
  if (x.count !== y.count) return x.count < y.count;
  const n = Math.min(x.classes.length, y.classes.length);
  for (let i = 0; i < n; i++) if (x.classes[i] !== y.classes[i]) return x.classes[i] < y.classes[i];
  return x.classes.length < y.classes.length;
}

function popMin(heap: HuffNode[]): HuffNode {
  let m = 0;
  for (let i = 1; i < heap.length; i++) if (less(heap[i], heap[m])) m = i;
  return heap.splice(m, 1)[0];
}

export function gapCodeLengths(input: number[], maxLen = GAP_CODE_MAX): { lengths: number[]; attempts: HuffAttempt[] } {
  const counts = input.map((c) => Math.max(0, Math.floor(c)));
  for (let i = 1; i < counts.length; i++) counts[i] = Math.max(counts[i], 1);
  const attempts: HuffAttempt[] = [];
  for (let guard = 0; guard < 64; guard++) {
    const heap: HuffNode[] = [];
    counts.forEach((n, c) => {
      if (c && n) heap.push({ count: n, classes: [c] });
    });
    const lengths = new Array(counts.length).fill(0);
    const merges: HuffMerge[] = [];
    while (heap.length > 1) {
      const a = popMin(heap);
      const b = popMin(heap);
      const merged = { count: a.count + b.count, classes: [...a.classes, ...b.classes] };
      for (const c of merged.classes) lengths[c] += 1;
      heap.push(merged);
      merges.push({ a, b, merged });
    }
    const longest = Math.max(...lengths);
    attempts.push({ counts: counts.slice(), merges, lengths, longest });
    if (longest <= maxLen) return { lengths, attempts };
    for (let i = 1; i < counts.length; i++) counts[i] = Math.floor(counts[i] / 2) + 1;
  }
  return { lengths: attempts[attempts.length - 1].lengths, attempts };
}

export function canonicalCodes(lengths: number[]): number[] {
  const pairs: [number, number][] = [];
  lengths.forEach((len, c) => {
    if (len) pairs.push([len, c]);
  });
  pairs.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const codes = new Array(lengths.length).fill(0);
  let code = 0;
  let prev = 0;
  for (const [len, c] of pairs) {
    code *= 2 ** (len - prev);
    codes[c] = code;
    code += 1;
    prev = len;
  }
  return codes;
}

// Bit length of a gap = its class (gap 1 -> 1, 2..3 -> 2, 4..7 -> 3, ...).
export const gapClass = (g: number) => Math.floor(Math.log2(g)) + 1;

export type Field =
  | { kind: "header"; label: string; bits: string }
  | { kind: "gap"; dir: "up" | "down"; id: number; gap: number; cls: number; label: string; payload: string };

export type Encoded = {
  up: number[];
  down: number[];
  gapsUp: number[];
  gapsDown: number[];
  fields: Field[];
  bits: string;
  totalBits: number;
  bytes: number;
  hex: string;
};

const binary = (v: number, w: number) => (w > 0 ? v.toString(2).padStart(w, "0") : "");

// encode_lists for one list: 6 bits degree, 6 bits how many are above the
// node, then for every gap its class label + the bits under its leading one.
export function encodeList(node: number, nbrs: number[], lengths: number[]): Encoded {
  const codes = canonicalCodes(lengths);
  const up = nbrs.filter((x) => x > node).sort((a, b) => a - b);
  const down = nbrs.filter((x) => x < node).sort((a, b) => b - a);
  const gapsUp = up.map((x, i) => x - (i ? up[i - 1] : node));
  const gapsDown = down.map((x, i) => (i ? down[i - 1] : node) - x);
  const degree = up.length + down.length;
  const fields: Field[] = [];
  if (degree) {
    fields.push({ kind: "header", label: "degree", bits: binary(degree, 6) });
    fields.push({ kind: "header", label: "above", bits: binary(up.length, 6) });
  }
  const add = (dir: "up" | "down", ids: number[], gaps: number[]) =>
    gaps.forEach((g, i) => {
      const cls = gapClass(g);
      fields.push({
        kind: "gap",
        dir,
        id: ids[i],
        gap: g,
        cls,
        label: binary(codes[cls], lengths[cls]),
        payload: binary(g - 2 ** (cls - 1), cls - 1),
      });
    });
  add("up", up, gapsUp);
  add("down", down, gapsDown);
  const bits = fields.map((f) => (f.kind === "header" ? f.bits : f.label + f.payload)).join("");
  const nbytes = Math.ceil(bits.length / 8);
  const padded = bits.padEnd(nbytes * 8, "0");
  let hex = "";
  for (let i = 0; i < nbytes; i++) hex += parseInt(padded.slice(i * 8, i * 8 + 8), 2).toString(16).padStart(2, "0");
  return { up, down, gapsUp, gapsDown, fields, bits, totalBits: bits.length, bytes: nbytes, hex };
}

// The same list read back, the way decode_list does it (for the figure's "decode" view).
export function decodeList(bits: string, node: number, lengths: number[]): number[] {
  const codes = canonicalCodes(lengths);
  const byLabel = new Map<string, number>();
  lengths.forEach((len, c) => {
    if (len) byLabel.set(binary(codes[c], len), c);
  });
  const degree = parseInt(bits.slice(0, 6), 2);
  const up = Math.min(parseInt(bits.slice(6, 12), 2), degree);
  let r = 12;
  const readGap = () => {
    let label = "";
    while (!byLabel.has(label)) label += bits[r++];
    const cls = byLabel.get(label)!;
    const low = cls > 1 ? parseInt(bits.slice(r, r + cls - 1), 2) : 0;
    r += cls - 1;
    return 2 ** (cls - 1) + low;
  };
  const out: number[] = [];
  let prev = node;
  for (let i = 0; i < up; i++) out.push((prev += readGap()));
  prev = node;
  for (let i = 0; i < degree - up; i++) out.push((prev -= readGap()));
  return out;
}
