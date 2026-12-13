// Muted categorical colours for leaves and super-clusters in the chapter 3
// figures. Hues step by the golden angle so neighbouring indices differ;
// saturation stays in 32–44 % and lightness in 44–56 %, never neon.
const SAT = [40, 33, 44, 36];
const LIGHT = [50, 44, 56];

export function leafHsl(i: number): [number, number, number] {
  const j = Math.max(0, Math.floor(i));
  const h = (32 + j * 137.508) % 360;
  return [h, SAT[j % SAT.length], LIGHT[Math.floor(j / SAT.length) % LIGHT.length]];
}

export function leafColor(i: number, a = 1): string {
  const [h, s, l] = leafHsl(i);
  return `hsla(${h.toFixed(1)}, ${s}%, ${l}%, ${a})`;
}
