import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";

// True once the element has scrolled into view (and stays true unless `once` is false).
export function useInView<T extends Element>(opts: { once?: boolean; margin?: string; threshold?: number } = {}) {
  const { once = true, margin = "0px 0px -12% 0px", threshold = 0 } = opts;
  const ref = useRef<T | null>(null);
  const [inView, setInView] = useState(false);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const io = new IntersectionObserver(
      ([e]) => {
        if (e.isIntersecting) {
          setInView(true);
          if (once) io.disconnect();
        } else if (!once) {
          setInView(false);
        }
      },
      { rootMargin: margin, threshold },
    );
    io.observe(el);
    return () => io.disconnect();
  }, [once, margin, threshold]);
  return [ref, inView] as const;
}

// Width of an element, updated on resize.
export function useWidth<T extends Element>(initial = 640) {
  const ref = useRef<T | null>(null);
  const [width, setWidth] = useState(initial);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setWidth(Math.round(e.contentRect.width)));
    ro.observe(el);
    setWidth(Math.round(el.getBoundingClientRect().width));
    return () => ro.disconnect();
  }, []);
  return [ref, width] as const;
}

// Calls fn(dt seconds, total seconds) every animation frame while `running`.
export function useRaf(running: boolean, fn: (dt: number, t: number) => void) {
  const fnRef = useRef(fn);
  fnRef.current = fn;
  useEffect(() => {
    if (!running) return;
    let raf = 0;
    let last = performance.now();
    const start = last;
    const tick = (now: number) => {
      // rAF timestamps can precede the performance.now() taken when the effect ran
      const dt = Math.max(0, Math.min(0.05, (now - last) / 1000));
      last = Math.max(last, now);
      fnRef.current(dt, Math.max(0, (now - start) / 1000));
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [running]);
}

// Runs fn every `ms` milliseconds while `running`.
export function useInterval(running: boolean, ms: number, fn: () => void) {
  const fnRef = useRef(fn);
  fnRef.current = fn;
  useEffect(() => {
    if (!running) return;
    const id = window.setInterval(() => fnRef.current(), ms);
    return () => window.clearInterval(id);
  }, [running, ms]);
}

// An animated number that eases toward `target`.
export function useTween(target: number, ms = 600) {
  const [value, setValue] = useState(target);
  const from = useRef(target);
  const start = useRef(0);
  const cur = useRef(target);
  useEffect(() => {
    from.current = cur.current;
    start.current = performance.now();
    let raf = 0;
    const tick = (now: number) => {
      const t = Math.max(0, Math.min(1, (now - start.current) / ms));
      const e = 1 - Math.pow(1 - t, 3);
      cur.current = from.current + (target - from.current) * e;
      setValue(cur.current);
      if (t < 1) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [target, ms]);
  return value;
}

export function usePrefersReducedMotion() {
  const [reduced, setReduced] = useState(false);
  useEffect(() => {
    const m = window.matchMedia("(prefers-reduced-motion: reduce)");
    setReduced(m.matches);
    const on = () => setReduced(m.matches);
    m.addEventListener("change", on);
    return () => m.removeEventListener("change", on);
  }, []);
  return reduced;
}

// Canvas sized to its CSS box with devicePixelRatio scaling. Returns a ref and
// a function that gives a ready 2D context (already scaled to CSS pixels).
export function useCanvas(width: number, height: number) {
  const ref = useRef<HTMLCanvasElement | null>(null);
  useLayoutEffect(() => {
    const c = ref.current;
    if (!c) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    c.width = Math.round(width * dpr);
    c.height = Math.round(height * dpr);
    c.style.width = `${width}px`;
    c.style.height = `${height}px`;
  }, [width, height]);
  const ctx = useCallback(() => {
    const c = ref.current;
    if (!c) return null;
    const g = c.getContext("2d");
    if (!g) return null;
    const dpr = c.width / Math.max(1, width);
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    return g;
  }, [width]);
  return [ref, ctx] as const;
}

// Pointer position in SVG viewBox coordinates.
export function svgPoint(svg: SVGSVGElement, clientX: number, clientY: number) {
  const pt = svg.createSVGPoint();
  pt.x = clientX;
  pt.y = clientY;
  const m = svg.getScreenCTM();
  if (!m) return { x: 0, y: 0 };
  const p = pt.matrixTransform(m.inverse());
  return { x: p.x, y: p.y };
}
