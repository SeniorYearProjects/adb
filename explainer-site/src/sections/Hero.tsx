import { useEffect, useMemo, useRef, useState } from "react";
import { edgePairs } from "../lib/graph";
import { fmt } from "../lib/format";
import type { P } from "../lib/points";
import { rng } from "../lib/rng";
import { T, alpha } from "../lib/theme";
import { walk, type WalkResult } from "../lib/walk";
import { seedsFor, world } from "../lib/world";

const L = 24;
const STEP_MS = 80;
const HOLD_MS = 3800;

type Run = { q: P; res: WalkResult; start: number; scoredAt: Float64Array; openedAt: Float64Array };

export default function Hero() {
  const wd = useMemo(() => world("hero"), []);
  const edges = useMemo(() => edgePairs(wd.adj), [wd]);
  const box = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const [counts, setCounts] = useState({ opened: 0, scored: 0, done: false });
  const run = useRef<Run | null>(null);
  const auto = useRef({ next: 0, pausedUntil: 0 });
  const view = useRef({ w: 1200, h: 760, s: 600, ox: 0, oy: 0 });
  const r = useRef(rng(42));

  const start = (q: P, now: number) => {
    const res = walk(wd.adj, wd.pts, q, L, seedsFor(wd, q, 3));
    const n = wd.pts.length;
    const scoredAt = new Float64Array(n).fill(-1);
    const openedAt = new Float64Array(n).fill(-1);
    // seeds are scored at t = 0; frame k (k >= 1) happens at k * STEP_MS
    res.frames.forEach((f, k) => {
      const t = now + k * STEP_MS;
      if (k === 0) f.list.forEach((x) => (scoredAt[x.id] = now));
      else {
        openedAt[f.v] = t;
        f.nbrs.forEach((nb) => (scoredAt[nb.u] = t + 30));
      }
    });
    run.current = { q, res, start: now, scoredAt, openedAt };
  };

  const randomQuery = (): P => {
    const p = wd.pts[Math.floor(r.current() * wd.pts.length)];
    return { x: p.x + (r.current() - 0.5) * 0.05, y: p.y + (r.current() - 0.5) * 0.05 };
  };

  useEffect(() => {
    const el = box.current;
    const c = canvas.current;
    if (!el || !c) return;
    let visible = true;
    const resize = () => {
      const w = el.clientWidth;
      const h = el.clientHeight;
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      c.width = Math.round(w * dpr);
      c.height = Math.round(h * dpr);
      c.style.width = `${w}px`;
      c.style.height = `${h}px`;
      const s = Math.min(w / wd.w, h) * 0.96;
      const free = w - wd.w * s;
      view.current = { w, h, s, ox: w > 900 ? Math.max(0, free - 24) : free / 2, oy: (h - s) / 2 };
    };
    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(el);
    const io = new IntersectionObserver(([e]) => (visible = e.isIntersecting));
    io.observe(el);

    start({ x: wd.w * 0.66, y: 0.48 }, performance.now() + 600);

    let raf = 0;
    let lastCounts = "";
    const draw = (now: number) => {
      raf = requestAnimationFrame(draw);
      if (!visible) return;
      const g = c.getContext("2d");
      if (!g) return;
      const { w, h, s, ox, oy } = view.current;
      const dpr = c.width / Math.max(1, w);
      g.setTransform(dpr, 0, 0, dpr, 0, 0);
      g.clearRect(0, 0, w, h);
      const X = (p: P) => ox + p.x * s;
      const Y = (p: P) => oy + p.y * s;
      const pts = wd.pts;
      const cur = run.current;

      // the graph
      g.lineWidth = 0.7;
      g.strokeStyle = alpha(T.ink, 0.075);
      g.beginPath();
      for (const [a, b] of edges) {
        g.moveTo(X(pts[a]), Y(pts[a]));
        g.lineTo(X(pts[b]), Y(pts[b]));
      }
      g.stroke();
      g.fillStyle = alpha(T.ink, 0.32);
      for (const p of pts) {
        g.beginPath();
        g.arc(X(p), Y(p), 1.35, 0, Math.PI * 2);
        g.fill();
      }
      if (!cur) return;

      const res = cur.res;
      const elapsed = now - cur.start;
      const frameIdx = Math.max(0, Math.min(res.frames.length - 1, Math.floor(elapsed / STEP_MS)));
      const done = elapsed >= (res.frames.length - 1) * STEP_MS;
      const frame = res.frames[frameIdx];

      // links the search followed
      g.lineWidth = 1.3;
      for (let k = 1; k <= frameIdx; k++) {
        const f = res.frames[k];
        const a = Math.min(1, (now - cur.openedAt[f.v]) / 260);
        g.strokeStyle = alpha(T.blue, 0.55 * a);
        g.beginPath();
        for (const nb of f.nbrs) {
          g.moveTo(X(pts[f.v]), Y(pts[f.v]));
          g.lineTo(X(pts[nb.u]), Y(pts[nb.u]));
        }
        g.stroke();
      }

      // scored vectors
      for (let i = 0; i < pts.length; i++) {
        const t = cur.scoredAt[i];
        if (t < 0 || now < t) continue;
        const a = Math.min(1, (now - t) / 240);
        g.strokeStyle = alpha(T.ochre, 0.9 * a);
        g.lineWidth = 1.2;
        g.beginPath();
        g.arc(X(pts[i]), Y(pts[i]), 3.2, 0, Math.PI * 2);
        g.stroke();
      }
      // opened vectors
      for (let i = 0; i < pts.length; i++) {
        const t = cur.openedAt[i];
        if (t < 0 || now < t) continue;
        const a = Math.min(1, (now - t) / 200);
        g.fillStyle = alpha(T.blue, a);
        g.beginPath();
        g.arc(X(pts[i]), Y(pts[i]), 3.4, 0, Math.PI * 2);
        g.fill();
      }
      // the node being opened right now
      if (!done && frame.v >= 0) {
        g.strokeStyle = alpha(T.blue, 0.35);
        g.lineWidth = 6;
        g.beginPath();
        g.arc(X(pts[frame.v]), Y(pts[frame.v]), 7, 0, Math.PI * 2);
        g.stroke();
      }

      // final top 10
      if (done) {
        const since = now - (cur.start + (res.frames.length - 1) * STEP_MS);
        const a = Math.min(1, since / 400);
        const top = res.final.slice(0, 10);
        g.strokeStyle = alpha(T.red, 0.35 * a);
        g.lineWidth = 1;
        g.beginPath();
        for (const x of top) {
          g.moveTo(X(cur.q), Y(cur.q));
          g.lineTo(X(pts[x.id]), Y(pts[x.id]));
        }
        g.stroke();
        for (const x of top) {
          g.fillStyle = alpha(T.red, a);
          g.beginPath();
          g.arc(X(pts[x.id]), Y(pts[x.id]), 4.2, 0, Math.PI * 2);
          g.fill();
          g.strokeStyle = alpha(T.paper2, a);
          g.lineWidth = 1.2;
          g.stroke();
        }
      }

      // the query
      const qx = X(cur.q);
      const qy = Y(cur.q);
      const pulse = (now / 1400) % 1;
      g.strokeStyle = alpha(T.red, 0.5 * (1 - pulse));
      g.lineWidth = 1.5;
      g.beginPath();
      g.arc(qx, qy, 6 + pulse * 18, 0, Math.PI * 2);
      g.stroke();
      g.fillStyle = T.red;
      g.beginPath();
      g.arc(qx, qy, 5.5, 0, Math.PI * 2);
      g.fill();
      g.strokeStyle = T.paper2;
      g.lineWidth = 2;
      g.stroke();

      const opened = frameIdx;
      const scored = frame.scored;
      const key = `${opened}/${scored}/${done}`;
      if (key !== lastCounts) {
        lastCounts = key;
        setCounts({ opened, scored, done });
      }

      // next automatic query
      if (done) {
        const end = cur.start + (res.frames.length - 1) * STEP_MS;
        if (now > end + HOLD_MS && now > auto.current.pausedUntil) start(randomQuery(), now);
      }
    };
    raf = requestAnimationFrame(draw);
    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      io.disconnect();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [wd, edges]);

  const onClick = (e: React.MouseEvent) => {
    const el = box.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const { s, ox, oy } = view.current;
    const q = { x: (e.clientX - rect.left - ox) / s, y: (e.clientY - rect.top - oy) / s };
    if (q.x < -0.05 || q.x > wd.w + 0.05 || q.y < -0.05 || q.y > 1.05) return;
    auto.current.pausedUntil = performance.now() + 9000;
    start(q, performance.now());
  };

  return (
    <header className="hero">
      <div className="hero-canvas" ref={box} onClick={onClick}>
        <canvas ref={canvas} />
      </div>
      <div className="hero-fade" aria-hidden />
      <div className="hero-text">
        <div className="hero-kicker">An interactive walkthrough</div>
        <h1>
          Searching 20 million vectors by reading <em>25 kilobytes</em>
        </h1>
        <p className="hero-sub">
          Our top-10 vector search, explained from the first build stage to the last byte a query reads. Every figure
          responds to you, and every number comes from the real system.
        </p>
        <div className="hero-facts">
          <div>
            <b>5.12 GB</b>
            <span>database, 20M × 64 floats</span>
          </div>
          <div>
            <b>33,483</b>
            <span>cost per query at L = 136</span>
          </div>
          <div>
            <b>48.77</b>
            <span>score (brute force: 98.52)</span>
          </div>
        </div>
        <a className="hero-cta" href="#problem">
          Start reading
          <svg viewBox="0 0 10 10" aria-hidden>
            <path d="M5 1 V8.5 M1.5 5.2 L5 8.7 L8.5 5.2" fill="none" stroke="currentColor" strokeWidth="1.4" />
          </svg>
        </a>
      </div>
      <div className="hero-legend">
        <span className="hint">Click anywhere on the graph to search from that spot.</span>
        <span className="items">
          <i className="dot red" />
          query
          <i className="dot blue" />
          opened {counts.opened}
          <i className="ring" />
          scored {fmt(counts.scored)}
          <i className="dot red ring2" />
          top 10
          <span className="muted">of {fmt(wd.pts.length)} vectors, L = {L}</span>
        </span>
      </div>
    </header>
  );
}
