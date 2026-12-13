import { useEffect, useRef, useState } from "react";

export const CHAPTERS = [
  { id: "problem", n: "01", title: "The problem" },
  { id: "design", n: "02", title: "Choosing the design" },
  { id: "build", n: "03", title: "Building the index" },
  { id: "disk", n: "04", title: "What is on disk" },
  { id: "query", n: "05", title: "One query, step by step" },
  { id: "knob", n: "06", title: "The knob" },
  { id: "limits", n: "07", title: "Staying inside the limits" },
  { id: "deadends", n: "08", title: "What did not work" },
  { id: "recap", n: "09", title: "Recap" },
];

export function Progress() {
  const bar = useRef<HTMLDivElement>(null);
  useEffect(() => {
    let raf = 0;
    const on = () => {
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(() => {
        const h = document.documentElement;
        const p = h.scrollTop / Math.max(1, h.scrollHeight - h.clientHeight);
        if (bar.current) bar.current.style.transform = `scaleX(${p})`;
      });
    };
    on();
    window.addEventListener("scroll", on, { passive: true });
    window.addEventListener("resize", on);
    return () => {
      window.removeEventListener("scroll", on);
      window.removeEventListener("resize", on);
    };
  }, []);
  return (
    <div className="progress" aria-hidden>
      <div ref={bar} style={{ transform: "scaleX(0)" }} />
    </div>
  );
}

export function Toc() {
  const [active, setActive] = useState<string | null>(null);
  const [show, setShow] = useState(false);
  useEffect(() => {
    const on = () => {
      setShow(window.scrollY > window.innerHeight * 0.75);
      const mid = window.innerHeight * 0.35;
      let cur: string | null = null;
      for (const c of CHAPTERS) {
        const el = document.getElementById(c.id);
        if (el && el.getBoundingClientRect().top < mid) cur = c.id;
      }
      setActive(cur);
    };
    on();
    window.addEventListener("scroll", on, { passive: true });
    return () => window.removeEventListener("scroll", on);
  }, []);
  return (
    <nav className={`toc ${show ? "show" : ""}`} aria-label="Chapters">
      <div className="toc-title">Vector search, explained</div>
      <ol>
        {CHAPTERS.map((c) => (
          <li key={c.id} className={active === c.id ? "active" : ""}>
            <a href={`#${c.id}`}>
              <span className="n">{c.n}</span>
              <span>{c.title}</span>
            </a>
          </li>
        ))}
      </ol>
    </nav>
  );
}
