import { useRef, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { GLOSSARY } from "../data/glossary";

// A word with a dotted underline; hover or tap shows its plain definition.
export function Term({ k, children }: { k: keyof typeof GLOSSARY | string; children?: ReactNode }) {
  const entry = GLOSSARY[k];
  const ref = useRef<HTMLSpanElement>(null);
  const [pos, setPos] = useState<{ x: number; y: number; below: boolean } | null>(null);
  if (!entry) return <>{children}</>;

  const show = () => {
    const r = ref.current?.getBoundingClientRect();
    if (!r) return;
    const w = 300;
    const x = Math.max(12, Math.min(window.innerWidth - w - 12, r.left + r.width / 2 - w / 2));
    const below = r.top < 170;
    setPos({ x, y: below ? r.bottom + 10 : r.top - 10, below });
  };

  return (
    <>
      <span
        ref={ref}
        className="term"
        tabIndex={0}
        onMouseEnter={show}
        onMouseLeave={() => setPos(null)}
        onFocus={show}
        onBlur={() => setPos(null)}
        onClick={() => (pos ? setPos(null) : show())}
      >
        {children ?? entry.t}
      </span>
      {pos &&
        createPortal(
          <span
            className="term-pop"
            style={{
              position: "fixed",
              left: pos.x,
              top: pos.y,
              transform: pos.below ? "none" : "translateY(-100%)",
            }}
          >
            <span className="t">{entry.t}</span>
            {entry.d}
          </span>,
          document.body,
        )}
    </>
  );
}
