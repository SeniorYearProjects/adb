import { Children, type ReactNode } from "react";
import { useInView } from "../lib/hooks";
import { Boundary } from "./Boundary";

export function Chapter(props: { id: string; n: string; kicker: string; title: ReactNode; children: ReactNode }) {
  const [ref, inView] = useInView<HTMLDivElement>();
  return (
    <section className="chapter" id={props.id} data-chapter={props.id}>
      <div ref={ref} className={`chapter-head reveal ${inView ? "in" : ""}`}>
        <div className="chapter-kicker">
          <span className="n">{props.n}</span>
          {props.kicker}
        </div>
        <h2 className="chapter-title">{props.title}</h2>
      </div>
      {Children.map(props.children, (child) => (
        <Boundary>{child}</Boundary>
      ))}
    </section>
  );
}

// A block of running text in the reading column.
export function Prose({ children, className = "" }: { children: ReactNode; className?: string }) {
  return <div className={`prose ${className}`}>{children}</div>;
}

export function Sub({ tag, children, id }: { tag?: string; children: ReactNode; id?: string }) {
  return (
    <h3 className="sub" id={id}>
      {tag && <span className="tag">{tag}</span>}
      {children}
    </h3>
  );
}

export function Note({ title, children }: { title?: string; children: ReactNode }) {
  return (
    <div className="note">
      {title && <span className="note-t">{title}</span>}
      {children}
    </div>
  );
}

export function Stats({ items }: { items: { v: ReactNode; unit?: string; l: ReactNode }[] }) {
  return (
    <div className="stats">
      {items.map((s, i) => (
        <div className="stat" key={i}>
          <div className="v">
            {s.v}
            {s.unit && <small>{s.unit}</small>}
          </div>
          <div className="l">{s.l}</div>
        </div>
      ))}
    </div>
  );
}

export function Formula({ children }: { children: ReactNode }) {
  return <div className="formula">{children}</div>;
}

// Code shown as-is from the repo. `file` is the path shown above the code.
export function Code({ file, children }: { file?: string; children: string }) {
  return (
    <pre className="codeblock">
      {file && <span className="file">{file}</span>}
      {children}
    </pre>
  );
}
