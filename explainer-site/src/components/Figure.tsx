import type { ReactNode } from "react";
import { useInView } from "../lib/hooks";

type Props = {
  n: string;
  title: string;
  hint?: string;
  caption?: ReactNode;
  controls?: ReactNode;
  wide?: boolean;
  children: ReactNode;
  id?: string;
};

// The frame every interactive figure sits in: number + title, the figure,
// an optional row of controls and a caption under the frame.
export function Figure({ n, title, hint, caption, controls, wide = true, children, id }: Props) {
  const [ref, inView] = useInView<HTMLElement>({ margin: "0px 0px -8% 0px" });
  return (
    <figure ref={ref} id={id} className={`fig ${wide ? "wide" : "prose"} reveal ${inView ? "in" : ""}`}>
      <div className="fig-frame">
        <div className="fig-head">
          <span className="fig-n">Fig. {n}</span>
          <span className="fig-title">{title}</span>
          {hint && <span className="fig-hint">{hint}</span>}
        </div>
        <div className="fig-body">{children}</div>
        {controls && <div className="fig-controls">{controls}</div>}
      </div>
      {caption && <figcaption className="fig-caption">{caption}</figcaption>}
    </figure>
  );
}
