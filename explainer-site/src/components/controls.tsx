import type { ReactNode } from "react";

const PlayIcon = () => (
  <svg viewBox="0 0 10 10" aria-hidden>
    <path d="M2 1 L9 5 L2 9 Z" fill="currentColor" />
  </svg>
);
const PauseIcon = () => (
  <svg viewBox="0 0 10 10" aria-hidden>
    <rect x="1.5" y="1" width="2.6" height="8" fill="currentColor" />
    <rect x="5.9" y="1" width="2.6" height="8" fill="currentColor" />
  </svg>
);
const StepIcon = () => (
  <svg viewBox="0 0 10 10" aria-hidden>
    <path d="M1 1 L6.5 5 L1 9 Z" fill="currentColor" />
    <rect x="7" y="1" width="2" height="8" fill="currentColor" />
  </svg>
);
const ResetIcon = () => (
  <svg viewBox="0 0 10 10" aria-hidden>
    <path d="M5 1.2 A3.8 3.8 0 1 1 1.4 6" fill="none" stroke="currentColor" strokeWidth="1.5" />
    <path d="M0.4 3.6 L1.4 6.6 L4 4.6 Z" fill="currentColor" />
  </svg>
);

export function Button(props: {
  onClick: () => void;
  children: ReactNode;
  primary?: boolean;
  disabled?: boolean;
  title?: string;
}) {
  return (
    <button
      type="button"
      className={`btn ${props.primary ? "primary" : ""}`}
      onClick={props.onClick}
      disabled={props.disabled}
      title={props.title}
    >
      {props.children}
    </button>
  );
}

export function PlayButton({ playing, onToggle, label }: { playing: boolean; onToggle: () => void; label?: [string, string] }) {
  const [play, pause] = label ?? ["Play", "Pause"];
  return (
    <button type="button" className="btn primary" onClick={onToggle}>
      {playing ? <PauseIcon /> : <PlayIcon />}
      {playing ? pause : play}
    </button>
  );
}

export function StepButton({ onClick, disabled, children = "Step" }: { onClick: () => void; disabled?: boolean; children?: ReactNode }) {
  return (
    <button type="button" className="btn" onClick={onClick} disabled={disabled}>
      <StepIcon />
      {children}
    </button>
  );
}

export function ResetButton({ onClick, children = "Reset" }: { onClick: () => void; children?: ReactNode }) {
  return (
    <button type="button" className="btn" onClick={onClick}>
      <ResetIcon />
      {children}
    </button>
  );
}

export function Slider(props: {
  label: ReactNode;
  value: number;
  min: number;
  max: number;
  step?: number;
  onChange: (v: number) => void;
  format?: (v: number) => ReactNode;
  width?: number;
}) {
  const { label, value, min, max, step = 1, onChange, format, width } = props;
  return (
    <label className="slider">
      <span>{label}</span>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        style={width ? { width } : undefined}
        onChange={(e) => onChange(Number(e.target.value))}
      />
      <span className="val">{format ? format(value) : value}</span>
    </label>
  );
}

export function Seg<V extends string | number>(props: {
  value: V;
  options: readonly { value: V; label: ReactNode }[];
  onChange: (v: V) => void;
  label?: ReactNode;
}) {
  return (
    <span className="slider">
      {props.label && <span>{props.label}</span>}
      <span className="seg" role="radiogroup">
        {props.options.map((o) => (
          <button
            type="button"
            key={String(o.value)}
            className={o.value === props.value ? "on" : ""}
            onClick={() => props.onChange(o.value)}
            role="radio"
            aria-checked={o.value === props.value}
          >
            {o.label}
          </button>
        ))}
      </span>
    </span>
  );
}

export function Toggle({ on, onChange, children }: { on: boolean; onChange: (v: boolean) => void; children: ReactNode }) {
  return (
    <span
      className={`toggle ${on ? "on" : ""}`}
      role="switch"
      aria-checked={on}
      tabIndex={0}
      onClick={() => onChange(!on)}
      onKeyDown={(e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          onChange(!on);
        }
      }}
    >
      <span className="box" />
      {children}
    </span>
  );
}

export const Spacer = () => <span className="spacer" />;

export function Readout({ children }: { children: ReactNode }) {
  return <span className="readout">{children}</span>;
}
