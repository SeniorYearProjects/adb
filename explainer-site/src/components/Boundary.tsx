import { Component, type ReactNode } from "react";

// Keeps one broken figure from taking the whole page down with it.
export class Boundary extends Component<{ children: ReactNode }, { error: Error | null }> {
  state = { error: null as Error | null };

  static getDerivedStateFromError(error: Error) {
    return { error };
  }

  componentDidCatch(error: Error) {
    const w = window as unknown as { __figErrors?: string[] };
    (w.__figErrors ??= []).push(String(error.stack || error.message));
  }

  render() {
    if (!this.state.error) return this.props.children;
    return (
      <div className="fig wide">
        <div className="fig-frame">
          <div className="fig-placeholder" style={{ height: 160, flexDirection: "column", gap: 6 }}>
            <span>This figure could not be drawn.</span>
            <span className="mono" style={{ fontSize: 11.5, color: "var(--red)", maxWidth: 640, textAlign: "center" }}>
              {this.state.error.message}
            </span>
          </div>
        </div>
      </div>
    );
  }
}
