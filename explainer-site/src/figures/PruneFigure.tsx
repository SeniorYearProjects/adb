import { useEffect, useMemo, useState } from "react";
import { Figure } from "../components/Figure";
import { PlayButton, ResetButton, Seg, Slider, Spacer, StepButton } from "../components/controls";
import { robustPrune, type PruneTrace } from "../lib/graph";
import { useInView, useInterval, useWidth } from "../lib/hooks";
import { dist, type P } from "../lib/points";
import { T, alpha as A } from "../lib/theme";
import { world } from "../lib/world";

type Round = { keep: number; drops: { id: number; by: number }[] };

function rounds(trace: PruneTrace): Round[] {
  const out: Round[] = [];
  for (const e of trace.events) {
    if (e[0] === "keep") out.push({ keep: e[1], drops: [] });
    else out[out.length - 1].drops.push({ id: e[1], by: e[2] });
  }
  return out;
}

// The region a kept link k covers: every c with alpha * |k - c| <= |p - c|.
// For alpha > 1 that is a disc (an Apollonius circle); for alpha = 1 a half-plane.
function covered(p: P, k: P, alpha: number): { kind: "disc"; c: P; r: number } | { kind: "half"; m: P; n: P } {
  if (alpha <= 1.0001) {
    return { kind: "half", m: { x: (p.x + k.x) / 2, y: (p.y + k.y) / 2 }, n: { x: k.x - p.x, y: k.y - p.y } };
  }
  const s = 1 / alpha;
  const s2 = s * s;
  return {
    kind: "disc",
    c: { x: (k.x - s2 * p.x) / (1 - s2), y: (k.y - s2 * p.y) / (1 - s2) },
    r: (s * dist(p, k)) / (1 - s2),
  };
}

const K = 24;
const fmt3 = (x: number) => x.toFixed(3);

export default function PruneFigure({ n }: { n: string }) {
  const wd = useMemo(() => world("main"), []);
  const pts = wd.pts;

  // a vector in the middle of the picture whose candidates surround it
  const defaultP = useMemo(() => {
    let best = 0;
    let bestKept = -1;
    pts.forEach((p, i) => {
      if (p.x < 0.45 || p.x > 1.15 || p.y < 0.3 || p.y > 0.7) return;
      const kept = robustPrune(i, wd.built.cand[i], pts, 48, 1.2).kept.length;
      if (kept > bestKept) {
        bestKept = kept;
        best = i;
      }
    });
    return best;
  }, [pts, wd]);

  const [p, setP] = useState(defaultP);
  const [alpha, setAlpha] = useState(1.2);
  const [mode, setMode] = useState<"prune" | "closest">("prune");
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [hover, setHover] = useState<number | null>(null);
  const [frameRef, inView] = useInView<HTMLDivElement>();
  const [boxRef, width] = useWidth<HTMLDivElement>(960);

  const cands = wd.built.cand[p].slice(0, K);
  const trace = useMemo(() => robustPrune(p, cands, pts, 48, alpha), [p, alpha, pts]); // eslint-disable-line react-hooks/exhaustive-deps
  const rs = useMemo(() => rounds(trace), [trace]);
  const total = rs.length;
  const shown = Math.min(step, total);

  useEffect(() => {
    if (inView) {
      setStep(0);
      setPlaying(true);
    }
  }, [inView]);

  useInterval(playing, 900, () => {
    setStep((s) => {
      if (s >= total) {
        setPlaying(false);
        return s;
      }
      return s + 1;
    });
  });

  // status of every candidate after `step` rounds
  const status = new Map<number, { s: "kept" | "dropped" | "open"; by?: number; round?: number }>();
  cands.forEach((c) => status.set(c, { s: "open" }));
  if (mode === "prune") {
    rs.slice(0, shown).forEach((r, i) => {
      status.set(r.keep, { s: "kept", round: i });
      r.drops.forEach((d) => status.set(d.id, { s: "dropped", by: d.by, round: i }));
    });
  } else {
    cands.slice(0, total).forEach((c, i) => status.set(c, { s: "kept", round: i }));
  }
  const keptNow = Array.from(status.values()).filter((v) => v.s === "kept").length;
  const droppedNow = Array.from(status.values()).filter((v) => v.s === "dropped").length;
  const latest = mode === "prune" && shown > 0 && step !== Infinity ? rs[shown - 1] : null;

  // layout
  const narrow = width < 760;
  const tableW = narrow ? width : 290;
  const viewW = narrow ? width : width - tableW - 24;
  const viewH = narrow ? Math.min(420, viewW * 0.8) : 452;
  const centre = pts[p];
  const reach = Math.max(...cands.map((c) => dist(centre, pts[c]))) * 1.3;
  const scale = Math.min(viewW, viewH) / (2 * reach);
  const X = (q: P) => viewW / 2 + (q.x - centre.x) * scale;
  const Y = (q: P) => viewH / 2 + (q.y - centre.y) * scale;
  const inside = (q: P) => Math.abs(q.x - centre.x) * scale < viewW / 2 + 6 && Math.abs(q.y - centre.y) * scale < viewH / 2 + 6;
  const rank = new Map(cands.map((c, i) => [c, i + 1]));

  const region = (k: number, strong: boolean, key: string) => {
    const g = covered(centre, pts[k], alpha);
    const fill = strong ? A(T.blue, 0.08) : "none";
    const stroke = A(T.blue, strong ? 0.6 : 0.22);
    if (g.kind === "disc") {
      return (
        <circle
          key={key}
          cx={X(g.c)}
          cy={Y(g.c)}
          r={g.r * scale}
          fill={fill}
          stroke={stroke}
          strokeDasharray="4 3"
          style={{ transition: "all 0.5s cubic-bezier(.22,.8,.24,1)" }}
        />
      );
    }
    // half-plane: a big polygon on k's side of the bisector
    const len = Math.hypot(g.n.x, g.n.y) || 1;
    const nx = g.n.x / len;
    const ny = g.n.y / len;
    const far = reach * 4;
    const m = g.m;
    const poly = [
      { x: m.x - ny * far, y: m.y + nx * far },
      { x: m.x + ny * far, y: m.y - nx * far },
      { x: m.x + ny * far + nx * far, y: m.y - nx * far + ny * far },
      { x: m.x - ny * far + nx * far, y: m.y + nx * far + ny * far },
    ];
    return <polygon key={key} points={poly.map((q) => `${X(q)},${Y(q)}`).join(" ")} fill={fill} stroke={stroke} strokeDasharray="4 3" />;
  };

  const explain = (c: number): string => {
    const st = status.get(c);
    const d = dist(centre, pts[c]);
    if (!st) return "";
    if (st.s === "dropped" && st.by !== undefined) {
      const dk = dist(pts[st.by], pts[c]);
      return `#${rank.get(c)} dropped: ${alpha.toFixed(2)} × d(#${rank.get(st.by)}, #${rank.get(c)}) = ${fmt3(alpha * dk)} ≤ d(p, #${rank.get(c)}) = ${fmt3(d)}. Link #${rank.get(st.by)} already leads there.`;
    }
    if (st.s === "kept") {
      if (mode === "closest") return `#${rank.get(c)} kept because it is one of the ${total} closest.`;
      const before = rs.slice(0, st.round).map((r) => r.keep);
      if (!before.length) return `#${rank.get(c)} kept: it is the closest candidate, d = ${fmt3(d)}.`;
      const tight = before.reduce((b, k) => (alpha * dist(pts[k], pts[c]) < alpha * dist(pts[b], pts[c]) ? k : b), before[0]);
      return `#${rank.get(c)} kept: no earlier link covers it. Closest call: ${alpha.toFixed(2)} × d(#${rank.get(tight)}, #${rank.get(c)}) = ${fmt3(alpha * dist(pts[tight], pts[c]))} > d(p, #${rank.get(c)}) = ${fmt3(d)}.`;
    }
    return `#${rank.get(c)}, d = ${fmt3(d)}: not decided yet.`;
  };

  const onPick = (e: React.MouseEvent<SVGSVGElement>) => {
    const r = (e.currentTarget as SVGSVGElement).getBoundingClientRect();
    const mx = e.clientX - r.left;
    const my = e.clientY - r.top;
    let best = -1;
    let bd = 14 * 14;
    pts.forEach((q, i) => {
      if (!inside(q)) return;
      const d = (X(q) - mx) ** 2 + (Y(q) - my) ** 2;
      if (d < bd) {
        bd = d;
        best = i;
      }
    });
    if (best >= 0 && best !== p) {
      setP(best);
      setStep(0);
      setPlaying(true);
      setHover(null);
    }
  };

  const keptIds = mode === "prune" ? rs.map((r) => r.keep) : cands.slice(0, total);
  const finalText =
    mode === "prune"
      ? `With α = ${alpha.toFixed(2)}, p keeps ${total} links: ${keptIds.map((k) => "#" + rank.get(k)).join(", ")}. They point in different directions. Hover any candidate to see why it was kept or dropped.`
      : `The ${total} closest candidates, no pruning. Most of them sit on one side of p, and several are next to each other, so a walk arriving at p has fewer ways out.`;
  const hoverText =
    hover !== null
      ? explain(hover)
      : mode === "closest" || (shown >= total && total > 0)
        ? finalText
        : latest
          ? summary(latest)
          : "Press Play or Step. Each round keeps the closest candidate still alive and drops what it covers.";
  function summary(r: Round) {
    return `Round ${shown}: keep #${rank.get(r.keep)} (the closest one still alive). It covers ${r.drops.length} more candidate${r.drops.length === 1 ? "" : "s"}${r.drops.length ? ": " + r.drops.map((d) => "#" + rank.get(d.id)).join(", ") : ""}.`;
  }

  return (
    <Figure
      n={n}
      title="Robust prune"
      hint="Click any point to prune its candidates"
      controls={
        <>
          <PlayButton
            playing={playing}
            onToggle={() => {
              if (!playing && step >= total) setStep(0);
              setPlaying(!playing);
            }}
          />
          <StepButton onClick={() => setStep((s) => Math.min(total, s + 1))} disabled={mode === "closest" || step >= total} />
          <ResetButton
            onClick={() => {
              setPlaying(false);
              setStep(0);
            }}
          />
          <Slider
            label="α"
            min={1}
            max={2}
            step={0.05}
            value={alpha}
            onChange={(v) => {
              setAlpha(v);
              setPlaying(false);
              setStep(Infinity);
            }}
            format={(v) => v.toFixed(2)}
          />
          <Seg
            value={mode}
            onChange={(v) => {
              setMode(v);
              setPlaying(false);
              setStep(Infinity);
            }}
            options={[
              { value: "prune", label: "Robust prune" },
              { value: "closest", label: "Closest only" },
            ]}
          />
          <Spacer />
          <span className="readout">
            kept <b>{keptNow}</b> · dropped <b>{droppedNow}</b> of {K}
          </span>
        </>
      }
      caption={
        <>
          The vector <b>p</b> and its {K} nearest candidates, numbered by distance (real index: 96 candidates, at most 48
          links). Each kept link covers the shaded circle: any candidate inside it is closer to the kept link than to{" "}
          <b>p</b> by the factor α, so it is dropped. Drag α: at 1.0 the circles become half-planes and drop the most; a
          larger α drops fewer. Switch to <b>Closest only</b> to see the same number of links bunched on one side.
        </>
      }
    >
      <div ref={frameRef}>
        <div ref={boxRef} style={{ display: "flex", flexDirection: narrow ? "column" : "row", gap: 24 }}>
          <svg
            width={viewW}
            height={viewH}
            viewBox={`0 0 ${viewW} ${viewH}`}
            style={{ cursor: "pointer", flex: "none", overflow: "hidden", borderRadius: 4, background: T.paper2 }}
            onClick={onPick}
          >
            <defs>
              <clipPath id="prune-clip">
                <rect width={viewW} height={viewH} />
              </clipPath>
            </defs>
            <g clipPath="url(#prune-clip)">
              {mode === "prune" &&
                rs
                  .slice(0, shown)
                  .map((r, i) => region(r.keep, (step !== Infinity && i === shown - 1) || hover === r.keep, `reg-${r.keep}`))}
              {/* context points */}
              {pts.map((q, i) =>
                i !== p && !rank.has(i) && inside(q) ? <circle key={i} cx={X(q)} cy={Y(q)} r={1.8} fill={A(T.ink, 0.18)} /> : null,
              )}
              {/* lines: dropped -> the link that covered it */}
              {cands.map((c) => {
                const st = status.get(c)!;
                if (st.s !== "dropped" || st.by === undefined) return null;
                const hot = hover === c || hover === st.by;
                return (
                  <line
                    key={`by-${c}`}
                    x1={X(pts[c])}
                    y1={Y(pts[c])}
                    x2={X(pts[st.by])}
                    y2={Y(pts[st.by])}
                    stroke={hot ? T.ink2 : A(T.ink, 0.22)}
                    strokeWidth={hot ? 1.2 : 0.8}
                    strokeDasharray="2 3"
                  />
                );
              })}
              {/* links from p */}
              {cands.map((c) => {
                const st = status.get(c)!;
                if (st.s !== "kept") return null;
                return (
                  <line
                    key={`l-${c}`}
                    x1={X(centre)}
                    y1={Y(centre)}
                    x2={X(pts[c])}
                    y2={Y(pts[c])}
                    stroke={T.blue}
                    strokeWidth={hover === c ? 2.6 : 1.8}
                    strokeLinecap="round"
                  />
                );
              })}
              {/* candidates */}
              {cands.map((c) => {
                const st = status.get(c)!;
                const q = pts[c];
                const hot = hover === c;
                const fill = st.s === "kept" ? T.blue : st.s === "dropped" ? T.paper2 : T.paper2;
                const stroke = st.s === "kept" ? T.blue : st.s === "dropped" ? T.ink4 : T.ochre;
                return (
                  <g
                    key={`c-${c}`}
                    onMouseEnter={() => setHover(c)}
                    onMouseLeave={() => setHover(null)}
                    style={{ transition: "opacity .3s" }}
                  >
                    <circle cx={X(q)} cy={Y(q)} r={hot ? 7.5 : 6} fill={fill} stroke={stroke} strokeWidth={1.5} />
                    <text
                      x={X(q)}
                      y={Y(q) - 10}
                      textAnchor="middle"
                      fontSize={10.5}
                      fontFamily="var(--mono)"
                      fill={st.s === "dropped" ? T.ink4 : st.s === "kept" ? T.blue : T.ink2}
                    >
                      {rank.get(c)}
                    </text>
                  </g>
                );
              })}
              {/* p */}
              <circle cx={X(centre)} cy={Y(centre)} r={8} fill={T.ink} />
              <text x={X(centre)} y={Y(centre) + 3.5} textAnchor="middle" fontSize={10} fontWeight={600} fill={T.paper2}>
                p
              </text>
            </g>
          </svg>

          <div style={{ width: tableW, flex: "none", fontFamily: "var(--sans)", fontSize: 12.5 }}>
            <div
              style={{
                display: "grid",
                gridTemplateColumns: "34px 62px 1fr",
                color: T.ink3,
                fontSize: 11,
                letterSpacing: "0.08em",
                textTransform: "uppercase",
                paddingBottom: 6,
                borderBottom: `1px solid ${T.line}`,
              }}
            >
              <span>#</span>
              <span>dist</span>
              <span>decision</span>
            </div>
            <div style={{ maxHeight: narrow ? 260 : 300, overflowY: "auto" }}>
              {cands.map((c) => {
                const st = status.get(c)!;
                const hot = hover === c;
                return (
                  <div
                    key={c}
                    onMouseEnter={() => setHover(c)}
                    onMouseLeave={() => setHover(null)}
                    style={{
                      display: "grid",
                      gridTemplateColumns: "34px 62px 1fr",
                      padding: "2.5px 0",
                      borderBottom: `1px solid ${A(T.line, 0.6)}`,
                      background: hot ? T.paper3 : "transparent",
                      color: st.s === "dropped" ? T.ink3 : T.ink,
                      cursor: "default",
                      transition: "background .15s, color .3s",
                    }}
                  >
                    <span className="mono" style={{ fontSize: 12 }}>
                      {rank.get(c)}
                    </span>
                    <span className="mono" style={{ fontSize: 12 }}>
                      {fmt3(dist(centre, pts[c]))}
                    </span>
                    <span>
                      {st.s === "kept" && <span style={{ color: T.blue, fontWeight: 600 }}>kept</span>}
                      {st.s === "dropped" && <>covered by #{rank.get(st.by!)}</>}
                      {st.s === "open" && <span style={{ color: T.ink4 }}>…</span>}
                    </span>
                  </div>
                );
              })}
            </div>
            <div
              style={{
                marginTop: 12,
                minHeight: 92,
                padding: "10px 12px",
                background: T.paper3,
                borderRadius: 4,
                color: T.ink2,
                lineHeight: 1.5,
                fontSize: 12.5,
              }}
            >
              {hoverText}
            </div>
          </div>
        </div>
      </div>
    </Figure>
  );
}
