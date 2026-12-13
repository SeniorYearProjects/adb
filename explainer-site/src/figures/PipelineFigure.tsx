import { useEffect, useMemo, useState, type ReactNode } from "react";
import { Figure } from "../components/Figure";
import { PlayButton } from "../components/controls";
import { STAGES } from "../data/real";
import { bfsLayers, edgePairs } from "../lib/graph";
import { useInView, useRaf } from "../lib/hooks";
import type { P } from "../lib/points";
import { T, alpha as A, mix } from "../lib/theme";
import { world } from "../lib/world";

const LEAF_COLORS = [T.blue, T.ochre, T.green, T.violet, T.rust, T.teal, T.red, "#5d7f2a", "#8a5a9e", "#3d6f9e"];
const SECONDS_PER_STAGE = 0.95;

type Detail = { what: ReactNode; facts: [string, string][]; anchor: string };

const DETAILS: Record<string, Detail> = {
  partition: {
    what: "k-means splits the 20 million vectors into leaves of about 600. Queries never see the leaves; they only make the next stages fast.",
    facts: [
      ["32,768", "leaves"],
      ["2,097,152", "vectors in the training sample"],
      ["10", "rounds of k-means"],
    ],
    anchor: "stage-partition",
  },
  reorder: {
    what: "Leaves are ordered so similar leaves sit side by side, and the database is copied leaf by leaf. A vector's position in the copy is its ID in the index, so neighbours get nearby IDs.",
    facts: [
      ["36 B", "average neighbour list once packed, thanks to close IDs"],
      ["4 B", "per vector to map IDs back to rows"],
    ],
    anchor: "stage-reorder",
  },
  knn: {
    what: "Each vector is compared with the members of its 64 nearest leaves, about 38,000 vectors, and keeps the 96 most similar as candidate links.",
    facts: [
      ["96", "candidates per vector"],
      ["64", "nearest leaves searched"],
      ["~38,000", "comparisons per vector instead of 20 million"],
    ],
    anchor: "stage-knn",
  },
  prune: {
    what: "Robust prune keeps the closest candidate, drops the ones it already covers, and repeats. The links that survive point in different directions.",
    facts: [
      ["α = 1.2", "how strict covering is"],
      ["≤ 48", "links per vector"],
    ],
    anchor: "stage-prune",
  },
  reverse: {
    what: "Links so far go one way. For every vector, collect the links pointing at it and keep the 48 most similar.",
    facts: [["≤ 48", "incoming links kept per vector"]],
    anchor: "stage-merge",
  },
  merge: {
    what: "Forward and reverse links are merged and pruned again with α = 1.2, then thinned by a stricter prune with α = 1.05. Fewer links means fewer codes to read per step.",
    facts: [
      ["17", "links per vector on average"],
      ["48", "the cap"],
    ],
    anchor: "stage-merge",
  },
  codes: {
    what: "Every vector gets a 16-byte navigation code: 64 dimensions in 32 pairs, each pair replaced by the nearest of 16 learned points (4 bits).",
    facts: [
      ["16 B", "per vector, instead of 256"],
      ["1,088 B", "codebook, read by every query"],
      ["η = 8", "score-aware weighting"],
    ],
    anchor: "stage-codes",
  },
  entries: {
    what: "Leaf medoids are grouped into super-clusters; the best medoid of each becomes an entry point where walks can start. The root comes first.",
    facts: [
      ["256", "entry points"],
      ["32", "of them stored for queries in meta.bin"],
    ],
    anchor: "stage-entries",
  },
  connect: {
    what: "Vectors that cannot be reached from the root get a link from their best reachable candidate, until every vector can be reached.",
    facts: [
      ["3,203", "vectors were unreachable"],
      ["0", "after the repair"],
    ],
    anchor: "stage-connect",
  },
};

// leaf order by recursive halving of the leaf centres, as in the reorder stage
function bisect(ids: number[], c: P[]): number[] {
  if (ids.length <= 1) return ids;
  const xs = ids.map((i) => c[i].x);
  const ys = ids.map((i) => c[i].y);
  const byX = Math.max(...xs) - Math.min(...xs) >= Math.max(...ys) - Math.min(...ys);
  const s = ids.slice().sort((a, b) => (byX ? c[a].x - c[b].x : c[a].y - c[b].y));
  const h = s.length >> 1;
  return [...bisect(s.slice(0, h), c), ...bisect(s.slice(h), c)];
}

function useThumbData() {
  return useMemo(() => {
    const wd = world("small");
    const { pts } = wd;
    const W = 160;
    const H = 100;
    const X = (x: number) => 5 + (x / wd.w) * (W - 10);
    const Y = (y: number) => 5 + y * (H - 10);

    // a vector in the middle with plenty of incoming links, for the per-vector stages
    let focus = 0;
    let best = -Infinity;
    pts.forEach((p, i) => {
      const central = -Math.hypot(p.x - wd.w / 2, p.y - 0.5);
      const v = wd.built.rev[i].length + wd.built.fwd[i].length + 8 * central;
      if (v > best) {
        best = v;
        focus = i;
      }
    });

    const leafOrder = bisect(
      wd.leafCentres.map((_, i) => i),
      wd.leafCentres,
    );
    const rankOfLeaf = new Map(leafOrder.map((l, r) => [l, r]));
    const sortedIdx = pts.map((_, i) => i).sort((a, b) => rankOfLeaf.get(wd.leafOf[a])! - rankOfLeaf.get(wd.leafOf[b])!);

    const finalEdges = edgePairs(wd.built.final);
    const layers = bfsLayers(wd.adj, wd.root);
    const hop = new Int32Array(pts.length).fill(-1);
    layers.forEach((l, d) => l.forEach((v) => (hop[v] = d)));

    // a 4 x 4 product-quantization grid: quartiles in x and y
    const q = (vals: number[]) => {
      const s = vals.slice().sort((a, b) => a - b);
      return [0.125, 0.375, 0.625, 0.875].map((t) => s[Math.floor(t * (s.length - 1))]);
    };
    const cx = q(pts.map((p) => p.x));
    const cy = q(pts.map((p) => p.y));
    const near = (cs: number[], v: number) => cs.reduce((b, c) => (Math.abs(c - v) < Math.abs(b - v) ? c : b), cs[0]);

    return { wd, pts, W, H, X, Y, focus, sortedIdx, finalEdges, layers, hop, cx, cy, near };
  }, []);
}

function Thumb({ id, on }: { id: string; on: boolean }) {
  const d = useThumbData();
  const { wd, pts, W, H, X, Y, focus } = d;
  const dots = (fill: (i: number) => string, r = 1.7) =>
    pts.map((p, i) => <circle key={i} cx={X(p.x)} cy={Y(p.y)} r={r} fill={fill(i)} />);
  const faint = A(T.ink, 0.22);
  let body: ReactNode = null;

  if (id === "partition") {
    body = (
      <>
        {dots((i) => LEAF_COLORS[wd.leafOf[i] % LEAF_COLORS.length])}
        {wd.leafCentres.map((c, i) => (
          <g key={`c${i}`} transform={`translate(${X(c.x)},${Y(c.y)})`}>
            <path d="M-3 -3L3 3M3 -3L-3 3" stroke={T.ink} strokeWidth={1.2} />
          </g>
        ))}
      </>
    );
  } else if (id === "reorder") {
    const cw = (W - 10) / pts.length;
    body = (
      <>
        <text x={5} y={22} fontSize={9} fill={T.ink3}>
          before
        </text>
        {pts.map((_, i) => (
          <rect key={`a${i}`} x={5 + i * cw} y={27} width={cw + 0.3} height={20} fill={LEAF_COLORS[wd.leafOf[i] % LEAF_COLORS.length]} />
        ))}
        <text x={5} y={66} fontSize={9} fill={T.ink3}>
          after
        </text>
        {d.sortedIdx.map((p, i) => (
          <rect key={`b${i}`} x={5 + i * cw} y={71} width={cw + 0.3} height={20} fill={LEAF_COLORS[wd.leafOf[p] % LEAF_COLORS.length]} />
        ))}
      </>
    );
  } else if (id === "knn" || id === "prune" || id === "reverse") {
    // zoomed in on one vector, so its links are readable
    const f = pts[focus];
    const list = id === "knn" ? wd.built.cand[focus] : id === "prune" ? wd.built.fwd[focus] : wd.built.rev[focus];
    const color = id === "knn" ? T.ochre : id === "prune" ? T.blue : T.violet;
    const reach = Math.max(...wd.built.cand[focus].map((u) => Math.hypot(pts[u].x - f.x, pts[u].y - f.y))) * 1.12;
    const k = (H / 2 - 6) / reach;
    const zx = (x: number) => W / 2 + (x - f.x) * k;
    const zy = (y: number) => H / 2 + (y - f.y) * k;
    const visible = (p: P) => Math.abs(zx(p.x) - W / 2) < W / 2 + 4 && Math.abs(zy(p.y) - H / 2) < H / 2 + 4;
    body = (
      <>
        {pts.map((p, i) => (visible(p) ? <circle key={i} cx={zx(p.x)} cy={zy(p.y)} r={2} fill={faint} /> : null))}
        {list.map((u) => (
          <line
            key={u}
            x1={zx(id === "reverse" ? pts[u].x : f.x)}
            y1={zy(id === "reverse" ? pts[u].y : f.y)}
            x2={zx(id === "reverse" ? f.x : pts[u].x)}
            y2={zy(id === "reverse" ? f.y : pts[u].y)}
            stroke={color}
            strokeWidth={id === "knn" ? 1 : 1.6}
            markerEnd={id === "reverse" ? "url(#pipe-arrow)" : undefined}
          />
        ))}
        {list.map((u) => (
          <circle key={`n${u}`} cx={zx(pts[u].x)} cy={zy(pts[u].y)} r={2.8} fill={color} />
        ))}
        <circle cx={W / 2} cy={H / 2} r={4.6} fill={T.ink} stroke={T.paper2} strokeWidth={1.2} />
      </>
    );
  } else if (id === "merge") {
    body = (
      <>
        {d.finalEdges.map(([a, b], k) => (
          <line key={k} x1={X(pts[a].x)} y1={Y(pts[a].y)} x2={X(pts[b].x)} y2={Y(pts[b].y)} stroke={A(T.blue, 0.45)} strokeWidth={0.7} />
        ))}
        {dots(() => T.ink2, 1.4)}
      </>
    );
  } else if (id === "codes") {
    body = (
      <>
        {d.cx.map((c, i) => (
          <line key={`vx${i}`} x1={X(c)} x2={X(c)} y1={4} y2={H - 4} stroke={A(T.teal, 0.25)} strokeDasharray="2 2" />
        ))}
        {d.cy.map((c, i) => (
          <line key={`hy${i}`} y1={Y(c)} y2={Y(c)} x1={4} x2={W - 4} stroke={A(T.teal, 0.25)} strokeDasharray="2 2" />
        ))}
        {pts.map((p, i) => (
          <line key={`s${i}`} x1={X(p.x)} y1={Y(p.y)} x2={X(d.near(d.cx, p.x))} y2={Y(d.near(d.cy, p.y))} stroke={A(T.teal, 0.35)} strokeWidth={0.6} />
        ))}
        {dots(() => A(T.ink, 0.45), 1.3)}
        {d.cx.map((x) =>
          d.cy.map((y) => (
            <rect key={`${x}-${y}`} x={X(x) - 2.2} y={Y(y) - 2.2} width={4.4} height={4.4} fill={T.teal} />
          )),
        )}
      </>
    );
  } else if (id === "entries") {
    body = (
      <>
        {dots(() => faint, 1.5)}
        {wd.entries.map((e) => (
          <rect
            key={e}
            x={X(pts[e].x) - 4.5}
            y={Y(pts[e].y) - 4.5}
            width={9}
            height={9}
            fill={e === wd.root ? T.ink : T.paper2}
            stroke={e === wd.root ? T.ink : T.green}
            strokeWidth={1.6}
          />
        ))}
      </>
    );
  } else if (id === "connect") {
    const maxHop = Math.max(1, d.layers.length - 1);
    body = (
      <>
        {dots((i) => (d.hop[i] < 0 ? T.red : mix("#9fb0e6", "#14204f", d.hop[i] / maxHop)), 1.9)}
        <rect x={X(pts[wd.root].x) - 4.5} y={Y(pts[wd.root].y) - 4.5} width={9} height={9} fill={T.ink} />
      </>
    );
  }

  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      style={{
        width: "100%",
        height: "auto",
        display: "block",
        opacity: on ? 1 : 0.28,
        filter: on ? "none" : "grayscale(1)",
        transform: on ? "scale(1)" : "scale(0.96)",
        transition: "opacity .6s ease, filter .6s ease, transform .6s cubic-bezier(.22,.8,.24,1)",
      }}
    >
      {id === "reverse" && (
        <defs>
          <marker id="pipe-arrow" viewBox="0 0 6 6" refX="9" refY="3" markerWidth="5" markerHeight="5" orient="auto">
            <path d="M0 0L6 3L0 6Z" fill={T.violet} />
          </marker>
        </defs>
      )}
      {body}
    </svg>
  );
}

export default function PipelineFigure({ n }: { n: string }) {
  const [frameRef, inView] = useInView<HTMLDivElement>();
  const [phase, setPhase] = useState(0);
  const [running, setRunning] = useState(false);
  const [picked, setPicked] = useState<number | null>(null);

  useEffect(() => {
    if (inView) {
      setPhase(0);
      setRunning(true);
    }
  }, [inView]);

  useRaf(running, (dt) => {
    setPhase((p) => {
      const next = p + dt / SECONDS_PER_STAGE;
      if (next >= STAGES.length) {
        setRunning(false);
        return STAGES.length;
      }
      return next;
    });
  });

  const active = Math.max(0, Math.min(STAGES.length - 1, Math.floor(phase)));
  const sel = picked ?? active;
  const stage = STAGES[sel];
  const det = DETAILS[stage.id];
  const finished = phase >= STAGES.length;

  return (
    <Figure
      n={n}
      title="The build, stage by stage"
      hint="Click a stage for details"
      controls={
        <>
          <PlayButton
            playing={running}
            label={["Run the build", "Pause"]}
            onToggle={() => {
              if (!running && finished) setPhase(0);
              setPicked(null);
              setRunning(!running);
            }}
          />
        </>
      }
      caption={<>Each stage works on the previous stage's output. The thumbnails run each stage on 160 points in 2D.</>}
    >
      <div ref={frameRef}>
        <div className="pipe-grid" style={{ display: "grid", gap: 8 }}>
          {STAGES.map((s, i) => {
            const done = phase >= i + 1;
            const isActive = !finished && i === active && running;
            const fill = done ? 1 : i === active ? phase - i : 0;
            const on = done || i <= active;
            const chosen = i === sel;
            return (
              <button
                key={s.id}
                type="button"
                onClick={() => setPicked(i)}
                style={{
                  appearance: "none",
                  textAlign: "left",
                  cursor: "pointer",
                  font: "inherit",
                  color: "inherit",
                  padding: "8px 8px 0",
                  background: chosen ? T.paper : T.paper2,
                  border: `1px solid ${chosen ? T.ink2 : T.line}`,
                  borderRadius: 5,
                  display: "flex",
                  flexDirection: "column",
                  gap: 6,
                  overflow: "hidden",
                  position: "relative",
                  boxShadow: isActive ? `0 0 0 3px ${A(T.blue, 0.15)}` : "none",
                  transition: "background .2s, border-color .2s, box-shadow .3s",
                }}
              >
                <span className="mono" style={{ position: "absolute", top: 8, right: 8, fontSize: 10.5, color: done ? T.blue : T.ink4 }}>
                  {done ? "✓" : String(s.n).padStart(2, "0")}
                </span>
                <span
                  style={{
                    fontFamily: "var(--sans)",
                    fontSize: 12.5,
                    fontWeight: 600,
                    color: on ? T.ink : T.ink3,
                    paddingRight: 16,
                    whiteSpace: "nowrap",
                    overflow: "hidden",
                    textOverflow: "ellipsis",
                  }}
                >
                  {s.title}
                </span>
                <Thumb id={s.id} on={on} />
                <span style={{ fontFamily: "var(--sans)", fontSize: 11.5, lineHeight: 1.35, color: T.ink2, flex: 1 }}>{s.short}</span>
                <span style={{ height: 3, margin: "0 -8px", background: T.paper3, flex: "none" }}>
                  <span style={{ display: "block", height: "100%", width: `${fill * 100}%`, background: T.blue }} />
                </span>
              </button>
            );
          })}
        </div>

        <div
          key={stage.id}
          className="pipe-detail"
          style={{
            marginTop: 14,
            display: "grid",
            gridTemplateColumns: "minmax(0, 1.4fr) minmax(0, 1fr)",
            gap: "10px 28px",
            padding: "14px 16px",
            background: T.paper3,
            borderRadius: 5,
            fontFamily: "var(--sans)",
            animation: "pipe-in .35s ease-out",
          }}
        >
          <div>
            <div style={{ fontSize: 11, letterSpacing: "0.09em", textTransform: "uppercase", color: T.red, marginBottom: 4 }}>
              Stage {stage.n}
            </div>
            <div style={{ fontFamily: "var(--display)", fontSize: 22, lineHeight: 1.15, color: T.ink, marginBottom: 6 }}>
              {stage.title}
            </div>
            <div style={{ fontSize: 13.5, lineHeight: 1.55, color: T.ink2 }}>{det.what}</div>
            <a href={`#${det.anchor}`} style={{ display: "inline-block", marginTop: 8, fontSize: 13, color: T.blue }}>
              Read about this stage ↓
            </a>
          </div>
          <div style={{ display: "grid", gap: 4, alignContent: "start" }}>
            {det.facts.map(([v, l]) => (
              <div key={l} style={{ display: "flex", gap: 10, alignItems: "baseline" }}>
                <span className="mono" style={{ fontSize: 14, color: T.ink, minWidth: 74 }}>
                  {v}
                </span>
                <span style={{ fontSize: 12.5, color: T.ink2 }}>{l}</span>
              </div>
            ))}
          </div>
        </div>
      </div>
      <style>{`
        @keyframes pipe-in { from { opacity: 0; transform: translateY(4px); } to { opacity: 1; transform: none; } }
        .pipe-grid { grid-template-columns: repeat(9, minmax(0, 1fr)); }
        @media (max-width: 980px) { .pipe-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
        @media (max-width: 640px) { .pipe-detail { grid-template-columns: 1fr !important; } }
      `}</style>
    </Figure>
  );
}
