import { Chapter, Note, Prose, Stats, Sub } from "../components/layout";
import { DEAD_ENDS } from "../data/real";
import WidthsFigure from "../figures/WidthsFigure";

export function Knob() {
  return (
    <Chapter
      id="knob"
      n="06"
      kicker="The knob"
      title={
        <>
          Seven widths, for queries <em>we have not seen</em>
        </>
      }
    >
      <Prose>
        <p className="lede">
          The knob is L, the number of candidates the walk keeps. We submit seven values. Here they are on the reference
          query set, q1234.
        </p>
      </Prose>

      <WidthsFigure n="6.1" />

      <Prose>
        <p>
          136 clears both 0.75 and 0.80, so one cheap run serves two targets. 216, 360, 1,000 and 2,400 take the next
          four. 9,000 and 22,000 are both there for 0.99.
        </p>
        <Sub tag="6.2">Why two widths for one target</Sub>
        <p>
          The final test uses queries we have never seen. An earlier set of widths, tuned on one query set, cleared
          each target there by a hair and scored 48.69. On other query sets made with the course's generator it missed
          a target on 4 sets out of 10, and every miss costs about 6 points.
        </p>
        <p>
          So the question changed from "which widths are cheapest on our queries?" to "which widths give the lowest
          expected score on queries we have not seen?". The six lower widths minimise the mean score over 40 query
          sets, counting a miss the way the evaluator does. The last width is insurance: at 22,000 the lowest recall
          over 60 sets is 0.9952. Because the evaluator takes the cheapest run that passes, the insurance only costs
          something on the sets that need it.
        </p>
        <Stats
          items={[
            { v: "48.77", l: "score on q1234" },
            { v: "48.95", l: "mean over 60 query sets" },
            { v: "48.61–50.42", l: "range over the 60 sets" },
            { v: "0", l: "targets missed, on any set" },
          ]}
        />
        <p>
          20 of the 60 sets played no part in the tuning. Every target was reached on all of them too.
        </p>
      </Prose>
    </Chapter>
  );
}

export function Limits() {
  return (
    <Chapter
      id="limits"
      n="07"
      kicker="Staying inside the limits"
      title={
        <>
          Time, memory, <em>no caching</em>
        </>
      }
    >
      <Prose>
        <p>
          <strong>Time.</strong> The slowest query we saw took 0.70 s, against a limit of 3 s. The cost cap on the walk
          (1,500,000) puts a ceiling on the hardest ones.
        </p>
        <p>
          <strong>Memory.</strong> 38 to 69 MB at peak, against 200 MB, and most of that is Python and NumPy
          themselves. Nothing is ever loaded whole; every read is a positioned read of a few bytes at a known offset.
        </p>
        <p>
          <strong>No caching.</strong> Each query creates a fresh reader that opens the files, counts every byte it
          returns, and is closed at the end. Run the same query twice and it reads, and reports, exactly the same bytes.
        </p>
      </Prose>
    </Chapter>
  );
}

export function DeadEnds() {
  return (
    <Chapter
      id="deadends"
      n="08"
      kicker="What did not work"
      title={
        <>
          Things we <em>threw away</em>
        </>
      }
    >
      <Prose>
        <p className="lede">A design is also what was thrown away. These are the main dead ends, with what killed them.</p>
      </Prose>
      <div className="wide">
        <div className="deadends">
          {DEAD_ENDS.map((d, i) => (
            <div className="deadend" key={d.title}>
              <span className="i">{String(i + 1).padStart(2, "0")}</span>
              <h4>{d.title}</h4>
              <p>{d.text}</p>
            </div>
          ))}
        </div>
      </div>
      <Prose>
        <Note title="The pattern">
          The remaining cost is spread thin across every part of a query, so no single trick buys much. And anything
          fitted to one query set has to prove itself on another.
        </Note>
      </Prose>
    </Chapter>
  );
}

const RECAP = [
  ["Build", "k-means leaves, renumbering, candidates from 64 leaves, robust prune with α = 1.2, reverse links, thinning with α = 1.05, reachability repair."],
  ["Store", "292 bytes per vector: a gap-coded neighbour list in a 128-byte slot, a 16-byte navigation code, a 16-byte residual code, two 64-byte int8 layers, a 4-byte row number."],
  ["Start", "One 2,084-byte read: codebook, scales, gap labels and 32 entry points. A 512-number lookup table makes every code score 32 additions."],
  ["Walk", "Best-first over the graph with L candidates, reading codes a few bytes at a time and stopping when a learned model says the top 10 has settled."],
  ["Settle", "Residual codes for the best candidates, then int8, int8 residual and, rarely, the float32 row, only where the top-10 boundary is unsure."],
];

export function Recap() {
  return (
    <Chapter
      id="recap"
      n="09"
      kicker="Recap"
      title={
        <>
          The whole design <em>on one page</em>
        </>
      }
    >
      <div className="wide">
        <ol className="recap">
          {RECAP.map(([t, d], i) => (
            <li key={t}>
              <span className="i">{i + 1}</span>
              <h4>{t}</h4>
              <p>{d}</p>
            </li>
          ))}
        </ol>
      </div>
      <Prose>
        <Stats
          items={[
            { v: "48.77", l: "our score (lower is better)" },
            { v: "98.52", l: "brute force" },
            { v: "33,483", l: "cost per query at L = 136, recall 0.82" },
            { v: "≤ 69", unit: "MB", l: "peak memory, limit 200 MB" },
          ]}
        />
        <p>
          Twenty million vectors, ten answers, and a query that reads about 25 kilobytes of a 5.84 GB index to find them.
        </p>
      </Prose>
    </Chapter>
  );
}
