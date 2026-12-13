import { Chapter, Formula, Note, Prose, Sub } from "../components/layout";
import { Term } from "../components/Term";
import CostFigure from "../figures/CostFigure";
import VectorFigure from "../figures/VectorFigure";

export default function Problem() {
  return (
    <Chapter
      id="problem"
      n="01"
      kicker="The problem"
      title={
        <>
          The ten closest, out of <em>twenty million</em>
        </>
      }
    >
      <Prose>
        <p className="lede">
          The database is 20,000,000 English subtitle lines. A language model turned each line into a{" "}
          <Term k="vector">vector</Term> of 64 numbers, so lines with similar meaning get vectors that point in similar
          directions. Stored as <Term k="float32">float32</Term>, a vector takes 256 bytes, and the whole file is 5.12
          GB.
        </p>
        <p>
          A query is a new sentence, turned into a vector the same way. The job is to return the 10 stored vectors most
          similar to it, best first. Similar means <Term k="cosine">cosine similarity</Term>: the cosine of the angle
          between two vectors. Every vector here has length 1, so the cosine is simply the{" "}
          <Term k="dot">dot product</Term>: multiply the 64 pairs of numbers and add the results.
        </p>
      </Prose>

      <VectorFigure n="1.1" />

      <Prose>
        <p>
          How good an answer is gets measured with <Term k="recall">recall@10</Term>: of the true 10 closest vectors,
          how many did the search return? The test runs 500 query sentences that are not in the database and averages
          over them. A vector's ID is its row number in the database file, and when two rows tie, the lower row wins.
        </p>

        <Sub tag="1.2">The rules</Sub>
        <p>Five rules shaped every decision in this project:</p>
        <ul className="plain">
          <li>
            <strong>Memory:</strong> at most 200 MB while searching. That is 4% of the database, so nothing big can be
            loaded.
          </li>
          <li>
            <strong>Time:</strong> every query must finish within 3 seconds.
          </li>
          <li>
            <strong>No caching:</strong> the database object may only remember file paths. Every query reads what it
            needs from disk by itself, every time, and pays for it.
          </li>
          <li>
            <strong>Python only</strong>, with NumPy, SciPy, pandas and scikit-learn. No vector search libraries, so we
            wrote the index ourselves.
          </li>
          <li>
            <strong>One knob:</strong> the second argument of <code>retrieve</code>. It has to mean something real in
            the index and trade accuracy for cost.
          </li>
        </ul>

        <Sub tag="1.3">The bill</Sub>
        <p>
          The ranking does not use running time. Instead every query adds up a{" "}
          <Term k="cost">cost</Term>:
        </p>
        <Formula>
          cost = <span className="hl">bytes_read</span> + 100 × <span className="hl">dist_bytes</span> / 256
        </Formula>
        <p>
          <Term k="bytes_read">bytes_read</Term> counts every byte read from disk. <Term k="dist_bytes">dist_bytes</Term>{" "}
          counts the size of everything the query gets compared with: comparing with a full float32 vector adds 256,
          comparing with a 16-byte code adds 16. So looking at one full vector costs 256 + 100 = 356, and looking at a
          16-byte code costs 16 + 6.25 ≈ 22, sixteen times less. Reading the whole database, the brute-force way, costs
          7.12 billion per query.
        </p>
      </Prose>

      <CostFigure n="1.2" />

      <Prose>
        <Note title="The two rules behind the design">
          Touch as few vectors as possible. And when you touch one, read as few of its bytes as possible. Everything in
          the next chapters follows from these two sentences.
        </Note>

        <Sub tag="1.4">The score</Sub>
        <p>
          We submit seven values of the knob. For each one the evaluator runs the 500 queries and records the recall and
          the average cost. Then, for each of seven recall targets (0.75, 0.80, 0.85, 0.90, 0.95, 0.98 and 0.99), it
          takes the cheapest of our seven runs that reaches the target and computes 10 × log<sub>10</sub>(cost). The
          score is the average of those seven numbers. Lower is better.
        </p>
        <p>
          Because of the logarithm, making a target 10 times cheaper lowers its number by 10. Gaining one point of score
          needs every target about 20% cheaper. A target that no run reaches is charged the brute-force cost: 98.5
          instead of about 50, which adds 6 to 7 points to the average. That penalty comes back when we pick the seven
          widths in chapter 6.
        </p>
      </Prose>
    </Chapter>
  );
}
